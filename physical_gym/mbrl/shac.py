# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Short-horizon actor-critic through a differentiable twin (tier T2).

Reference: J. Xu, V. Makoviychuk, Y. Narang, F. Ramos, W. Matusik, A. Garg, M. Macklin,
"Accelerated Policy Learning with Parallel Differentiable Simulation", ICLR 2022
(arXiv:2204.07137). Equation and table numbers below are those of the arXiv version.

* policy loss, Eq. (5):  L = -1/(N h) sum_i [ sum_{t<h} gamma^t R(s_t, a_t) + gamma^h V'(s_h) ]
  with the target critic V' and the gradient taken analytically through the simulator;
* critic target, Eq. (7): TD(lambda) estimate over the same h-step window, fitted by Eq. (6);
* Algorithm 1: N parallel trajectories of length h continue from where the previous iteration
  stopped; gradients are cut between iterations; soft target update;
* defaults from Table 5: h = 32, N = 64, lr 2e-3 / 5e-4, gamma 0.99, lambda 0.95,
  target alpha 0.995, 16 critic iterations x 4 minibatches, Adam betas (0.7, 0.95), linear lr decay.

What differs from the paper:
* the simulator is the *twin* (a model with registered mismatch), never the plant; training uses
  zero plant steps, the policy is then run on the plant unchanged (zero-shot);
* each twin episode draws its parameters from the twin's prior (domain randomisation);
* early termination: the window is closed with value 0 at a true termination and with V'(terminal
  observation) at a time limit (the paper only says "special handling such as resetting the
  discount ratio");
* the policy acts on instrument observations, so the gradient also runs through the sensor model;
* target network rate 0.9 instead of 0.995 and no decay of the critic learning rate. With the paper's
  values the target value moved too slowly on episodes much longer than the window: for a frozen policy
  it was still far above the true return after 480 iterations, the value at the window cut then hardly
  depended on the state, and the policy drifted to a myopic optimum. ``target_alpha=0.995,
  critic_lr_decay=True`` restores the paper's setting;
* global-norm gradient clipping (``grad_clip``) is our addition and is reported with the results.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import jax
import numpy as np
import jax.numpy as jnp

from .common import (ObsFlattener, PolicyParams, TwinVec, adam_init, adam_update, mlp_apply, mlp_init,
                     check_nonfinite, keep_if, policy_act, policy_init, rms_normalize, rms_update, scan_with_checkpoints)
from ..device import full_precision


@dataclass
class SHACConfig:
    """Settings; symbols as in Xu et al. 2022."""
    num_envs: int = 64            # N
    horizon: int = 32             # h
    iterations: int = 0           # M ("learning episodes"); 0 = twin_steps // (num_envs * horizon)
    twin_steps: int = 1_000_000   # twin-step allowance used when iterations == 0
    actor_lr: float = 2e-3
    critic_lr: float = 5e-4
    betas: tuple = (0.7, 0.95)
    lam: float = 0.95
    target_alpha: float = 0.9     # paper: 0.995, which lets the value lag far behind (see module docstring)
    critic_iters: int = 16
    critic_minibatches: int = 4
    hidden: tuple = (64, 64)
    init_log_std: float = -1.0
    grad_clip: float = 1.0        # 0 disables
    lr_decay: bool = True
    critic_lr_decay: bool = False # paper: the critic rate decays to zero as well
    critic_warmup: int = 0        # iterations at the start in which only the critic learns (our addition)
    num_checkpoints: int = 10
    deterministic: bool = False   # True: no action noise during training (used by gradient tests)
    max_nonfinite_fraction: float = 0.01   # more skipped (non-finite) policy updates than this stops the run


class SHACState(NamedTuple):
    """Everything a training run carries from one iteration to the next."""
    policy: PolicyParams
    critic: Any
    target: Any
    opt_actor: Any
    opt_critic: Any
    twin: Any
    obs: jax.Array
    key: jax.Array


def td_lambda(reward, done, next_value, gamma, lam):
    """TD(lambda) targets of Eq. (7) over a window [h, N].

    ``next_value[t]`` is the bootstrap value of the successor of step t: V'(s_{t+1}) inside an
    episode, V'(terminal obs) at a time limit, 0 at a termination. With G_t the target,
        G_t = r_t + gamma * next_value[t]                                   if done[t] or t = h-1
        G_t = r_t + gamma * ((1 - lam) * next_value[t] + lam * G_{t+1})     otherwise,
    which is Eq. (7) written recursively."""
    def back(g_next, x):
        r, d, nv = x
        g = r + gamma * jnp.where(d, nv, (1.0 - lam) * nv + lam * g_next)
        return g, g

    _, g = jax.lax.scan(back, next_value[-1], (reward, done, next_value), reverse=True)
    return g


def make_shac(pair, cfg: SHACConfig):
    """Returns (init, update, loss_and_aux, snapshot, flatten). ``update`` is one SHAC iteration."""
    flatten = ObsFlattener(pair.twin.observation_space(pair.twin.default_params()))
    obs_dim, act_dim = flatten.dim, pair.twin.act_dim
    twin = TwinVec(pair.twin, pair.twin_sample, flatten, cfg.num_envs)
    gamma, scale = pair.gamma, pair.reward_scale
    value = lambda c, rms, o: mlp_apply(c, rms_normalize(rms, o))[..., 0]

    def init(key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        policy = policy_init(k1, obs_dim, act_dim, cfg.hidden, cfg.init_log_std)
        critic = mlp_init(k2, (obs_dim, *cfg.hidden, 1))
        ts, obs = twin.reset(k3)
        return SHACState(policy, critic, critic, adam_init((policy.net, policy.log_std)), adam_init(critic),
                         ts, obs, k4)

    def window(actor, policy: PolicyParams, target, ts, obs, key):
        """h-step rollout through the twin. Returns (loss of Eq. 5, aux)."""
        pp = PolicyParams(actor[0], actor[1], policy.obs_rms)
        rms = policy.obs_rms

        def step(carry, k):
            ts, o, disc, ret, total = carry
            k_a, k_e = jax.random.split(k)
            u = policy_act(pp, o, k_a, cfg.deterministic)
            ts, o2, r, d, trunc, o_term = twin.step(ts, u, k_e)
            r = r * scale
            ret = ret + disc * r
            v_term = jnp.where(trunc, value(target, rms, o_term), 0.0)
            v_next = jnp.where(d, v_term, value(target, rms, o2))
            total = total + jnp.where(d, ret + disc * gamma * v_term, 0.0)
            ret = jnp.where(d, 0.0, ret)
            disc = jnp.where(d, 1.0, disc * gamma)
            return (ts, o2, disc, ret, total), (o, r, d, v_next)

        n = cfg.num_envs
        z = jnp.zeros((n,), jnp.float32)
        (ts, o_last, disc, ret, total), (obs_seq, r_seq, d_seq, nv_seq) = jax.lax.scan(
            step, (ts, obs, jnp.ones((n,), jnp.float32), z, z), jax.random.split(key, cfg.horizon))
        # windows still open at the end: bootstrap with the target critic (disc is already gamma^k)
        total = total + jnp.where(d_seq[-1], 0.0, ret + disc * value(target, rms, o_last))
        loss = -jnp.sum(total) / (n * cfg.horizon)
        return loss, (ts, o_last, obs_seq, r_seq, d_seq, nv_seq)

    def update(st: SHACState, i):
        k_roll, k_c, k_next = jax.random.split(st.key, 3)
        frac = 1.0 - i / cfg.iterations if cfg.lr_decay else 1.0
        actor = (st.policy.net, st.policy.log_std)
        (loss, aux), grads = jax.value_and_grad(window, has_aux=True)(
            actor, st.policy, st.target, st.twin, st.obs, k_roll)
        ts, o_last, obs_seq, r_seq, d_seq, nv_seq = jax.tree.map(jax.lax.stop_gradient, aux)
        finite = jnp.all(jnp.asarray([jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grads)]))
        grads = jax.tree.map(lambda g: jnp.where(finite, g, 0.0), grads)
        actor, opt_actor, gnorm = adam_update(actor, grads, st.opt_actor, cfg.actor_lr * frac,
                                              b1=cfg.betas[0], b2=cfg.betas[1], max_grad_norm=cfg.grad_clip)
        # a skipped update and the critic's warm-up leave the actor and its Adam moments as they were
        actor, opt_actor = keep_if(finite & (i >= cfg.critic_warmup), (actor, opt_actor),
                                   ((st.policy.net, st.policy.log_std), st.opt_actor))

        # critic: TD(lambda) targets (Eq. 7) from the same window, then Eq. (6)
        target_v = td_lambda(r_seq, d_seq, nv_seq, gamma, cfg.lam)
        rms = st.policy.obs_rms
        flat_o = obs_seq.reshape((-1, obs_dim))
        flat_t = target_v.reshape((-1,))
        nb = cfg.critic_minibatches
        mb = flat_o.shape[0] // nb

        def critic_epoch(carry, k):
            def mb_step(c, idx):
                critic, opt = c
                l, g = jax.value_and_grad(
                    lambda cp: jnp.mean((value(cp, rms, flat_o[idx]) - flat_t[idx]) ** 2))(critic)
                critic, opt, _ = adam_update(critic, g, opt, cfg.critic_lr * (frac if cfg.critic_lr_decay else 1.0), b1=cfg.betas[0],
                                             b2=cfg.betas[1], max_grad_norm=cfg.grad_clip)
                return (critic, opt), l

            perm = jax.random.permutation(k, flat_o.shape[0])[: nb * mb].reshape((nb, mb))
            carry, ls = jax.lax.scan(mb_step, carry, perm)
            return carry, jnp.mean(ls)

        (critic, opt_critic), closs = jax.lax.scan(critic_epoch, (st.critic, st.opt_critic),
                                                   jax.random.split(k_c, cfg.critic_iters))
        a = cfg.target_alpha
        target = jax.tree.map(lambda t, c: a * t + (1.0 - a) * c, st.target, critic)
        # observation statistics "from previous learning episodes" (Section 3.3)
        policy = PolicyParams(actor[0], actor[1], rms_update(rms, obs_seq))
        metrics = {"loss": loss, "grad_norm": gnorm, "grad_finite": finite, "critic_loss": closs[-1],
                   "mean_step_reward": jnp.mean(r_seq) / scale, "done_rate": jnp.mean(d_seq)}
        return SHACState(policy, critic, target, opt_actor, opt_critic, ts, o_last, k_next), metrics

    return init, update, window, flatten


def refusal(cfg: SHACConfig) -> str | None:
    """Why this setting cannot be trained, or None. The twin steps must pay for one iteration, and since the actor is frozen for
    ``critic_warmup`` iterations, a run that is no longer than that would return the policy it started from."""
    it = cfg.iterations or cfg.twin_steps // (cfg.num_envs * cfg.horizon)
    if it < 1:
        return f"SHAC: {cfg.twin_steps} twin steps do not pay for one iteration of {cfg.num_envs} x {cfg.horizon} steps"
    if cfg.num_envs * cfg.horizon < cfg.critic_minibatches:
        return f"SHAC: {cfg.num_envs} x {cfg.horizon} steps cannot be split into {cfg.critic_minibatches} minibatches for the critic"
    it -= it % max(1, min(cfg.num_checkpoints, it))          # as ``resolve`` rounds it
    if it <= cfg.critic_warmup:
        return f"SHAC: {it} iterations, all of them inside the warm-up of the critic ({cfg.critic_warmup}); the actor would never be updated"
    return None


def resolve(cfg: SHACConfig) -> SHACConfig:
    """Fill in ``iterations`` from ``twin_steps`` and round it to a multiple of the checkpoints. Raises on a setting that is refused."""
    if why := refusal(cfg):
        raise ValueError(why)
    it = cfg.iterations or cfg.twin_steps // (cfg.num_envs * cfg.horizon)
    ck = max(1, min(cfg.num_checkpoints, it))
    return replace(cfg, iterations=it - it % ck, num_checkpoints=ck)


@full_precision
def train_shac(pair, cfg: SHACConfig, key, budget: int = 0):
    """One jit-compiled training run in the twin: ``(policy, checkpoints[C], metrics, usage)``.
    Twin steps used: iterations * num_envs * horizon. Plant steps used: 0 (``budget`` is not spent;
    the policy is run on the plant zero-shot)."""
    cfg = resolve(cfg)
    init, update, _, _ = make_shac(pair, cfg)

    @jax.jit
    def run(key):
        st = init(key)
        st, metrics, snaps = scan_with_checkpoints(update, st, cfg.iterations, cfg.num_checkpoints,
                                                   lambda s: s.policy)
        return st.policy, snaps, metrics

    policy, snaps, metrics = run(key)
    per_iter = cfg.num_envs * cfg.horizon
    per_ckpt = cfg.iterations // cfg.num_checkpoints * per_iter
    usage = {"real_steps": 0, "twin_steps": cfg.iterations * per_iter, "num_checkpoints": cfg.num_checkpoints,
             "checkpoint_real_steps": [0] * cfg.num_checkpoints,
             "curves": {"twin_steps": [(c + 1) * per_ckpt for c in range(cfg.num_checkpoints)]},
             "config": cfg, "reward_scale": float(pair.reward_scale)}
    if not isinstance(metrics["grad_finite"], jax.core.Tracer):      # under vmap the caller checks metrics["grad_finite"]
        bad = int(np.sum(~np.asarray(metrics["grad_finite"])))
        usage["nonfinite_updates"] = check_nonfinite("SHAC policy gradient through the twin", bad, cfg.iterations,
                                                     cfg.max_nonfinite_fraction)
    return policy, snaps, metrics, usage


def make_act(pair, cfg, deterministic: bool = True):
    """Mean action; ``deterministic=False`` samples as in training."""
    return (lambda pp, obs, key: policy_act(pp, obs, key, deterministic)), None

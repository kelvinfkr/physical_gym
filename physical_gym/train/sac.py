# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Soft Actor-Critic in pure JAX, whole training loop inside one ``jax.jit``.

Reference: Haarnoja et al., "Soft Actor-Critic Algorithms and Applications", arXiv:1812.05905.
Equation numbers below are those of that paper.

    Q target and loss             Eq. (5)-(6), minimum of two target critics (Section 6)
    policy loss                   Eq. (9)-(10), minimum of two critics
    temperature loss              Eq. (18), entropy target -dim(A)
    tanh change of variables      Eq. (25)-(26), written in the overflow-free form
                                  log(1 - tanh(u)^2) = 2 (log 2 - u - softplus(-2u))
    update order                  Algorithm 1: critics, policy, temperature, target critics

Defaults are Table 1 of the paper (Adam, 3e-4, gamma 0.99, buffer 1e6, 2 x 256 ReLU, batch 256,
tau 0.005, one gradient step per environment step). What is not in the paper or differs from it:

* observations are normalised by running mean and variance (observations here are in physical
  units and span many orders of magnitude);
* rewards are divided by their running root mean square (``norm_reward``);
* the first ``start_steps`` actions are uniform random (default: 1000, at most a tenth of the run);
* ``noise_corr`` > 0 correlates the exploration noise over time without changing its distribution at any
  single step, for tasks where independent noise averages out;
* the log standard deviation is clipped to [-5, 2] and the temperature starts at ``init_alpha`` = 1;
* discrete action components are one coordinate cut in equal bins (``action_codec``).

Time-limit truncation is bootstrapped, termination is not.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Any, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core.env import Env
from physical_gym.core.rollout import Policy
from physical_gym.core.wrappers import AutoReset, VecEnv, costly_reset
from physical_gym.device import full_precision

from .action_codec import BoxCodec
from .networks import (RunningNormState, adam_init, adam_update, dense_apply, dense_init, rms_init,
                       rms_normalize, rms_update)
from .replay import check_replay, replay_add, replay_get, replay_get_n, replay_path, replay_init, replay_lost
from .schedule import UpdateSchedule, random_rounds
from .spaces_util import ObsFlattener

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


@dataclass(frozen=True)
class SACConfig:
    """Settings of the trainer."""
    total_steps: int = 100_000
    num_envs: int = 1
    grad_steps: float = 1  # gradient steps per environment step; below 1: one update for several steps, at least one per round of the environments
    batch_size: int = 256
    buffer_size: int = 1_000_000
    hidden: int = 256
    start_steps: int | None = None   # None: min(1000, total_steps // 10)
    norm_obs: bool = True
    obs_dtype: str = "float32"       # type of the observations in the replay; float16 halves its memory
    # the fields below may differ between runs that are trained in parallel
    lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    init_alpha: float = 1.0
    init_log_std: float = 0.0        # log standard deviation of the untrained policy, before tanh
    learn_alpha: bool = True
    target_entropy_per_dim: float = -1.0
    norm_reward: bool = True
    noise_corr: float = 0.0          # > 0: behaviour noise is AR(1) over time with this coefficient
    n_step: int = 1                  # rewards summed before the target network is asked (see replay.replay_get_n)


TRACED = ("lr", "gamma", "tau", "init_alpha", "init_log_std", "learn_alpha", "target_entropy_per_dim", "norm_reward", "noise_corr", "n_step")


# ---- networks -------------------------------------------------------------------------------
def _mlp_init(key, sizes, last_scale):
    ks = jax.random.split(key, len(sizes) - 1)
    return [dense_init(k, a, b, last_scale if i == len(sizes) - 2 else math.sqrt(2.0))
            for i, (k, a, b) in enumerate(zip(ks, sizes[:-1], sizes[1:]))]


def _mlp(layers, x):
    for p in layers[:-1]:
        x = jax.nn.relu(dense_apply(p, x))
    return dense_apply(layers[-1], x)


def squashed_sample(mean, log_std, eps):
    """a = tanh(mean + std * eps) and log pi(a), Eq. (26)."""
    u = mean + jnp.exp(log_std) * eps
    lp = -0.5 * eps**2 - log_std - 0.5 * math.log(2 * math.pi)
    lp = lp - 2.0 * (math.log(2.0) - u - jax.nn.softplus(-2.0 * u))
    return jnp.tanh(u), jnp.sum(lp, -1)


def actor_dist(actor, o):
    """Mean and log standard deviation of the action before squashing."""
    mean, log_std = jnp.split(_mlp(actor, o), 2, axis=-1)
    return mean, jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)


def critic(q, o, a):
    """Both critics at once: [2, batch]."""
    x = jnp.concatenate([o, a], -1)
    return jax.vmap(lambda p: _mlp(p, x)[..., 0])(q)


class Nets(NamedTuple):
    """Networks of the learner and its temperature."""
    actor: Any
    q: Any
    q_target: Any
    log_alpha: jax.Array


class SACPolicyParams(NamedTuple):
    """Actor and the statistics that standardise its input."""
    actor: Any
    obs_rms: RunningNormState


class Buffer(NamedTuple):
    """Rows of transitions."""
    obs: jax.Array
    next_obs: jax.Array
    action: jax.Array
    reward: jax.Array
    terminal: jax.Array


def make_policy(env: Env, params, cfg: SACConfig, deterministic: bool = True) -> Policy:
    """Policy over the env's own observation and action pytrees; ``policy_params`` is a
    :class:`SACPolicyParams`. The paper evaluates SAC with the mean action (Section 7)."""
    flat, codec = ObsFlattener(env.observation_space(params)), BoxCodec(env.action_space(params))

    def apply(pp, carry, obs, done, key):
        o = flat(obs)
        o = rms_normalize(pp.obs_rms, o) if cfg.norm_obs else o
        mean, log_std = actor_dist(pp.actor, o)
        a = jnp.tanh(mean) if deterministic else squashed_sample(
            mean, log_std, jax.random.normal(key, mean.shape))[0]
        return codec.decode(a), carry

    return Policy(apply, lambda n: ())


def path_entropy(weight, log_prob, alpha):
    """Entropy bonus of the actions between the first one and the bootstrap, ``[..., steps]`` -> ``[...]``. The log probabilities are
    those of fresh actions of the current policy in the stored states; the stored rewards still come from the policy that acted."""
    return -alpha * jnp.sum(jnp.where(weight > 0, weight * log_prob, 0.0), -1)


def path_noise(key, batch: int, steps: int, dim: int):
    """[batch, steps, dim]. One key per step, so the draws of a step do not depend on how many steps other runs of the same program have."""
    return jax.vmap(lambda j: jax.random.normal(jax.random.fold_in(key, j), (batch, dim)), out_axes=1)(jnp.arange(steps))


def sac_losses(nets: Nets, hyper, batch, target_entropy, key):
    """One round of Algorithm 1 gradients is taken from these three losses."""
    o, a, r, o2, term = batch
    k1, k2 = jax.random.split(key)
    alpha = jnp.exp(nets.log_alpha)

    def q_target_value():
        m, s = actor_dist(nets.actor, o2)
        a2, lp2 = squashed_sample(m, s, jax.random.normal(k1, m.shape))
        v = jnp.min(critic(nets.q_target, o2, a2), 0) - alpha * lp2          # Eq. (3)
        return jax.lax.stop_gradient(r + hyper["gamma"] * (1.0 - term) * v)

    y = q_target_value()

    def q_loss(q):                                                           # Eq. (5)
        return jnp.sum(jnp.mean(0.5 * (critic(q, o, a) - y) ** 2, -1))

    def pi_loss(actor, q):                                                   # Eq. (9)
        m, s = actor_dist(actor, o)
        a1, lp = squashed_sample(m, s, jax.random.normal(k2, m.shape))
        return jnp.mean(alpha * lp - jnp.min(critic(q, o, a1), 0)), jnp.mean(lp)

    def alpha_loss(log_alpha, mean_lp):                                      # Eq. (18)
        return -jnp.exp(log_alpha) * (mean_lp + target_entropy)

    return q_loss, pi_loss, alpha_loss


# ---- training -------------------------------------------------------------------------------
@full_precision
def train_sac(env: Env, params, cfg: SACConfig, seeds: Sequence[int] | jax.Array,
              overrides: Sequence[dict] | None = None):
    """Train ``len(seeds)`` independent runs in parallel (one ``vmap``). ``seeds`` are integers or an
    array of keys ``[runs, 2]``.

    ``overrides[i]`` may change the fields in ``TRACED`` for run ``i``. Returns
    ``(policy, policy_params, log)``; the leaves of ``policy_params`` have a leading axis of
    ``len(seeds)``. ``log["env_steps"]`` is the number of environment steps of ONE run."""
    n = int(cfg.num_envs)
    if cfg.total_steps < n:
        raise ValueError(f"budget of {cfg.total_steps} steps is less than one step of {n} environments")
    iters = int(cfg.total_steps) // n
    steps = iters * n
    start = min(1000, steps // 10) if cfg.start_steps is None else int(cfg.start_steps)
    start_iters = random_rounds(start, n)
    cap = max(1, min(int(cfg.buffer_size), steps) // n) * n
    flat, codec = ObsFlattener(env.observation_space(params)), BoxCodec(env.action_space(params))
    venv = VecEnv(AutoReset(env, no_grad_reset=costly_reset(env)), n)
    od, ad = flat.dim, codec.dim
    sched = UpdateSchedule(n, cfg.grad_steps)
    n_updates = sched.most
    ov = list(overrides) if overrides is not None else [{}] * len(seeds)
    n_max = max(int(o.get("n_step", cfg.n_step)) for o in ov)          # 1: the usual target, same program as without the option

    def one_run(key, hyper):
        k_net, k_env, k_loop = jax.random.split(key, 3)
        ka, kq = jax.random.split(k_net)
        actor = _mlp_init(ka, (od, cfg.hidden, cfg.hidden, 2 * ad), 0.01)
        actor[-1] = actor[-1]._replace(b=actor[-1].b.at[ad:].add(hyper["init_log_std"]))
        q = jax.vmap(lambda k: _mlp_init(k, (od + ad, cfg.hidden, cfg.hidden, 1), 1.0))(jax.random.split(kq))
        nets = Nets(actor, q, q, jnp.log(hyper["init_alpha"]))
        opt = (adam_init(actor), adam_init(q), adam_init(nets.log_alpha))
        es, obs = venv.reset(k_env, params)
        buf = replay_init(flat(obs), jnp.zeros((n, ad)), cap // n, dtype=jnp.dtype(cfg.obs_dtype))
        target_entropy = hyper["target_entropy_per_dim"] * ad

        def update(carry, k):
            nets, opt, buf, size, rms, r2 = carry
            k_idx, k_loss = jax.random.split(k)
            idx = jax.random.randint(k_idx, (cfg.batch_size,), 0, size)
            if n_max > 1:
                o, a, r, o2, term, disc = replay_get_n(buf, idx, n_max, hyper["n_step"], hyper["gamma"])
                mid, w = replay_path(buf, idx, n_max, hyper["n_step"], hyper["gamma"])
            else:
                (o, a, r, o2, term), disc = replay_get(buf, idx), hyper["gamma"]
            if cfg.norm_obs:
                o, o2 = rms_normalize(rms, o), rms_normalize(rms, o2)
            r = r * jnp.where(hyper["norm_reward"], 1.0 / jnp.sqrt(r2 + 1e-12), 1.0)
            if n_max > 1:
                m, ls = actor_dist(nets.actor, rms_normalize(rms, mid) if cfg.norm_obs else mid)
                k_path = jax.random.fold_in(k, 2)       # not from k_loss: fold_in(key, 1) equals split(key)[1], the key of the policy loss
                r = r + path_entropy(w, squashed_sample(m, ls, path_noise(k_path, *m.shape))[1], jnp.exp(nets.log_alpha))
            ql, pl, al = sac_losses(nets, {**hyper, "gamma": disc}, (o, a, r, o2, term), target_entropy, k_loss)
            lr = hyper["lr"]
            upd = lambda p, g, s: adam_update(p, g, s, lr, eps=1e-8, max_grad_norm=0.0)[:2]
            lq, gq = jax.value_and_grad(ql)(nets.q)
            q, oq = upd(nets.q, gq, opt[1])
            (_, mean_lp), gp = jax.value_and_grad(pl, has_aux=True)(nets.actor, q)
            actor, op = upd(nets.actor, gp, opt[0])
            log_alpha, oa = upd(nets.log_alpha, jax.grad(al)(nets.log_alpha, jax.lax.stop_gradient(mean_lp)), opt[2])
            log_alpha = jnp.where(hyper["learn_alpha"], log_alpha, nets.log_alpha)
            q_t = jax.tree.map(lambda t, x: (1 - hyper["tau"]) * t + hyper["tau"] * x, nets.q_target, q)
            return (Nets(actor, q, q_t, log_alpha), (op, oq, oa), buf, size, rms, r2), (lq, -mean_lp)

        def body(carry, inp):
            nets, opt, buf, rms, r2, es, o, z = carry
            t, k = inp
            k_act, k_uni, k_step, k_upd = jax.random.split(k, 4)
            m, s = actor_dist(nets.actor, rms_normalize(rms, o) if cfg.norm_obs else o)
            c = hyper["noise_corr"]
            z = c * z + jnp.sqrt(1.0 - c**2) * jax.random.normal(k_act, m.shape)
            a_pi, _ = squashed_sample(m, s, z)
            a = jnp.where(t < start_iters, jax.random.uniform(k_uni, m.shape, minval=-1.0, maxval=1.0), a_pi)
            es, next_obs, r, d, info = venv.step(es, codec.decode(a), k_step, params)
            o_next = flat(next_obs)
            term = (d & ~info["truncated"]).astype(jnp.float32)
            buf = replay_add(buf, a, r, term, d & info["truncated"], flat(info["terminal_obs"]), o_next)
            rms = rms_update(rms, o)
            w = 1.0 / (t + 1.0)
            r2 = r2 + w * (jnp.mean(r**2) - r2)
            size = jnp.minimum((t + 1) * n, cap)

            def learn(c):
                if sched.whole:
                    (nets, opt, *_), (lq, ent) = jax.lax.scan(update, c, jax.random.split(k_upd, n_updates))
                    return nets, opt, jnp.mean(lq), jnp.mean(ent)
                due = sched.after(t)
                (nets, opt, *_), (lq, ent) = jax.lax.scan(lambda c, x: jax.lax.cond(x[0] < due, update, lambda c, k: (c, (jnp.float32(0), jnp.float32(0))), c, x[1]),
                                                          c, (jnp.arange(n_updates), jax.random.split(k_upd, n_updates)))
                return nets, opt, jnp.sum(lq) / due, jnp.sum(ent) / due

            nets, opt, lq, ent = jax.lax.cond(t + 1 >= start_iters, learn,
                                              lambda c: (c[0], c[1], jnp.float32(0), jnp.float32(0)),
                                              (nets, opt, buf, size, rms, r2))
            log = (d, info["episode_return"], info["episode_length"], lq, ent, jnp.exp(nets.log_alpha))
            return (nets, opt, buf, rms, r2, es, o_next, z), log

        (nets, _, buf, rms, r2, *_), log = jax.lax.scan(
            body, (nets, opt, buf, rms_init(od), jnp.float32(1.0), es, flat(obs), jnp.zeros((n, ad))),
            (jnp.arange(iters), jax.random.split(k_loop, iters)))
        return SACPolicyParams(nets.actor, rms), nets, log, replay_lost(buf)

    if len(ov) != len(seeds) or any(set(o) - set(TRACED) for o in ov):
        raise ValueError(f"need one override dict per seed, with keys from {TRACED}")
    hyper = {k: jnp.asarray([getattr(replace(cfg, **o), k) for o in ov],
                            bool if k in ("learn_alpha", "norm_reward") else jnp.float32) for k in TRACED}
    keys = seeds if isinstance(seeds, jax.Array) else jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds])
    t0 = time.perf_counter()
    pp, nets, log, lost = jax.jit(jax.vmap(one_run))(keys, hyper)
    jax.block_until_ready(pp)
    jax.effects_barrier()
    wall = time.perf_counter() - t0
    check_replay(lost)
    done, ret, length, lq, ent, alpha = (np.asarray(x) for x in log)
    episodes = []
    for i in range(len(seeds)):
        t, e = np.nonzero(done[i])
        episodes.append({"env_step": ((t + 1) * n).tolist(), "return": ret[i][t, e].astype(float).tolist(),
                         "length": length[i][t, e].tolist()})
    return make_policy(env, params, cfg), pp, {
        "env_steps": steps, "start_steps": start_iters * n, "updates": sched.total(start_iters, iters), "wall_s": wall, "episodes": episodes, "nets": nets,
        "q_loss": lq, "entropy": ent, "alpha": alpha}

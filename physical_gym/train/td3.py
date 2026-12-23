# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""TD3 (twin delayed deep deterministic policy gradient) in pure JAX, whole loop in one ``jax.jit``.

Reference: Fujimoto, van Hoof, Meger, "Addressing Function Approximation Error in Actor-Critic
Methods", arXiv:1802.09477, Algorithm 1 and Section 6.1.

    target action                 pi'(s') + clip(N(0, 0.2), -0.5, 0.5), clipped to the action range
    target value                  r + gamma * min(Q1', Q2')
    delayed updates               policy and all target networks every ``policy_delay`` = 2 critic updates
    policy loss                   -Q1(s, pi(s))
    exploration                   ``start_steps`` uniform random actions, then pi(s) + N(0, 0.1)

Noise is in units of the normalised action ``[-1, 1]``. Differences to the paper:

* observations are normalised by running mean and variance and rewards are divided by their running
  root mean square (``norm_obs``, ``norm_reward``; the paper uses neither), because observations of
  physical plants span many orders of magnitude;
* batch 256 and learning rate 3e-4 instead of 100 and 1e-3, two layers of 256 instead of 400 and 300,
  so that TD3 and SAC run with the same networks (all of them can be set);
* ``noise_corr`` > 0 makes the exploration noise an AR(1) process with the same standard deviation
  (time-correlated noise, for tasks where independent noise averages out);
* ``policy_start`` and ``zero_init`` serve learning on top of a controller and are off by default;
* ``n_step`` > 1 sums that many rewards before the target networks are asked (``replay.replay_get_n``), so that a
  cost at the end of a long episode needs fewer target updates to reach its start;
* discrete action components are one coordinate cut in equal bins (``action_codec``).

Time-limit truncation is bootstrapped from the true last observation, termination is not.
"""
from __future__ import annotations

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
from .networks import RunningNormState, adam_init, adam_update, rms_init, rms_normalize, rms_update
from .replay import check_replay, replay_add, replay_get, replay_get_n, replay_init, replay_lost
from .sac import _mlp, _mlp_init, critic
from .schedule import UpdateSchedule, random_rounds
from .spaces_util import ObsFlattener


@dataclass(frozen=True)
class TD3Config:
    """Settings of the trainer."""
    total_steps: int = 100_000
    num_envs: int = 1
    grad_steps: float = 1  # critic updates per environment step; below 1: one update for several steps, at least one per round of the environments
    policy_delay: int = 2
    batch_size: int = 256
    buffer_size: int = 1_000_000
    hidden: int = 256
    start_steps: int | None = None   # None: min(1000, total_steps // 10)
    policy_start: int = 0            # environment steps before the first policy update (critics learn alone)
    zero_init: bool = False          # the policy starts at exactly zero action
    norm_obs: bool = True
    # the fields below may differ between runs that are trained in parallel
    lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    expl_noise: float = 0.1
    noise_corr: float = 0.0
    target_noise: float = 0.2
    target_noise_clip: float = 0.5
    norm_reward: bool = True
    n_step: int = 1


TRACED = ("lr", "gamma", "tau", "expl_noise", "noise_corr", "target_noise", "target_noise_clip", "norm_reward", "n_step")


class TD3PolicyParams(NamedTuple):
    """Actor and the statistics that standardise its input."""
    actor: Any
    obs_rms: RunningNormState


class Nets(NamedTuple):
    """Networks of the learner and their targets."""
    actor: Any
    q: Any
    actor_target: Any
    q_target: Any


def actor_mean(actor, o):
    """Action in [-1, 1]."""
    return jnp.tanh(_mlp(actor, o))


def td3_target(nets: Nets, gamma, reward, next_obs, terminal, noise):
    """Clipped double-Q target; ``noise`` is the already clipped smoothing noise."""
    a2 = jnp.clip(actor_mean(nets.actor_target, next_obs) + noise, -1.0, 1.0)
    return reward + gamma * (1.0 - terminal) * jnp.min(critic(nets.q_target, next_obs, a2), 0)


def make_policy(env: Env, params, cfg: TD3Config) -> Policy:
    """The trained actor as a `Policy` of the environment."""
    flat, codec = ObsFlattener(env.observation_space(params)), BoxCodec(env.action_space(params))

    def apply(pp, carry, obs, done, key):
        o = flat(obs)
        return codec.decode(actor_mean(pp.actor, rms_normalize(pp.obs_rms, o) if cfg.norm_obs else o)), carry

    return Policy(apply, lambda n: ())


@full_precision
def train_td3(env: Env, params, cfg: TD3Config, seeds: Sequence[int] | jax.Array,
              overrides: Sequence[dict] | None = None):
    """Train ``len(seeds)`` independent runs in one ``vmap``. ``seeds``: integers, or keys ``[runs, 2]``.

    ``overrides[i]`` may change the fields in ``TRACED`` for run ``i``. Returns ``(policy,
    policy_params, log)``; the leaves of ``policy_params`` have a leading axis of ``len(seeds)``.
    ``log["env_steps"]`` is the number of environment steps of ONE run."""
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
    n_max = max(int(o.get("n_step", cfg.n_step)) for o in ov)      # 1: the usual target, same program as without the option
    first_policy = int(sched.before(int(cfg.policy_start) // n))          # in critic updates

    def one_run(key, hyper):
        k_net, k_env, k_loop = jax.random.split(key, 3)
        ka, kq = jax.random.split(k_net)
        actor = _mlp_init(ka, (od, cfg.hidden, cfg.hidden, ad), 0.0 if cfg.zero_init else 0.01)
        q = jax.vmap(lambda k: _mlp_init(k, (od + ad, cfg.hidden, cfg.hidden, 1), 1.0))(jax.random.split(kq))
        nets = Nets(actor, q, actor, q)
        opt = (adam_init(actor), adam_init(q))
        es, obs = venv.reset(k_env, params)
        buf = replay_init(flat(obs), jnp.zeros((n, ad)), cap // n)
        norm = (lambda rms, o: rms_normalize(rms, o)) if cfg.norm_obs else (lambda rms, o: o)
        lr = hyper["lr"]
        upd = lambda p, g, s: adam_update(p, g, s, lr, eps=1e-8, max_grad_norm=0.0)[:2]

        def update(carry, inp):
            nets, opt, buf, size, rms, r2 = carry
            k, i = inp
            k_idx, k_eps = jax.random.split(k)
            idx = jax.random.randint(k_idx, (cfg.batch_size,), 0, size)
            if n_max > 1:
                o, a, r, o2, term, disc = replay_get_n(buf, idx, n_max, hyper["n_step"], hyper["gamma"])
            else:
                (o, a, r, o2, term), disc = replay_get(buf, idx), hyper["gamma"]
            o, o2 = norm(rms, o), norm(rms, o2)
            r = r * jnp.where(hyper["norm_reward"], 1.0 / jnp.sqrt(r2 + 1e-12), 1.0)
            eps = jnp.clip(hyper["target_noise"] * jax.random.normal(k_eps, a.shape),
                           -hyper["target_noise_clip"], hyper["target_noise_clip"])
            y = jax.lax.stop_gradient(td3_target(nets, disc, r, o2, term, eps))
            lq, gq = jax.value_and_grad(lambda q: jnp.sum(jnp.mean((critic(q, o, a) - y) ** 2, -1)))(nets.q)
            q, oq = upd(nets.q, gq, opt[1])

            def delayed(_):
                gp = jax.grad(lambda p: -jnp.mean(critic(q, o, actor_mean(p, o))[0]))(nets.actor)
                actor, op = upd(nets.actor, gp, opt[0])
                soft = lambda t, x: jax.tree.map(lambda u, v: (1 - hyper["tau"]) * u + hyper["tau"] * v, t, x)
                return actor, op, soft(nets.actor_target, actor), soft(nets.q_target, q)

            actor, op, a_t, q_t = jax.lax.cond((oq.step % cfg.policy_delay == 0) & (i >= first_policy), delayed,
                                               lambda _: (nets.actor, opt[0], nets.actor_target, nets.q_target), None)
            return (Nets(actor, q, a_t, q_t), (op, oq), buf, size, rms, r2), lq

        def body(carry, inp):
            nets, opt, buf, rms, r2, es, o, z = carry
            t, k = inp
            k_act, k_uni, k_step, k_upd = jax.random.split(k, 4)
            c = hyper["noise_corr"]
            z = c * z + jnp.sqrt(1.0 - c**2) * jax.random.normal(k_act, z.shape)
            a_pi = jnp.clip(actor_mean(nets.actor, norm(rms, o)) + hyper["expl_noise"] * z, -1.0, 1.0)
            a = jnp.where(t < start_iters, jax.random.uniform(k_uni, a_pi.shape, minval=-1.0, maxval=1.0), a_pi)
            es, next_obs, r, d, info = venv.step(es, codec.decode(a), k_step, params)
            term = (d & ~info["truncated"]).astype(jnp.float32)
            o1 = flat(next_obs)
            buf = replay_add(buf, a, r, term, d & info["truncated"], flat(info["terminal_obs"]), o1)
            rms = rms_update(rms, o)
            r2 = r2 + (jnp.mean(r**2) - r2) / (t + 1.0)
            size = jnp.minimum((t + 1) * n, cap)

            def learn(c):
                inp = jax.random.split(k_upd, n_updates), sched.before(t) + jnp.arange(n_updates)
                if sched.whole:
                    (nets, opt, *_), lq = jax.lax.scan(update, c, inp)
                    return nets, opt, jnp.mean(lq)
                due = sched.after(t)
                (nets, opt, *_), lq = jax.lax.scan(lambda c, x: jax.lax.cond(x[0] < due, update, lambda c, k: (c, jnp.float32(0)), c, x[1]), c, (jnp.arange(n_updates), inp))
                return nets, opt, jnp.sum(lq) / due

            nets, opt, lq = jax.lax.cond(t + 1 >= start_iters, learn, lambda c: (c[0], c[1], jnp.float32(0)),
                                         (nets, opt, buf, size, rms, r2))
            return (nets, opt, buf, rms, r2, es, o1, z), (d, info["episode_return"], lq)

        (nets, _, buf, rms, *_), log = jax.lax.scan(
            body, (nets, opt, buf, rms_init(od), jnp.float32(1.0), es, flat(obs), jnp.zeros((n, ad))),
            (jnp.arange(iters), jax.random.split(k_loop, iters)))
        return TD3PolicyParams(nets.actor, rms), nets, log, replay_lost(buf)

    if len(ov) != len(seeds) or any(set(o) - set(TRACED) for o in ov):
        raise ValueError(f"need one override dict per seed, with keys from {TRACED}")
    hyper = {k: jnp.asarray([getattr(replace(cfg, **o), k) for o in ov],
                            bool if k == "norm_reward" else jnp.float32) for k in TRACED}
    keys = seeds if isinstance(seeds, jax.Array) else jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds])
    t0 = time.perf_counter()
    pp, nets, log, lost = jax.block_until_ready(jax.jit(jax.vmap(one_run))(keys, hyper))
    wall = time.perf_counter() - t0
    check_replay(lost)
    done, ret, lq = (np.asarray(x) for x in log)
    episodes = []
    for i in range(len(seeds)):
        t, e = np.nonzero(done[i])
        episodes.append({"env_step": ((t + 1) * n).tolist(), "return": ret[i][t, e].astype(float).tolist()})
    return make_policy(env, params, cfg), pp, {"env_steps": steps, "start_steps": start_iters * n, "updates": sched.total(start_iters, iters), "wall_s": wall,
                                               "episodes": episodes, "nets": nets, "q_loss": lq}

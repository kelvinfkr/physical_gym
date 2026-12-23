# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The referee: scores a policy on the plant. This is the only module that reads privileged
plant information (through ``Plant.scored_step``). Learning code must not import it for anything
but the final report; plant steps taken here are *not* part of an algorithm's budget because the
algorithm never sees their outcome.

Every policy is scored on the same episodes: episode i always uses plant instance, initial state
and noise stream derived from ``fold_in(key, i)``."""
from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from ..core.fast import map_batched
from ..train.spaces_util import ObsFlattener


def make_evaluator(pair, act_fn: Callable, episodes: int = 256, flat_obs: bool = True, init_carry=None, block: int | None = 1):
    """Build the referee for one policy class.

    Stateless policy (default): ``act_fn(policy_params, obs, key) -> action``.
    Policy with memory (``init_carry`` given, a pytree for ONE environment, or a callable
    ``init_carry(policy_params) -> pytree``): ``act_fn(policy_params, carry, obs, first, key) ->
    (action, carry)``; ``first`` is True on the first step of an episode. Warm-started planners and
    recurrent policies use this form.

    ``action`` is the flat action in ``[-1, 1]^d`` of one environment; ``obs`` is the flat
    observation vector, or the raw observation pytree with ``flat_obs=False``.
    Returns jit-compiled ``evaluate(policy_params, key) -> dict`` of per-episode arrays. ``evaluate.many`` takes parameters with a leading
    axis (checkpoints or seeds), scores ``block`` of them at a time in one program (None: all at once; 1 for planners) and
    returns arrays with that axis in front."""
    plant = pair.plant
    flatten = ObsFlattener(plant.observation_space())
    prep = flatten if flat_obs else (lambda o: o)
    T = int(pair.episode_steps)

    def one_episode(pp, key):
        k_reset, k_run = jax.random.split(key)
        s, o = plant.reset(k_reset)

        def step(c, k):
            s, o, active, ret, length, viol, costs, mem = c
            k_a, k_e = jax.random.split(k)
            if init_carry is None:
                u = act_fn(pp, prep(o), k_a)
            else:
                u, mem = act_fn(pp, mem, prep(o), length == 0, k_a)
            s2, o2, r, d, info = plant.scored_step(s, u, k_e)
            a = active.astype(jnp.float32)
            ret = ret + a * jnp.where(active, r, 0.0)
            length = length + active.astype(jnp.int32)
            v = pair.violations(info)
            viol = {n: viol[n] | (active & jnp.asarray(v[n], jnp.bool_)) for n in viol}
            costs = {n: costs[n] + a * jnp.where(active, info["costs"][n], 0.0) for n in costs}
            keep = lambda new, old: jax.tree.map(lambda x, y: jnp.where(active, x, y), new, old)
            return (keep(s2, s), keep(o2, o), active & ~d, ret, length, viol, costs, mem), None

        z = jnp.float32(0.0)
        proto = jax.eval_shape(lambda: plant.scored_step(s, jnp.zeros((plant.act_dim,)), key)[4])
        viol0 = {n: jnp.bool_(False) for n in pair.violations(proto)}
        costs0 = {n: z for n in proto["costs"]}
        mem0 = init_carry(pp) if callable(init_carry) else init_carry
        c, _ = jax.lax.scan(step, (s, o, jnp.bool_(True), z, jnp.int32(0), viol0, costs0, mem0),
                            jax.random.split(k_run, T))
        _, _, _, ret, length, viol, costs, _ = c
        return {"return": ret, "length": length, "violations": viol, "costs": costs}

    def score(pp, key):
        keys = jax.vmap(lambda i: jax.random.fold_in(key, i))(jnp.arange(episodes))
        return jax.vmap(one_episode, in_axes=(None, 0))(pp, keys)

    @jax.jit
    def many(pps, key):
        if block is None:
            return jax.vmap(score, in_axes=(0, None))(pps, key)
        return map_batched(lambda pp: score(pp, key), pps, None if block == 1 else block)

    return _Evaluator(jax.jit(score), many)


class _Evaluator:
    def __init__(self, one, many):
        self._one, self.many = one, many

    def __call__(self, policy_params, key) -> dict:
        return self._one(policy_params, key)


def summarize(ep: dict) -> dict:
    """Host-side summary of the per-episode arrays of one evaluation."""
    ret = np.asarray(ep["return"], np.float64)
    n = len(ret)
    k = max(1, int(np.ceil(0.05 * n)))
    viol = {m: np.asarray(v, bool) for m, v in ep["violations"].items()}
    any_v = np.any(np.stack(list(viol.values())), axis=0) if viol else np.zeros(n, bool)
    return {
        "eval_episodes": int(n),
        "eval_mean_return": float(ret.mean()),
        "eval_std_return": float(ret.std()),
        "eval_cvar5_return": float(np.sort(ret)[:k].mean()),
        "eval_min_return": float(ret.min()),
        "eval_violation_rate": float(any_v.mean()),
        "eval_violation_rates": {m: float(v.mean()) for m, v in viol.items()},
        "eval_mean_length": float(np.asarray(ep["length"]).mean()),
        "eval_costs_per_episode": {m: float(np.asarray(v, np.float64).mean()) for m, v in ep["costs"].items()},
    }

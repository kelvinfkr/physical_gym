# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Scoring: run policies on the fixed evaluation instances and return per-episode numbers.

A policy is called with the observation, its own memory, the first-step flag and a random key. It
has no other argument, so nothing privileged can reach it. Instance i (hidden parameters, initial
state, disturbance and sensor noise) is the same for every policy and every training seed. All
training seeds are scored in one compiled call; only the per-episode sums come back to the host.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..core.env import tree_where
from ..core.rollout import as_policy
from .precision import full_precision
from ..core.fast import map_batched
from .protocol import PROTOCOL


def over_seeds(run, block: int | None):
    """Map ``run(policy_params, key)`` over the leading axis. ``block=None`` runs all seeds side by side (``vmap``).
    A number runs that many at a time. A policy that plans should use 1: under ``vmap`` a ``lax.cond`` computes
    both branches, so a planner that skips the search on most steps would search on every one of them, and the
    compiler has to hold all of it at once."""
    if block is None:
        return jax.vmap(run)
    if block == 1:
        return lambda pp, k: jax.lax.map(lambda x: run(*x), (pp, k))
    return lambda pp, k: map_batched(lambda x: run(*x), (pp, k), int(block))


def _fits(compiled) -> None:
    """Refuse a program that cannot fit, with a message that says what to change."""
    mem, dev = compiled.memory_analysis(), jax.devices()[0]
    limit = (dev.memory_stats() or {}).get("bytes_limit")
    need = 0 if mem is None else mem.temp_size_in_bytes + mem.output_size_in_bytes + mem.argument_size_in_bytes
    if limit and need > limit:
        raise MemoryError(f"the evaluation needs {need / 2**30:.1f} GiB, the device offers {limit / 2**30:.1f} GiB: "
                          "evaluate fewer training seeds at a time (block)")


def refuse_smoothed(env) -> None:
    """Refuse an environment whose own costs were smoothed for gradients (``mbrl.scenarios.smooth_costs``), wherever it sits under wrappers."""
    while env is not None:
        if getattr(env, "changes_reward", False) or getattr(env, "smooth", False) is True:
            raise ValueError(f"{type(env).__name__}: smoothed costs are for training; scores use the reward of the environment")
        env = getattr(env, "_env", None) or getattr(env, "env", None)


@full_precision
def run_episodes(plant, policy, policy_params, keys: jax.Array, horizon: int, violations,
                 noise_seeds=(0,), block: int | None = None, noise_root=None) -> dict[str, np.ndarray]:
    """Arrays ``[len(noise_seeds), len(keys)]``. ``policy_params`` has a leading axis over the seeds,
    or is None. ``violations(info) -> {name: bool}``. Steps after the end of an episode are ignored.
    ``block``: see ``over_seeds``; the numbers do not depend on it."""
    program, args = episode_program(plant, policy, policy_params, keys, horizon, violations, noise_seeds, block, noise_root)
    compiled = program.lower(*args).compile()
    _fits(compiled)
    acc, alive = jax.device_get(compiled(*args))
    if not acc["finite"].all():
        raise FloatingPointError(f"{int((~acc['finite']).sum())} episodes returned a non-finite reward")
    if alive.any():
        raise RuntimeError(f"{int(alive.sum())} episodes were still running after {horizon} steps: wrong horizon")
    return acc


def episode_program(plant, policy, policy_params, keys, horizon, violations, noise_seeds=(0,), block=None, noise_root=None):
    """The jitted function behind ``run_episodes`` and its arguments."""
    refuse_smoothed(plant)
    policy = as_policy(policy)
    n = keys.shape[0]
    root = jax.random.PRNGKey(PROTOCOL["policy_noise_seed"]) if noise_root is None else noise_root
    k_noise = jnp.stack([jax.random.fold_in(root, int(s)) for s in noise_seeds])

    def run(pp, k_noise):
        ks = jax.vmap(jax.random.split)(keys)
        state, obs = jax.vmap(plant.reset)(ks[:, 0])

        def body(c, t):
            state, obs, carry, alive, acc = c
            a, carry = policy.apply(pp, carry, obs, jnp.full(n, t == 0), jax.random.fold_in(k_noise, t))
            step_keys = jax.vmap(lambda k: jax.random.fold_in(k, t))(ks[:, 1])
            s1, o1, r, d, info = jax.vmap(plant.scored_step)(state, a, step_keys)
            v = {k: jnp.asarray(x, bool).reshape(n, -1).any(-1) for k, x in violations(info).items()}
            any_v = jnp.stack([jnp.zeros(n, bool), *v.values()]).any(0)
            add = lambda tot, x: tot + jnp.where(alive, x, 0)
            new = dict(acc)
            new["return"] = add(acc["return"], r)
            new["length"] = add(acc["length"], 1)
            new["violation_steps"] = add(acc["violation_steps"], any_v.astype(jnp.int32))
            new["terminated"] = acc["terminated"] | (alive & d & ~info["truncated"])
            new["finite"] = acc["finite"] & (~alive | jnp.isfinite(r))
            new["violation"] = {k: add(acc["violation"].get(k, jnp.zeros(n, jnp.int32)), x.astype(jnp.int32)) for k, x in v.items()}
            new["costs"] = {k: add(acc["costs"].get(k, jnp.zeros(n)), x.reshape(n, -1).sum(-1))
                            for k, x in info.get("costs", {}).items()}
            if "success" in info:
                new["success"] = jnp.where(alive, info["success"], acc["success"])
            state, obs = tree_where(alive, s1, state), tree_where(alive, o1, obs)
            return (state, obs, carry, alive & ~d, new), None

        zero = {"return": jnp.zeros(n), "length": jnp.zeros(n, jnp.int32), "violation_steps": jnp.zeros(n, jnp.int32),
                "terminated": jnp.zeros(n, bool), "finite": jnp.ones(n, bool), "violation": {}, "costs": {}}
        c0 = (state, obs, policy.init_carry(n), jnp.ones(n, bool))
        full = {**zero, "success": jnp.zeros(n, bool)}
        shape = jax.eval_shape(lambda c: body(c, jnp.int32(0))[0], c0 + (full,))[4]
        zeros = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), {k: shape[k] for k in ("violation", "costs")})
        (_, _, _, alive, acc), _ = jax.lax.scan(body, c0 + ({**full, **zeros},), jnp.arange(horizon))
        return acc, alive

    return jax.jit(over_seeds(run, block)), (policy_params, k_noise)


def has_success_flag(plant) -> bool:
    k, a = jax.random.PRNGKey(0), jnp.zeros(plant.act_dim)
    return "success" in jax.eval_shape(lambda: plant.scored_step(plant.reset(k)[0], a, k)[4])


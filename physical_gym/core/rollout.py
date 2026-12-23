# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Policies and scan-based rollouts.

Policy contract (recurrent policies are first-class):

    action, carry = policy.apply(policy_params, carry, obs, done, key)
    carry0 = policy.init_carry(batch_size)

`obs` and `done` have a leading batch axis [N]; `done[i]` is True when obs[i] is the FIRST
observation of an episode (initial reset or auto-reset after the previous step ended an episode).
`rollout` already resets the carry to init_carry where done before calling apply, so a policy may
ignore `done`; PureJaxRL-style RNNs can use it themselves. A plain function fn(key, obs) -> action
is accepted anywhere a Policy is (wrapped by `as_policy`).
"""
from __future__ import annotations

import functools
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp

from .env import Env, tree_where
from .wrappers import AutoReset, EpisodeStats, FreezeDone, VecEnv


class Policy(NamedTuple):
    """A policy as two pure functions, so that recurrent and planning policies look like any other."""
    apply: Callable       # (policy_params, carry, obs, done, key) -> (action, carry)
    init_carry: Callable  # (batch_size) -> carry pytree with leading axis batch_size


def _no_carry(n):
    return ()


@functools.lru_cache(maxsize=256)
def as_policy(fn) -> Policy:
    """Turn fn(key, obs) -> action (batched obs) into a memoryless Policy. A Policy passes through."""
    if isinstance(fn, Policy):
        return fn
    return Policy(apply=lambda pp, carry, obs, done, key: (fn(key, obs), carry), init_carry=_no_carry)


KEY_OF_POLICY = 0x5EC0          # far above any number of keys that a split makes: split(key, n)[i] equals fold_in(key, i) for i < n


@functools.lru_cache(maxsize=256)
def with_own_keys(policy: Policy) -> Policy:
    """The policy with random keys that no environment, estimator or draw of parameters gets. It cannot repeat their draws."""
    return Policy(lambda pp, carry, obs, done, key: policy.apply(pp, carry, obs, done, jax.random.fold_in(key, KEY_OF_POLICY)), policy.init_carry)


def random_policy(env: Env, params, batched_params: bool = False) -> Policy:
    """Uniform samples from env.action_space, one per env of the batch."""

    def apply(pp, carry, obs, done, key):
        n = jax.tree.leaves(obs)[0].shape[0]
        keys = jax.random.split(key, n)
        if batched_params:
            act = jax.vmap(lambda k, p: env.action_space(p).sample(k))(keys, params)
        else:
            act = jax.vmap(env.action_space(params).sample)(keys)
        return act, carry

    return Policy(apply, _no_carry)


class Transition(NamedTuple):
    """Recorded steps of a rollout, time first."""
    obs: Any        # [T, N, ...] obs the action was chosen on
    action: Any
    reward: jax.Array
    done: jax.Array  # episode ended at this step (terminated or truncated; see info["truncated"])
    first: jax.Array  # obs was the first of an episode (= the `done` flag passed to the policy)
    info: dict


class RolloutState(NamedTuple):
    """Where a rollout stopped, so that the next one can continue."""
    env_state: Any
    obs: Any
    done: jax.Array   # [N] True where obs is the first of an episode
    carry: Any


def make_vec_env(env: Env, num_envs: int, auto_reset: bool = True, batched_params: bool = False,
                 episode_stats: bool = False):
    """VecEnv([EpisodeStats](AutoReset(env) | FreezeDone(env)))."""
    inner = AutoReset(env) if auto_reset else FreezeDone(env)
    return VecEnv(EpisodeStats(inner) if episode_stats else inner, num_envs, batched_params)


def rollout_init(venv: VecEnv, params, policy, key) -> RolloutState:
    """Reset all environments and the memory of the policy."""
    policy = as_policy(policy)
    s, obs = venv.reset(key, params)
    n = venv.num_envs
    return RolloutState(s, obs, jnp.ones(n, bool), policy.init_carry(n))


def _run(venv, policy, num_steps, params, policy_params, key, init):
    k_reset, k_loop = jax.random.split(key)
    if init is None:
        init = rollout_init(venv, params, policy, k_reset)
    n = venv.num_envs

    def body(rs, k):
        k_pol, k_env = jax.random.split(k)
        carry = tree_where(rs.done, policy.init_carry(n), rs.carry)
        action, carry = policy.apply(policy_params, carry, rs.obs, rs.done, k_pol)
        s, obs, r, d, info = venv.step(rs.env_state, action, k_env, params)
        # without auto-reset the policy keeps being told `done` after the end; the record marks only real starts
        first = rs.done & ~info["frozen"] if "frozen" in info else rs.done
        tr = Transition(rs.obs, action, r, d, first, info)
        return RolloutState(s, obs, d, carry), tr

    last, trans = jax.lax.scan(body, init, jax.random.split(k_loop, num_steps))
    return trans, last


@functools.lru_cache(maxsize=64)
def _compiled(env, policy, num_steps, num_envs, auto_reset, batched_params, episode_stats):
    venv = make_vec_env(env, num_envs, auto_reset, batched_params, episode_stats)
    return jax.jit(functools.partial(_run, venv, policy, num_steps))


def rollout(env: Env, params, policy, key, num_steps: int, num_envs: int = 1, *,
            policy_params=None, auto_reset: bool = True, batched_params: bool = False,
            init: RolloutState | None = None, jit: bool = True, episode_stats: bool = False):
    """Run `num_envs` envs for `num_steps` steps with lax.scan.

    Returns (Transition with leaves [num_steps, num_envs, ...], last RolloutState). Pass the last
    state back as `init` to continue (e.g. PPO iterations); the env stack is
    VecEnv(AutoReset(env)) (VecEnv(FreezeDone(env)) with auto_reset=False), so `env` may
    already carry per-episode wrappers (History, WithPrivileged); episode_stats=True adds
    EpisodeStats OUTSIDE AutoReset, where it must be. Key use: key -> (k_reset, k_loop); step t uses
    split(k_loop, T)[t] -> (k_policy, k_env), so the env's random stream does not depend on the
    policy's (same exogenous noise across policies). Traceable: may be called inside jax.jit
    (then pass jit=False or leave it, nested jit is free).
    """
    policy = as_policy(policy)
    if jit:
        try:
            fn = _compiled(env, policy, int(num_steps), int(num_envs), bool(auto_reset), bool(batched_params),
                           bool(episode_stats))
        except TypeError:  # unhashable env
            venv = make_vec_env(env, num_envs, auto_reset, batched_params, episode_stats)
            fn = jax.jit(functools.partial(_run, venv, policy, int(num_steps)))
    else:
        venv = make_vec_env(env, num_envs, auto_reset, batched_params, episode_stats)
        fn = functools.partial(_run, venv, policy, int(num_steps))
    return fn(params, policy_params, key, init)

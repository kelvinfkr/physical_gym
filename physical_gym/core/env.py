# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The functional environment contract and a few pytree helpers.

    state, obs = env.reset(key, params)
    state, obs, reward, done, info = env.step(state, action, key, params)

Everything is a pure function of its arguments (no hidden Python state that changes between
calls), so `jit`, `vmap`, `lax.scan` and ensemble propagation under *believed* parameters all
work. See docs/api.md for the full contract (done/truncation, info keys, units).
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import spaces as S

OBS_LEVELS = ("full", "sensors_ideal", "sensors")
"""Observation tracks. "full": the simulator state needed for control (oracle track).
"sensors_ideal": the instrumented view (same sensors, sampling, delays) without measurement noise.
"sensors": the realistic instrumented view incl. noise / dropout. An env lists what it supports in
`Env.obs_levels`."""


class EmptyParams(NamedTuple):
    """Params of an env whose instance parameters are all compile-time constants."""


class Env:
    """Base class of every scenario. Subclasses implement at least `default_params`, `reset`,
    `step`, `observation_space`, `action_space`; the rest is optional.

    Class attributes:
      name        registry-style id, e.g. "toy-tank-v1"
      obs_levels  observation tracks this env supports (subset of OBS_LEVELS)
      dt_s        control interval in seconds (metadata; used by exporter and age fields)
      step_batch  None, or a method step_batch(states, actions, keys, params, batched_params)
                  that equals vmap(step) up to solver tolerance but works on the whole batch
                  (fixed-iteration solvers, "compact the unconverged sub-batch", shared GEMMs).
      log_likelihood  None, or a method log_likelihood(obs, state, params) -> scalar for filters.
    """

    name: str = "env"
    obs_levels: tuple = ("full",)
    obs_level: str = "full"
    dt_s: float | None = None
    step_batch: Callable | None = None
    log_likelihood: Callable | None = None

    # ---- required -------------------------------------------------------------------------
    def default_params(self) -> Any:
        return EmptyParams()

    def reset(self, key: jax.Array, params) -> tuple[Any, Any]:
        raise NotImplementedError

    def step(self, state, action, key: jax.Array, params) -> tuple[Any, Any, jax.Array, jax.Array, dict]:
        raise NotImplementedError

    def observation_space(self, params) -> S.Space:
        raise NotImplementedError

    def action_space(self, params) -> S.Space:
        raise NotImplementedError

    # ---- observation model / information ----------------------------------------------------
    def observe(self, state, params, key: jax.Array):
        """Sensor read-out of `state` at the configured obs_level. reset/step call it. Stateful
        parts of the sensor model (sampling, delay, sample-and-hold) live in `state`; `key` is for
        instantaneous noise."""
        raise NotImplementedError

    def privileged(self, state, params):
        """True hidden state and hidden per-episode parameters (for asymmetric critics and
        oracle baselines). Never part of the policy input. Default: the whole state."""
        return state

    # ---- rendering ----------------------------------------
    def render_spec(self, params) -> dict:
        """JSON-able dict: geometry, layers, variables (unit, range, colormap), events, series."""
        raise NotImplementedError

    def frame(self, state, params) -> dict:
        """Dict name -> array to draw for the TRUE state (fixed shapes)."""
        raise NotImplementedError

    def observed_frame(self, obs, params) -> dict:
        """Optional: what the agent sees, drawable next to the truth."""
        raise NotImplementedError

    # ---- conveniences -----------------------------------------------------------------------
    @property
    def unwrapped(self) -> "Env":
        return self

    def __repr__(self):
        return f"{type(self).__name__}(name={self.name!r}, obs_level={self.obs_level!r})"


def implements(env, method: str) -> bool:
    """True if `env` overrides an optional base method (render_spec, frame, observed_frame...)."""
    fn = getattr(type(env), method, None)
    base = getattr(Env, method, None)
    if isinstance(env, Wrapper):
        return implements(env.env, method) if fn is getattr(Wrapper, method, None) else fn is not base
    return fn is not None and fn is not base


class Wrapper(Env):
    """Forwards everything to `env`. Wrappers that wrap the state keep the inner state in a field
    named `env_state` so that `unwrap_state` can reach the scenario's own state."""

    def __init__(self, env: Env):
        self.env = env

    def __getattr__(self, name):  # only called for attributes not found normally
        if name == "env":
            raise AttributeError(name)
        return getattr(self.env, name)

    name = property(lambda self: self.env.name)
    obs_levels = property(lambda self: self.env.obs_levels)
    obs_level = property(lambda self: self.env.obs_level)
    dt_s = property(lambda self: self.env.dt_s)
    step_batch = None  # wrappers that change step() must define their own step_batch
    log_likelihood = property(lambda self: None)

    def default_params(self):
        return self.env.default_params()

    def reset(self, key, params):
        return self.env.reset(key, params)

    def step(self, state, action, key, params):
        return self.env.step(state, action, key, params)

    def observation_space(self, params):
        return self.env.observation_space(params)

    def action_space(self, params):
        return self.env.action_space(params)

    def observe(self, state, params, key):
        return self.env.observe(unwrap_state(state), params, key)

    def privileged(self, state, params):
        return self.env.privileged(unwrap_state(state), params)

    def render_spec(self, params):
        return self.env.render_spec(params)

    def frame(self, state, params):
        return self.env.frame(unwrap_state(state), params)

    def observed_frame(self, obs, params):
        return self.env.observed_frame(obs, params)

    @property
    def unwrapped(self):
        return self.env.unwrapped


def unwrap_state(state):
    """Strip wrapper state layers (fields named `env_state`)."""
    while hasattr(state, "env_state"):
        state = state.env_state
    return state


# ---- pytree helpers -------------------------------------------------------------------------
def tree_where(cond, a, b):
    """Leaf-wise where(cond, a, b); `cond` has the leading (batch) shape of the leaves."""
    cond = jnp.asarray(cond)

    def sel(x, y):
        c = cond.reshape(cond.shape + (1,) * (jnp.ndim(x) - cond.ndim))
        return jnp.where(c, x, y)

    return jax.tree.map(sel, a, b)


def tile_params(params, n: int):
    """Stack `params` n times along a new leading axis (per-env params for VecEnv)."""
    return jax.tree.map(lambda x: jnp.broadcast_to(jnp.asarray(x), (n,) + jnp.shape(x)), params)


def stack_trees(trees):
    """Stack a list of pytrees with identical structure along a new leading axis."""
    return jax.tree.map(lambda *xs: jnp.stack(xs), *trees)


def index_tree(tree, i):
    """Entry `i` of every leaf."""
    return jax.tree.map(lambda x: x[i], tree)


def flatten_tree(tree, dtype=jnp.float32) -> jax.Array:
    """Concatenate all leaves of a single-env pytree into one vector (e.g. privileged critic input)."""
    leaves = jax.tree.leaves(tree)
    if not leaves:
        return jnp.zeros((0,), dtype)
    return jnp.concatenate([jnp.ravel(jnp.asarray(x)).astype(dtype) for x in leaves])


def batch_step(env: Env, states, actions, keys, params, batched_params: bool = False):
    """Step a batch: env.step_batch if the env provides one, else vmap(env.step).
    `keys` holds one key per env. With batched_params the params leaves have a leading batch axis."""
    if env.step_batch is not None:
        return env.step_batch(states, actions, keys, params, batched_params)
    pa = 0 if batched_params else None
    return jax.vmap(env.step, in_axes=(0, 0, 0, pa))(states, actions, keys, params)


def batch_reset(env: Env, keys, params, batched_params: bool = False):
    """`env.reset` for a batch of keys; `batched_params`: one set of parameters per key."""
    pa = 0 if batched_params else None
    return jax.vmap(env.reset, in_axes=(0, pa))(keys, params)


def ensemble_step(env: Env, states, action, keys, params, *, batched_action: bool = False,
                  batched_params: bool = False):
    """Propagate an ensemble of states (e.g. particles of a filter) with the env's own `step`.

    states[N]: ensemble; action: one action for all members (or [N] with batched_action);
    keys[N]: one key per member; params: shared or [N] (batched_params) *believed* parameters,
    which may differ from the true ones. Returns (states, obs, reward, done, info), each [N].
    """
    n = keys.shape[0]
    if not batched_action:
        action = jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), action)
    return batch_step(env, states, action, keys, params, batched_params)


def check_finite(tree) -> bool:
    """Host-side: True if every floating leaf is finite (test helper)."""
    ok = True
    for x in jax.tree.leaves(tree):
        x = np.asarray(x)
        if np.issubdtype(x.dtype, np.floating):
            ok &= bool(np.all(np.isfinite(x)))
    return ok

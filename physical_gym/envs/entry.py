# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""What the public entry points (`pg.make`, `assim.make`, `pg.evaluate`, `pg.learn`) do in front of a task of the package:
limit the action to the action space, and refuse 64-bit mode where a task does not support it. `core.make` does neither."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..core import spaces as S
from ..core.env import Env, Wrapper, batch_step

ONLY_32_BIT = ("adaptive-optics", "loon-balloon", "tokamak")          # beginnings of names: plants, twins and neural versions


def check_precision(name: str) -> None:
    """Refuse a task that does not run in the 64-bit mode of JAX."""
    if jax.config.jax_enable_x64 and name.startswith(ONLY_32_BIT):
        raise RuntimeError(f"{name} supports only JAX's default 32-bit mode, but 64-bit mode is on. Leave JAX_ENABLE_X64 unset, or call "
                           "jax.config.update('jax_enable_x64', False) before you make the environment.")


@jax.custom_jvp
def _opaque(x):
    """`x`. The compiler treats an action at a bound like any other: the same result to the last bit, however it came there."""
    return jax.lax.optimization_barrier(x)


_opaque.defjvp(lambda x, dx: (_opaque(*x), *dx))                       # JAX 0.5 has no derivative of the barrier


def limit(space: S.Space, action, *, boxes=True):
    """`action` with every number of a floating-point `Box` limited to its bounds. Values inside, also exactly on a bound, keep their value
    and their derivative; NaN stays NaN; choices are rounded to the nearest valid integer."""
    if isinstance(space, S.Dict):
        return {k: limit(space[k], v, boxes=boxes) if k in space.spaces else v for k, v in action.items()}
    if isinstance(space, S.Tuple):
        return tuple(limit(s, v, boxes=boxes) for s, v in zip(space.spaces, action))
    if isinstance(space, (S.Discrete, S.MultiDiscrete)):
        lo, hi = (space.start, space.start + space.n - 1) if isinstance(space, S.Discrete) else (0, space.nvec - 1)
        x = jnp.asarray(action)
        if jnp.issubdtype(x.dtype, jnp.integer):
            return jnp.clip(x, lo, hi).astype(x.dtype)
        return jnp.clip(jnp.where(jnp.isnan(x), lo, jnp.rint(x)), lo, hi).astype(space.dtype)
    if not boxes or not (isinstance(space, S.Box) and jnp.issubdtype(space.dtype, jnp.floating)):
        return action
    x = jnp.asarray(action)
    if x.size != np.prod(space.shape, dtype=int):
        return action                                                  # wrong shape: the environment says so
    lo, hi = (np.broadcast_to(np.asarray(b, space.dtype), space.shape).reshape(x.shape) for b in (space.low, space.high))
    return _opaque(jnp.where(x > hi, hi, jnp.where(x < lo, lo, x)))


class LimitedAction(Wrapper):
    """The environment with actions limited to its action space."""

    def __init__(self, env: Env, *, boxes=True):
        super().__init__(env)
        self._boxes = boxes
        self._space = None

    def _limit(self, action, params):
        if self._space is None:
            self._space = self.env.action_space(params)
        return limit(self._space, action, boxes=self._boxes)

    def step(self, state, action, key, params):
        return self.env.step(state, self._limit(action, params), key, params)

    def step_batch(self, states, actions, keys, params, batched_params=False):
        actions = jax.vmap(lambda a: self._limit(a, params))(actions)
        return batch_step(self.env, states, actions, keys, params, batched_params)


def _choices(space):
    if isinstance(space, S.Dict):
        return any(map(_choices, space.spaces.values()))
    if isinstance(space, S.Tuple):
        return any(map(_choices, space.spaces))
    return isinstance(space, (S.Discrete, S.MultiDiscrete))


def entry(env: Env) -> Env:
    """`env` as the public entry points step it. Classic tasks keep Gymnasium behaviour for Box actions."""
    where = type(env.unwrapped).__module__
    if isinstance(env, LimitedAction):
        return env
    if not where.startswith(__package__ + ".") or where.startswith(__package__ + ".classic"):
        if _choices(env.action_space(env.default_params())):
            return LimitedAction(env, boxes=False)
        return env
    check_precision(env.name)
    return LimitedAction(env)

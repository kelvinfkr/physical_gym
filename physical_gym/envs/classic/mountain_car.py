# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Under-powered car in a valley (same tasks as Gymnasium's MountainCar-v0 and MountainCarContinuous-v0).

Moore, "Efficient memory-based learning for robot control" (PhD thesis, Cambridge, 1990), in the form
used by Sutton and Barto: v <- v + push - 0.0025 cos(3 x), x <- x + v, both clipped, with an inelastic
wall at the left end. Units are those of the original problem (dimensionless, one step per time unit).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...core import spaces as S
from .common import ClassicEnv


class MountainCarParams(NamedTuple):
    """Constants of the valley, limits and goal."""
    push: jax.Array = 0.001       # acceleration at full throttle
    gravity: jax.Array = 0.0025
    x_min: jax.Array = -1.2
    x_max: jax.Array = 0.6
    max_speed: jax.Array = 0.07
    goal_position: jax.Array = 0.5
    goal_velocity: jax.Array = 0.0
    max_steps: jax.Array = 200


class MountainCarState(NamedTuple):
    """Position, speed and step count."""
    position: jax.Array
    velocity: jax.Array
    t: jax.Array  # steps since reset


class MountainCarEnv(ClassicEnv):
    """Discrete(3) action: push left, coast, push right. Reward -1 per step until the goal."""

    dt_s = 1.0
    _names = {"plant": "MountainCar-v0"}
    _params = {"plant": MountainCarParams()}

    def observation_space(self, params):
        p = params
        return S.Box(jnp.stack([p.x_min, -p.max_speed]), jnp.stack([p.x_max, p.max_speed]), (2,), self.dtype,
                     names=("position", "velocity"))

    def action_space(self, params):
        return S.Discrete(3, names=("push left", "coast", "push right"))

    def observe(self, state, params, key=None):
        return jnp.stack([state.position, state.velocity])

    def state_from_obs(self, obs, params, t=0):
        obs = jnp.asarray(obs, self.dtype)
        return MountainCarState(obs[0], obs[1], jnp.asarray(t, jnp.int32))

    def reset(self, key, params):
        x = jax.random.uniform(key, (), self.dtype, -0.6, -0.4)
        state = MountainCarState(x, jnp.zeros((), self.dtype), jnp.int32(0))
        return state, self.observe(state, params)

    def _move(self, state, throttle, p):
        v = state.velocity + throttle * p.push - p.gravity * jnp.cos(3 * state.position)
        v = jnp.clip(v, -p.max_speed, p.max_speed)
        x = jnp.clip(state.position + v, p.x_min, p.x_max)
        v = jnp.where((x <= p.x_min) & (v < 0), 0.0, v)  # the wall absorbs the impact
        return MountainCarState(x, v, state.t + 1), (x >= p.goal_position) & (v >= p.goal_velocity)

    def step(self, state, action, key, params):
        new, goal = self._move(state, jnp.asarray(action, self.dtype) - 1.0, params)
        return self._finish(new, -1.0, goal, params, {})


class MountainCarContinuousEnv(MountainCarEnv):
    """Box(-1, 1, (1,)) throttle. Reward +100 at the goal minus 0.1 action^2 per step; as in Gymnasium the
    cost uses the action as given, the dynamics the clipped one."""

    _names = {"plant": "MountainCarContinuous-v0"}
    _params = {"plant": MountainCarParams(push=0.0015, goal_position=0.45, max_steps=999)}

    def action_space(self, params):
        return S.Box(-1.0, 1.0, (1,), self.dtype, unit="1", names=("throttle",))

    def step(self, state, action, key, params):
        a = jnp.asarray(action, self.dtype).reshape(())
        new, goal = self._move(state, jnp.clip(a, -1.0, 1.0), params)
        costs = {"action": 0.1 * jnp.square(a)}
        return self._finish(new, jnp.where(goal, 100.0, 0.0) - costs["action"], goal, params, costs)

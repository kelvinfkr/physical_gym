# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Torque-limited pendulum swing-up (same task as Gymnasium's Pendulum-v1).

A uniform rod of mass m and length l about its end (inertia m l^2 / 3), angle measured from upright:

    dw/dt = 3 g sin(th) / (2 l) + 3 u / (m l^2)

Semi-implicit Euler with dt = 0.05 s; the speed is clipped to +-8 rad/s and the torque to +-2 N m.
The reward -(th^2 + 0.1 w^2 + 0.001 u^2) uses the state before the step, th wrapped to [-pi, pi).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...core import spaces as S
from .common import ClassicEnv


class PendulumParams(NamedTuple):
    """Physical constants and limits."""
    gravity: jax.Array = 10.0    # m/s2
    mass: jax.Array = 1.0        # kg
    length: jax.Array = 1.0      # m
    dt: jax.Array = 0.05         # s
    max_speed: jax.Array = 8.0   # rad/s
    max_torque: jax.Array = 2.0  # N m
    max_steps: jax.Array = 200


class PendulumState(NamedTuple):
    """Angle, angular speed and step count."""
    theta: jax.Array      # rad, 0 = upright, not wrapped
    theta_dot: jax.Array  # rad/s
    t: jax.Array          # steps since reset


def wrap_angle(x):
    """Wrap to [-pi, pi)."""
    return jnp.mod(x + math.pi, 2 * math.pi) - math.pi


class PendulumEnv(ClassicEnv):
    """Action: torque, Box(-2, 2, (1,)). Observation: cos(th), sin(th), angular speed. Never
    terminates; truncated after 200 steps."""

    dt_s = 0.05
    _names = {"plant": "Pendulum-v1", "twin": "Pendulum-twin-v1"}
    _params = {"plant": PendulumParams(), "twin": PendulumParams(mass=1.2, length=0.9)}
    MISMATCH = {
        "mass": {"plant": "1.0 kg", "twin": "1.2 kg", "kind": "parameter", "source": "synthetic"},
        "length": {"plant": "1.0 m", "twin": "0.9 m", "kind": "parameter", "source": "synthetic"},
    }

    def sample_params(self, key):
        if self.role == "plant":
            return self.default_params()
        return self._scaled(key, ("mass", "length"), 0.1)

    def observation_space(self, params):
        hi = jnp.stack([jnp.ones((), self.dtype), jnp.ones((), self.dtype), params.max_speed])
        return S.Box(-hi, hi, (3,), self.dtype, unit=("1", "1", "rad/s"),
                     names=("cos_theta", "sin_theta", "theta_dot"))

    def action_space(self, params):
        return S.Box(-params.max_torque, params.max_torque, (1,), self.dtype, unit="N m", names=("torque",))

    def observe(self, state, params, key=None):
        return jnp.stack([jnp.cos(state.theta), jnp.sin(state.theta), state.theta_dot])

    def state_from_obs(self, obs, params, t=0):
        obs = jnp.asarray(obs, self.dtype)
        return PendulumState(jnp.arctan2(obs[1], obs[0]), obs[2], jnp.asarray(t, jnp.int32))

    def reset(self, key, params):
        hi = jnp.asarray([math.pi, 1.0], self.dtype)
        x = jax.random.uniform(key, (2,), self.dtype, -1.0, 1.0) * hi
        state = PendulumState(x[0], x[1], jnp.int32(0))
        return state, self.observe(state, params)

    def step(self, state, action, key, params):
        p = params
        u = jnp.clip(jnp.asarray(action, self.dtype).reshape(()), -p.max_torque, p.max_torque)
        costs = {"angle": jnp.square(wrap_angle(state.theta)), "speed": 0.1 * jnp.square(state.theta_dot),
                 "torque": 0.001 * jnp.square(u)}
        acc = 3 * p.gravity / (2 * p.length) * jnp.sin(state.theta) + 3.0 / (p.mass * jnp.square(p.length)) * u
        w = jnp.clip(state.theta_dot + acc * p.dt, -p.max_speed, p.max_speed)
        new = PendulumState(state.theta + w * p.dt, w, state.t + 1)
        reward = -(costs["angle"] + costs["speed"] + costs["torque"])
        return self._finish(new, reward, jnp.bool_(False), p, costs)

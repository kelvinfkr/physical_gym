# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Cart-pole balancing (same task as Gymnasium's CartPole-v1).

Equations of motion of a pole hinged on a frictionless cart: Barto, Sutton and Anderson, "Neuronlike
adaptive elements that can solve difficult learning control problems", IEEE Trans. SMC 13 (1983),
with friction set to zero. With total mass M = m_c + m_p and half pole length l,

    f        = (F + m_p l w^2 sin(th)) / M
    dw/dt    = (g sin(th) - f cos(th)) / (l (4/3 - m_p cos(th)^2 / M))
    dv/dt    = f - m_p l (dw/dt) cos(th) / M

integrated with explicit Euler (dt = 0.02 s).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...core import spaces as S
from .common import ClassicEnv


class CartPoleParams(NamedTuple):
    """Physical constants and limits."""
    gravity: jax.Array = 9.8        # m/s2
    mass_cart: jax.Array = 1.0      # kg
    mass_pole: jax.Array = 0.1      # kg
    half_length: jax.Array = 0.5    # m, pivot to centre of mass
    force_mag: jax.Array = 10.0     # N
    dt: jax.Array = 0.02            # s
    x_limit: jax.Array = 2.4        # m
    theta_limit: jax.Array = 12 * 2 * math.pi / 360  # rad
    max_steps: jax.Array = 500


class CartPoleState(NamedTuple):
    """Position, speed, angle, angular speed and step count."""
    x: jax.Array          # m
    x_dot: jax.Array      # m/s
    theta: jax.Array      # rad, 0 = upright
    theta_dot: jax.Array  # rad/s
    t: jax.Array          # steps since reset


class CartPoleEnv(ClassicEnv):
    """Discrete(2) action: push left / right with `force_mag`. With `continuous=True` the action is
    Box(-1, 1, (1,)) and the force is action * force_mag, so -1 and +1 reproduce the two discrete
    actions and the step is differentiable in the action. Reward 1 per step taken."""

    dt_s = 0.02
    _names = {"plant": "CartPole-v1", "twin": "CartPole-twin-v1"}
    _params = {"plant": CartPoleParams(),
               "twin": CartPoleParams(mass_pole=0.15, half_length=0.6, force_mag=9.0)}
    MISMATCH = {
        "mass_pole": {"plant": "0.1 kg", "twin": "0.15 kg", "kind": "parameter", "source": "synthetic"},
        "half_length": {"plant": "0.5 m", "twin": "0.6 m", "kind": "parameter", "source": "synthetic"},
        "force_mag": {"plant": "10 N", "twin": "9 N", "kind": "parameter", "source": "synthetic"},
    }

    def __init__(self, role: str = "plant", dtype=jnp.float32, continuous: bool = False,
                 obs_level: str = "full"):
        super().__init__(role, dtype, obs_level)
        self.continuous = bool(continuous)

    def sample_params(self, key):
        if self.role == "plant":
            return self.default_params()
        return self._scaled(key, ("mass_pole", "half_length", "force_mag"), 0.1)

    def observation_space(self, params):
        hi = jnp.stack([2 * params.x_limit, jnp.asarray(jnp.inf, self.dtype),
                        2 * params.theta_limit, jnp.asarray(jnp.inf, self.dtype)])
        return S.Box(-hi, hi, (4,), self.dtype, unit=("m", "m/s", "rad", "rad/s"),
                     names=("x", "x_dot", "theta", "theta_dot"))

    def action_space(self, params):
        if self.continuous:
            return S.Box(-1.0, 1.0, (1,), self.dtype, unit="1", description="force / force_mag")
        return S.Discrete(2, names=("push left", "push right"))

    def observe(self, state, params, key=None):
        return jnp.stack([state.x, state.x_dot, state.theta, state.theta_dot])

    def state_from_obs(self, obs, params, t=0):
        obs = jnp.asarray(obs, self.dtype)
        return CartPoleState(obs[0], obs[1], obs[2], obs[3], jnp.asarray(t, jnp.int32))

    def reset(self, key, params):
        state = self.state_from_obs(jax.random.uniform(key, (4,), self.dtype, -0.05, 0.05), params)
        return state, self.observe(state, params)

    def step(self, state, action, key, params):
        p = params
        if self.continuous:
            u = jnp.clip(jnp.asarray(action, self.dtype).reshape(()), -1.0, 1.0)
        else:
            u = jnp.where(jnp.asarray(action) == 1, 1.0, -1.0).astype(self.dtype)
        force = u * p.force_mag
        s, c = jnp.sin(state.theta), jnp.cos(state.theta)
        total, ml = p.mass_cart + p.mass_pole, p.mass_pole * p.half_length
        f = (force + ml * jnp.square(state.theta_dot) * s) / total
        theta_acc = (p.gravity * s - c * f) / (p.half_length * (4.0 / 3.0 - p.mass_pole * jnp.square(c) / total))
        x_acc = f - ml * theta_acc * c / total
        new = CartPoleState(state.x + p.dt * state.x_dot, state.x_dot + p.dt * x_acc,
                            state.theta + p.dt * state.theta_dot, state.theta_dot + p.dt * theta_acc,
                            state.t + 1)
        out = jnp.abs(new.x) > p.x_limit
        fell = jnp.abs(new.theta) > p.theta_limit
        return self._finish(new, 1.0, out | fell, p, {}, {"cart_position": out, "pole_angle": fell})

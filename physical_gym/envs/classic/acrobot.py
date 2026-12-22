# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Acrobot swing-up (same task as Gymnasium's Acrobot-v1).

Two-link pendulum with a motor at the elbow only. Equations of motion as given in the acrobot example
of Sutton and Barto, "Reinforcement Learning: An Introduction" (the "book" variant), integrated with
one classical Runge-Kutta step of 0.2 s; angles are then wrapped and speeds clipped.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...core import spaces as S
from .common import ClassicEnv


class AcrobotParams(NamedTuple):
    """Physical constants and limits."""
    gravity: jax.Array = 9.8      # m/s2
    m1: jax.Array = 1.0           # kg
    m2: jax.Array = 1.0           # kg
    l1: jax.Array = 1.0           # m
    l2: jax.Array = 1.0           # m, only used for the height reached
    lc1: jax.Array = 0.5          # m, joint to centre of mass
    lc2: jax.Array = 0.5          # m
    inertia1: jax.Array = 1.0     # kg m2
    inertia2: jax.Array = 1.0     # kg m2
    torque: jax.Array = 1.0       # N m
    max_speed1: jax.Array = 4 * math.pi  # rad/s
    max_speed2: jax.Array = 9 * math.pi  # rad/s
    goal_height: jax.Array = 1.0  # m above the pivot
    dt: jax.Array = 0.2           # s
    max_steps: jax.Array = 500


class AcrobotState(NamedTuple):
    """Joint angles, speeds and step count."""
    theta1: jax.Array  # rad, 0 = hanging down
    theta2: jax.Array  # rad, relative to the first link
    omega1: jax.Array  # rad/s
    omega2: jax.Array  # rad/s
    t: jax.Array       # steps since reset


def derivative(q, tau, p: AcrobotParams):
    """Time derivative of q = (theta1, theta2, omega1, omega2) under elbow torque `tau`."""
    th1, th2, w1, w2 = q
    s2, c2 = jnp.sin(th2), jnp.cos(th2)
    h = p.m2 * p.l1 * p.lc2
    d1 = p.m1 * p.lc1 ** 2 + p.m2 * (p.l1 ** 2 + p.lc2 ** 2) + 2 * h * c2 + p.inertia1 + p.inertia2
    d2 = p.m2 * p.lc2 ** 2 + h * c2 + p.inertia2
    phi2 = p.m2 * p.lc2 * p.gravity * jnp.sin(th1 + th2)
    phi1 = -h * w2 * (w2 + 2 * w1) * s2 + (p.m1 * p.lc1 + p.m2 * p.l1) * p.gravity * jnp.sin(th1) + phi2
    a2 = (tau + d2 / d1 * phi1 - h * w1 ** 2 * s2 - phi2) / (p.m2 * p.lc2 ** 2 + p.inertia2 - d2 ** 2 / d1)
    a1 = -(d2 * a2 + phi1) / d1
    return jnp.stack([w1, w2, a1, a2])


def _wrap(x):
    """Into [-pi, pi], leaving values already inside untouched."""
    turns = jnp.where(x > math.pi, jnp.ceil((x - math.pi) / (2 * math.pi)),
                      jnp.where(x < -math.pi, -jnp.ceil((-math.pi - x) / (2 * math.pi)), 0.0))
    return x - turns * 2 * math.pi


class AcrobotEnv(ClassicEnv):
    """Discrete(3) action: elbow torque -1, 0, +1 N m. Reward -1 per step, 0 on the step that lifts
    the tip above `goal_height`, which ends the episode."""

    dt_s = 0.2
    _names = {"plant": "Acrobot-v1"}
    _params = {"plant": AcrobotParams()}

    def observation_space(self, params):
        one = jnp.ones((), self.dtype)
        hi = jnp.stack([one, one, one, one, params.max_speed1, params.max_speed2])
        return S.Box(-hi, hi, (6,), self.dtype, unit=("1", "1", "1", "1", "rad/s", "rad/s"),
                     names=("cos_theta1", "sin_theta1", "cos_theta2", "sin_theta2", "omega1", "omega2"))

    def action_space(self, params):
        return S.Discrete(3, names=("torque -1", "torque 0", "torque +1"))

    def observe(self, state, params, key=None):
        return jnp.stack([jnp.cos(state.theta1), jnp.sin(state.theta1), jnp.cos(state.theta2),
                          jnp.sin(state.theta2), state.omega1, state.omega2])

    def state_from_obs(self, obs, params, t=0):
        o = jnp.asarray(obs, self.dtype)
        return AcrobotState(jnp.arctan2(o[1], o[0]), jnp.arctan2(o[3], o[2]), o[4], o[5], jnp.asarray(t, jnp.int32))

    def reset(self, key, params):
        x = jax.random.uniform(key, (4,), self.dtype, -0.1, 0.1)
        state = AcrobotState(x[0], x[1], x[2], x[3], jnp.int32(0))
        return state, self.observe(state, params)

    def step(self, state, action, key, params):
        p = params
        tau = (jnp.asarray(action, self.dtype) - 1.0) * p.torque
        q = jnp.stack(state[:4])
        k1 = derivative(q, tau, p)
        k2 = derivative(q + 0.5 * p.dt * k1, tau, p)
        k3 = derivative(q + 0.5 * p.dt * k2, tau, p)
        k4 = derivative(q + p.dt * k3, tau, p)
        q = q + p.dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        new = AcrobotState(_wrap(q[0]), _wrap(q[1]), jnp.clip(q[2], -p.max_speed1, p.max_speed1),
                           jnp.clip(q[3], -p.max_speed2, p.max_speed2), state.t + 1)
        height = -p.l1 * jnp.cos(new.theta1) - p.l2 * jnp.cos(new.theta1 + new.theta2)
        goal = height > p.goal_height
        return self._finish(new, jnp.where(goal, 0.0, -1.0), goal, p, {})

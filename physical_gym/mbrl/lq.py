# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""A linear-quadratic test problem with a known answer.

    x' = A x + B (u_max * a) + sigma * w,   reward = -(x'Qx + u'Ru),   a in [-1, 1]^m

The optimal discounted infinite-horizon controller is u = -K x with K from the discrete
algebraic Riccati equation of (sqrt(gamma) A, sqrt(gamma) B) (Bertsekas, Dynamic Programming and
Optimal Control, vol. 1, 4th ed., section 3.1; the discounted problem reduces to the undiscounted one
by scaling A and B with sqrt(gamma)). ``riccati`` iterates the Riccati recursion to convergence
in float64 numpy. Algorithms are checked against it before they touch a scenario.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core import spaces as S
from ..core.env import Env


class LQParams(NamedTuple):
    """Matrices, noise and horizon of the linear-quadratic problem."""
    A: jax.Array
    B: jax.Array
    Q: jax.Array
    R: jax.Array
    sigma: jax.Array
    x0_std: jax.Array
    horizon: jax.Array


class LQState(NamedTuple):
    """Step count and state vector."""
    t: jax.Array
    x: jax.Array


class LQEnv(Env):
    """Mildly unstable 2-state, 1-input system (spectral radius of A is 1.05)."""

    name = "lq-v0"
    obs_levels = ("sensors",)
    obs_level = "sensors"
    dt_s = 1.0
    differentiable = True
    u_max = 20.0

    def default_params(self):
        f = lambda x: jnp.asarray(x, jnp.float32)
        return LQParams(A=f([[1.05, 0.10], [0.00, 1.02]]), B=f([[0.0], [0.1]]), Q=f(np.eye(2)),
                        R=f([[0.1]]), sigma=f(0.0), x0_std=f(0.5), horizon=jnp.int32(64))

    def observation_space(self, params):
        return S.Box(-jnp.inf, jnp.inf, (2,), unit="1", names=["x0", "x1"])

    def action_space(self, params):
        return S.Box(-1.0, 1.0, (1,), unit="1")

    def reset(self, key, params):
        x = params.x0_std * jax.random.normal(key, (2,))
        return LQState(jnp.int32(0), x), x

    def step(self, state, action, key, params):
        u = self.u_max * jnp.clip(jnp.asarray(action, jnp.float32), -1.0, 1.0)
        cost = state.x @ params.Q @ state.x + u @ params.R @ u
        x = params.A @ state.x + params.B @ u + params.sigma * jax.random.normal(key, (2,))
        t = state.t + 1
        truncated = t >= params.horizon
        info = {"costs": {"quadratic": cost}, "truncated": truncated, "converged": jnp.bool_(True),
                "violations": {"diverged": jnp.sum(x**2) > 1e4}}
        return LQState(t, x), x, -cost.astype(jnp.float32), truncated, info

    def observe(self, state, params, key):
        return state.x


def riccati(A, B, Q, R, gamma: float = 1.0, iters: int = 20000, tol: float = 1e-13):
    """Return (P, K): cost-to-go matrix x'Px and gain u = -Kx of the discounted LQR."""
    A, B, Q, R = (np.asarray(m, np.float64) for m in (A, B, Q, R))
    Ag, Bg = np.sqrt(gamma) * A, np.sqrt(gamma) * B
    P = Q.copy()
    for _ in range(iters):
        K = np.linalg.solve(R + Bg.T @ P @ Bg, Bg.T @ P @ Ag)
        Pn = Q + Ag.T @ P @ (Ag - Bg @ K)
        if np.max(np.abs(Pn - P)) < tol * max(1.0, np.max(np.abs(P))):
            P = Pn
            break
        P = Pn
    K = np.linalg.solve(R + Bg.T @ P @ Bg, Bg.T @ P @ Ag)
    return P, K

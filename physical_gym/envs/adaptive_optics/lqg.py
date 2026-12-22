# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Linear-quadratic-Gaussian control with the average atmosphere of the twin: a steady-state Kalman filter of a second-order vector autoregression
of the open-loop slopes, a prediction of one step, and the mirror fit of the scene inside the stroke. Plain JAX, differentiable in the observation and the memory.

36 settings were tried on 128 episodes of the twin, no plant step: data/lqg_tuning_*.json has every one of them.
"""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ...core.rollout import Policy
from . import control as C, policies as P, turb as T
from .env import FS, NOMINAL, _mm
from .estimator import SLOW_SD, Model


def _linear(env, law, carry=lambda n: ()):
    """law(g, memory, residual, last command, command before) -> (wanted command, memory); g = settings (a pytree)."""
    sc = jnp.asarray(env.act_scale, jnp.float32)

    def apply(g, m, obs, first, key):
        y, c, c1 = env.split_obs(obs)
        u, m = law(g, m, y, c, c1, first)
        return jnp.clip((u - 0.99 * c) / sc, -1.0, 1.0), m
    return Policy(apply, carry)


class _VAR:
    """Statistics of the open-loop slopes and the mirror modes under the twin's nominal atmosphere, and the gains built on them."""

    def __init__(self, env):
        mod = Model(env)
        m = env.modes
        self.env, self.k = env, mod.k
        var = np.asarray(T.var_modes(m, NOMINAL["r0"], NOMINAL["L0"]), float) * 1e12
        f = lambda a: np.asarray(a, float)      # noqa: E731
        self.S, self.Q = f(mod.Sr) + 1j * f(mod.Si), f(mod.Qr) + 1j * f(mod.Qi)
        self.var, self.w, self.winds, self.MM = var, f(mod.w0)[:mod.nv], f(mod.winds), env.slope_map @ C.MT @ C.MT.T @ env.slope_map.T
        self.k_, self.kxy = m.k, np.stack([m.kx, m.ky])
        self.D = f(mod.D)

    def spec(self, tau, wind, boil):
        th = 2 * np.pi * wind * self.winds @ self.kxy / FS
        x = boil * self.k_ ** (2 / 3) * abs(tau) / FS
        return self.var * (1 + x) * np.exp(-x) * (self.w @ np.exp(-1j * th * tau))

    def lqg(self, x):
        """Steady-state Kalman filter (scipy's Riccati solver). The state is the noise-free observation of the turbulence at two frames, so that
        aliasing, which lasts for tens of frames, is part of the state and not taken for white noise; the mirror modes are regressed on it."""
        from scipy.linalg import solve_discrete_are
        p, spec = self.S.shape[0], lambda t: x["strength"] * self.spec(t, x["wind"], x["boil"])
        slow = lambda t: SLOW_SD ** 2 * np.exp(-17.0 * t / FS) * self.MM      # noqa: E731  the twin's slow sensor error
        Rm = [np.real((self.S * spec(t)) @ self.S.conj().T) + slow(t) for t in (0, 1, 2)]                       # isotropic winds: symmetric
        Rm = [0.5 * (r + r.T) for r in Rm]
        eps = 1e-6 * np.trace(Rm[0]) / p * np.eye(p)
        C0 = np.block([[Rm[0] + eps, Rm[1]], [Rm[1], Rm[0] + eps]])
        A12 = np.linalg.solve(C0, np.concatenate([Rm[1], Rm[2]], 1).T).T
        W1 = Rm[0] + eps - A12 @ np.concatenate([Rm[1], Rm[2]], 1).T
        A = np.block([[A12[:, :p], A12[:, p:]], [np.eye(p), np.zeros((p, p))]])
        W = 1e-10 * np.eye(2 * p)
        W[:p, :p] += 0.5 * (W1 + W1.T)
        R = (x["noise"] * NOMINAL["noise"]) ** 2 * self.MM
        R = R + 1e-3 * np.trace(R) / p * np.eye(p)
        H = np.concatenate([np.eye(p), np.zeros((p, p))], 1)
        X = solve_discrete_are(A.T, H.T, W, R)
        L = X @ H.T @ np.linalg.inv(H @ X @ H.T + R)
        Cq = np.concatenate([np.real((self.Q * spec(t)) @ self.S.conj().T) for t in (0, 1)], 1)                  # modes now against (now, one frame before)
        return dict(A=A.T, L=L.T, T=np.linalg.solve(C0, Cq.T), **self.fit(x))

    def fit(self, x):
        """Weights of the scene's stage cost (policies.py), solved inside the stroke and the increment limit."""
        return dict(fit=P.law_arrays(self.env, x["mu"], x["rho"]))

    def command(self, g, ahead, c):
        return P.solve_law(self.env, g["fit"], ahead, c)


def lqg(env):
    """The control law as a function of its settings, its memory and the readings of the frame."""
    v = _VAR(env)
    D, p = jnp.asarray(v.D, jnp.float32), v.S.shape[0]

    def law(g, x, y, c, c1, first):                                                       # x: predicted state for this frame
        x = jnp.where(first[:, None], 0.0, x)
        x = x + _mm(y - _mm(c, D) - x[:, :p], g["L"])
        x = _mm(x, g["A"])
        return v.command(g, _mm(x, g["T"]), c), x
    space = dict(strength=("log", 0.2, 5.0), wind=("log", 0.2, 3.0), boil=("log", 0.3, 100.0), noise=("log", 0.1, 10.0), mu=("log", 1e-6, 1e-2), rho=("log", 1e-6, 1.0))
    return _linear(env, law, lambda n: jnp.zeros((n, 2 * p))), v.lqg, space


def tuned(env) -> Policy:
    """The controller with the best setting of its search in the twin, as a policy without parameters: a baseline, or a base for learning."""
    f = Path(__file__).parent / "data" / f"lqg_tuning_{'full' if env.n_modes is None else 'modal14'}.json"
    policy, build, _ = lqg(env)
    g = jax.tree.map(lambda v: jnp.asarray(v, None if np.issubdtype(np.asarray(v).dtype, np.integer) else jnp.float32), build(json.loads(f.read_text())["best"]["setting"]))
    return Policy(lambda pp, m, obs, first, key: policy.apply(g, m, obs, first, key), policy.init_carry)

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Two linear predictors with the average atmosphere of the twin, neither of which identifies the atmosphere of the episode. Plain JAX, differentiable in the observation and the memory.

lqg      linear-quadratic-Gaussian control: a steady-state Kalman filter of a second-order vector autoregression of the open-loop slopes, a prediction of one
         step, and the mirror fit of the scene inside the stroke
wiener   the same optimum from the readings of six frames, the present one and five before it: a fixed Wiener filter

Each had 36 settings on 128 episodes: `lqg` on the twin, without a step of the plant, `wiener` on 4,608,000 steps of the plant.
data/lqg_tuning_*.json and data/wiener_tuning_*.json have every setting.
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

    def wiener(self, x, mem):
        """Finite-memory optimum with the same nominal statistics; frames 0..mem-1."""
        p, ts = self.S.shape[0], np.unique(np.round(np.geomspace(1, x["memory"] + 1, mem)).astype(int) - 1)
        ts = np.concatenate([ts, ts[-1] + 1 + np.arange(mem - len(ts))])
        cov = lambda t: x["strength"] * np.real((self.S * self.spec(t, x["wind"], x["boil"])) @ self.S.conj().T) + x["slow"] ** 2 * SLOW_SD ** 2 * np.exp(-17.0 * abs(t) / FS) * self.MM      # noqa: E731
        c = {t: cov(t) for t in {int(abs(a - b)) for a in ts for b in ts}}
        N = (x["noise"] * NOMINAL["noise"]) ** 2 * self.MM
        Cyy = np.block([[c[int(abs(a - b))] + (N if a == b else 0) for b in ts] for a in ts])
        Cyy += 1e-6 * np.trace(Cyy) / len(Cyy) * np.eye(len(Cyy))
        X = np.concatenate([x["strength"] * np.real((self.Q * self.spec(1 + x["lead"] + t, x["wind"], x["boil"])) @ self.S.conj().T) for t in ts], 1)
        return dict(K=np.linalg.solve(Cyy, X.T), ts=ts.astype(np.int32), lead=x["lead"], **self.fit(x))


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


def wiener(env, mem=6):
    v = _VAR(env)
    D, p, h = jnp.asarray(v.D, jnp.float32), v.S.shape[0], 40

    def law(g, m, y, c, c1, first):
        H, t = m
        t = jnp.where(first, 0, t)
        y0 = y - _mm((1 - g["lead"]) * c + g["lead"] * c1, D)
        H = jnp.concatenate([y0[:, None], H[:, :-1]], 1)
        i = jnp.minimum(g["ts"][None], t[:, None])
        z = jnp.take_along_axis(H, i[:, :, None], 1).reshape(len(y), -1)
        return v.command(g, _mm(z, g["K"]), c), (H, t + 1)
    space = dict(strength=("log", 0.2, 5.0), wind=("log", 0.2, 3.0), boil=("log", 0.3, 100.0), noise=("log", 0.1, 10.0), slow=("u", 0.0, 2.0), lead=("u", 0.0, 0.9),
                 memory=("log", 6, 38), mu=("log", 1e-6, 1e-2), rho=("log", 1e-6, 1.0))
    return _linear(env, law, lambda n: (jnp.zeros((n, h, p)), jnp.zeros(n, jnp.int32))), lambda x: v.wiener(x, mem), space


def tuned(env, law="lqg") -> Policy:
    """`lqg` or `wiener` with the best setting of its search, as a policy without parameters: a baseline, or a base for learning."""
    f = Path(__file__).parent / "data" / f"{law}_tuning_{'full' if env.n_modes is None else 'modal14'}.json"
    policy, build, _ = {"lqg": lqg, "wiener": wiener}[law](env)
    g = jax.tree.map(lambda v: jnp.asarray(v, None if np.issubdtype(np.asarray(v).dtype, np.integer) else jnp.float32), build(json.loads(f.read_text())["best"]["setting"]))
    return Policy(lambda pp, m, obs, first, key: policy.apply(g, m, obs, first, key), policy.init_carry)

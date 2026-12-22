# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""A linear-Gaussian test problem with an exact answer, for checking estimators.

    x_{k+1} = F x_k + B a_k + G w_k,    y = C x + v,   w, v standard normal scaled by G and sd

Records arrive late, out of order and with gaps. The reference posterior p(x_k | records that have
arrived by k) is computed by conditioning the joint Gaussian of the whole trajectory at once; it shares
no code with the recursive filters it is used to check.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.twin import ObsBatch
from .protocol import Field, TwinModel


class LGProblem(NamedTuple):
    """Matrices of a linear-Gaussian system."""
    F: np.ndarray
    B: np.ndarray
    G: np.ndarray
    C: np.ndarray
    sd: np.ndarray
    m0: np.ndarray
    P0: np.ndarray


def default_problem(process_noise: float = 1.0) -> LGProblem:
    """Damped oscillator driven by an action, plus a constant unknown bias on the second sensor (a slowly
    varying parameter in miniature)."""
    F = np.array([[0.98, 0.20, 0.0], [-0.20, 0.95, 0.0], [0.0, 0.0, 1.0]])
    B = np.array([[0.0], [0.3], [0.0]])
    G = process_noise * np.array([[0.05, 0.0], [0.02, 0.15], [0.0, 0.0]])
    C = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    return LGProblem(F, B, G, C, np.array([0.3, 0.2]), np.array([0.5, 0.0, 0.0]), np.diag([1.0, 1.0, 0.5]) ** 2)


def twin_model(p: LGProblem, dtype=jnp.float64, m0=None, P0=None) -> TwinModel:
    """The same system as a `TwinModel`; `m0` and `P0` replace the prior mean and covariance."""
    c = lambda a: jnp.asarray(np.asarray(a), dtype)
    F, B, G, C = c(p.F), c(p.B), c(p.G), c(p.C)
    m0, P0 = c(p.m0 if m0 is None else m0), c(p.P0 if P0 is None else P0)
    L0 = jnp.linalg.cholesky(P0)
    n = F.shape[0]
    return TwinModel(
        init=lambda key, params, ctx: m0 + L0 @ jax.random.normal(key, (n,), dtype),
        step=lambda x, a, w, params: F @ x + B @ jnp.atleast_1d(a).astype(dtype) + G @ w,
        vec=lambda x: x, set=lambda x, v: v, sensors=lambda x, params: C @ x,
        n_w=G.shape[1], n_sensors=C.shape[0], fields=(Field("x0"), Field("x1"), Field("bias", kind="param")),
        mean_prior=lambda params, ctx: (m0, P0))


class LGData(NamedTuple):
    """One simulated record of the system: hidden states, actions and readings."""
    x: np.ndarray            # [T+1, n]
    actions: np.ndarray      # [T, 1]
    batches: ObsBatch        # leaves [T+1, M]: what arrives at decision k


def simulate(p: LGProblem, T: int, seed: int = 0, delays=(0, 2), p_missing: float = 0.3, jitter: int = 0) -> LGData:
    """Sensor i is measured every step and arrives ``delays[i]`` (plus 0..jitter, random) steps later, or
    never with probability ``p_missing``. With jitter the records of a sensor overtake each other."""
    rng = np.random.default_rng(seed)
    S, n = p.C.shape[0], p.F.shape[0]
    x = np.zeros((T + 1, n))
    x[0] = rng.multivariate_normal(p.m0, p.P0)
    a = np.sin(0.3 * np.arange(T))[:, None] + 0.3 * rng.standard_normal((T, 1))
    for k in range(T):
        x[k + 1] = p.F @ x[k] + p.B @ a[k] + p.G @ rng.standard_normal(p.G.shape[1])
    M = S * (1 + jitter) + S * max(delays)
    sid, val, obs_at, ok = (np.zeros((T + 1, M), d) for d in (np.int32, np.float32, np.float32, bool))
    fill = np.zeros(T + 1, int)
    for k in range(T + 1):
        for s in range(S):
            arr = k + delays[s] + (rng.integers(0, jitter + 1) if jitter else 0)
            y = p.C[s] @ x[k] + p.sd[s] * rng.standard_normal()
            if rng.random() < p_missing or arr > T:
                continue
            j = fill[arr]
            sid[arr, j], val[arr, j], obs_at[arr, j], ok[arr, j] = s, y, k, True
            fill[arr] += 1
    arr_at = np.repeat(np.arange(T + 1, dtype=np.float32)[:, None], M, 1)
    one, z = np.ones((T + 1, M), np.float32), np.zeros((T + 1, M), np.float32)
    b = ObsBatch(sid, sid, val, obs_at, arr_at, one, p.sd.astype(np.float32)[sid], ok, z, z)
    return LGData(x, a, jax.tree.map(jnp.asarray, b))


def exact_posterior(p: LGProblem, data: LGData, m0=None, P0=None):
    """(means [T+1, n], covariances [T+1, n, n]) of x_k given every record that has arrived by step k."""
    T, n = data.actions.shape[0], p.F.shape[0]
    m0, P0 = p.m0 if m0 is None else np.asarray(m0), p.P0 if P0 is None else np.asarray(P0)
    mean = np.zeros((T + 1, n))
    mean[0] = m0
    cov = np.zeros((T + 1, n, T + 1, n))
    cov[0, :, 0] = P0
    for k in range(T):
        mean[k + 1] = p.F @ mean[k] + p.B @ np.asarray(data.actions[k])
        for j in range(k + 1):
            cov[k + 1, :, j] = p.F @ cov[k, :, j]
            cov[j, :, k + 1] = cov[k + 1, :, j].T
        cov[k + 1, :, k + 1] = p.F @ cov[k, :, k] @ p.F.T + p.G @ p.G.T
    b = jax.tree.map(np.asarray, data.batches)
    rows, ys, rs, at = [], [], [], []
    for k in range(T + 1):
        for j in np.flatnonzero(b.valid[k]):
            h = np.zeros((T + 1, n))
            h[int(b.observed_at[k, j])] = p.C[b.sensor_id[k, j]]
            rows.append(h.ravel())
            ys.append(float(b.value[k, j]))
            at.append(k)
            rs.append(float(b.observation_error[k, j]) ** 2)
    H, ys, rs, at = np.array(rows), np.array(ys), np.array(rs), np.array(at)
    big, mu = cov.reshape((T + 1) * n, -1), mean.ravel()
    ms, Ps = np.zeros((T + 1, n)), np.zeros((T + 1, n, n))
    for k in range(T + 1):
        sel, sl = at <= k, slice(k * n, (k + 1) * n)
        h = H[sel]
        cxy = big[sl] @ h.T
        syy = h @ big @ h.T + np.diag(rs[sel])
        g = np.linalg.solve(syy, cxy.T).T
        ms[k] = mu[sl] + g @ (ys[sel] - h @ mu)
        Ps[k] = big[sl, sl] - g @ cxy.T
    return ms, Ps


def run_filter(est, data: LGData, key, belief0=None):
    """Run any estimator over the problem: (means [T+1, n], stds [T+1, n])."""
    first = jax.tree.map(lambda v: v[0], data.batches)
    rest = jax.tree.map(lambda v: v[1:], data.batches)
    k0, k1, k2 = jax.random.split(key, 3)
    b = est.init(k0, est.params) if belief0 is None else belief0
    b, _ = est.update(b, first, k1, est.params)
    s0 = est.summary(b)

    def body(b, inp):
        a, rec, k, kk = inp
        ka, kb = jax.random.split(kk)
        b = est.predict(b, a, k.astype(jnp.float32) * est.dt_s, ka, est.params)
        b, _ = est.update(b, rec, kb, est.params)
        s = est.summary(b)
        return b, (s["mean"], s["std"])

    T = data.actions.shape[0]
    _, (m, s) = jax.lax.scan(body, b, (jnp.asarray(data.actions), rest, jnp.arange(1, T + 1), jax.random.split(k2, T)))
    return jnp.concatenate([s0["mean"][None], m]), jnp.concatenate([s0["std"][None], s])

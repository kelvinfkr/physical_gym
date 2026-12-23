# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Error-state extended Kalman filter with Jacobians by automatic differentiation of the twin.

The error state d lives in a flat space: ``model.move(x, d)`` applies it to a twin state and
``model.diff(x, ref)`` recovers it (plain addition by default; a rotation can supply its own pair). The
belief keeps the last ``max_lag`` states and the joint covariance of present and past errors, so a record
measured l steps ago corrects the state of that time and, through the cross-covariance, the present one.
On a linear-Gaussian problem this is exactly the Kalman filter with delayed measurements.

Cost: one forward-mode Jacobian of the step per control interval, i.e. about n + n_w extra steps. The
twin has to be differentiable; the uncertainty is the linearised one.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ..core.twin import _split_time_f32
from .protocol import BeliefEstimator, TwinModel, usable


def psd_factor(P):
    """L with L L^T = P for a covariance whose variables may have very different units (Cholesky of the
    correlation matrix with a rounding-level ridge). A variable of zero variance gets a zero row."""
    n = P.shape[-1]
    s = jnp.sqrt(jnp.maximum(jnp.diagonal(P), 0.0))
    d = jnp.where(s > 0, s, 1.0)
    C = P / d[:, None] / d[None, :]
    eps = 20 * n * jnp.finfo(P.dtype).eps
    return s[:, None] * jnp.linalg.cholesky(0.5 * (C + C.T) + eps * jnp.eye(n, dtype=P.dtype))


def linear_step(model: TwinModel, x, action, params):
    """(x1, F, G): noise-free forecast and its Jacobians in the error state and in the noise."""
    n, nw = model.diff(x, x).shape[0], model.n_w
    dt = model.diff(x, x).dtype
    x1 = model.step(x, action, jnp.zeros(nw, dt), params)

    def f(q):
        return model.diff(model.step(model.move(x, q[:n]), action, q[n:], params), x1)
    J = jax.jacfwd(f)(jnp.zeros(n + nw, dt))
    return x1, J[:, :n], J[:, n:]


def kalman_update(P, H, innov, r, ok):
    """Gain step on whitened records; masked rows have no effect. Returns (d, P_post) (Joseph form)."""
    w = jnp.where(ok, 1.0 / jnp.sqrt(r), 0.0)
    Hw = H * w[:, None]
    PHt = P @ Hw.T
    c = jnp.linalg.cholesky(jnp.eye(H.shape[0], dtype=P.dtype) + Hw @ PHt)
    K = jax.scipy.linalg.cho_solve((c, True), PHt.T).T
    A = jnp.eye(P.shape[0], dtype=P.dtype) - K @ Hw
    P1 = A @ P @ A.T + (K * ok) @ (K * ok).T
    return K @ (innov * w), 0.5 * (P1 + P1.T)


class GaussianBelief(NamedTuple):
    """Belief of the extended Kalman filter: an estimate, its covariance and the recent estimates."""
    x: Any                   # twin state (estimate)
    past: Any                # the last max_lag estimates, newest first (leading axis max_lag)
    P: jax.Array             # [(L+1) n, (L+1) n] joint covariance of present and past errors
    t: jax.Array             # s, high part
    t_lo: jax.Array          # s, low part


class EKF(BeliefEstimator):
    """model needs ``mean_prior(params, context) -> (x, P)``; records_fn(obs, t, params) -> ObsBatch."""

    def __init__(self, model: TwinModel, params, records_fn, dt_s: float, max_lag: int = 0):
        if model.mean_prior is None:
            raise ValueError("the extended filter needs TwinModel.mean_prior")
        self.model, self.params, self.records_fn = model, params, records_fn
        self.dt_s, self.max_lag, self.fields = float(dt_s), int(max_lag), tuple(model.fields)

    def records(self, obs, t, params):
        return self.records_fn(obs, t, params)

    def init(self, key, params, context=None):
        x, P = self.model.mean_prior(params, context)
        L = self.max_lag
        past = jax.tree.map(lambda v: jnp.broadcast_to(v, (L,) + jnp.shape(v)), x)
        return GaussianBelief(x, past, jnp.tile(P, (L + 1, L + 1)), jnp.float32(0.0), jnp.float32(0.0))

    def project(self, state, params):
        return self.model.sensors(state, params)

    def predict(self, belief, applied_actions, t_next, key, params):
        x1, F, G = linear_step(self.model, belief.x, applied_actions, params)
        n, L = F.shape[0], self.max_lag
        P = belief.P
        FP = F @ P[:n]                                                       # [n, (L+1) n]
        P00 = FP[:, :n] @ F.T + G @ G.T
        past = belief.past
        if L:
            P = jnp.block([[P00, FP[:, :L * n]], [FP[:, :L * n].T, P[:L * n, :L * n]]])
            past = jax.tree.map(lambda v, p: jnp.concatenate([v[None], p[:-1]]), belief.x, past)
        else:
            P = P00
        return GaussianBelief(x1, past, P, *_split_time_f32(t_next))

    def update(self, prior, observed, key, params):
        m, L = self.model, self.max_lag
        ok, lag, sid, y, r = usable(observed, (prior.t, prior.t_lo), self.dt_s, L, m.n_sensors)
        xs = jax.tree.map(lambda v, p: jnp.concatenate([v[None], p]), prior.x, prior.past)
        n, dt = prior.P.shape[0] // (L + 1), prior.P.dtype
        h = lambda x, d: m.sensors(m.move(x, d), params)
        z = jnp.zeros(n, dt)
        Y = jax.vmap(lambda x: m.sensors(x, params))(xs)                     # [L+1, S]
        Hl = jax.vmap(lambda x: jax.jacfwd(lambda d: h(x, d))(z))(xs)        # [L+1, S, n]
        H = (jax.nn.one_hot(lag, L + 1, dtype=dt)[:, :, None] * Hl[lag, sid][:, None, :]).reshape(lag.shape[0], -1)
        ok = ok & jnp.isfinite(Y[lag, sid])
        innov = jnp.where(ok, y.astype(dt) - jnp.where(ok, Y[lag, sid], 0.0), 0.0)
        r = r.astype(dt)
        d, P = kalman_update(prior.P, jnp.where(ok[:, None], H, 0.0), innov, r, ok)
        moved = jax.vmap(m.move)(xs, d.reshape(L + 1, n))
        any_ok = jnp.any(ok)
        xs = jax.tree.map(lambda a, b: jnp.where(any_ok, a, b), moved, xs)
        s = jnp.einsum("mi,ij,mj->m", H, prior.P, H) + r
        used = ok.sum()
        stats = {"n_used": used, "n_dropped": observed.valid.sum() - used,
                 "nis": jnp.where(ok, innov**2 / s, 0.0).sum() / jnp.maximum(used, 1)}
        return GaussianBelief(jax.tree.map(lambda v: v[0], xs), jax.tree.map(lambda v: v[1:], xs),
                              jnp.where(any_ok, P, prior.P), prior.t, prior.t_lo), stats

    def summary(self, belief):
        n = belief.P.shape[0] // (self.max_lag + 1)
        return gaussian_summary(self.model, belief.x, belief.P[:n, :n], self.params)

    def ensemble(self, belief, key, n):
        k = belief.P.shape[0] // (self.max_lag + 1)
        return gaussian_sample(self.model, belief.x, belief.P[:k, :k], key, n)


def gaussian_summary(model, x, P, params):
    """Mean and standard deviation of the reported fields under a Gaussian error `P` of the twin state `x`."""
    z = jnp.zeros(P.shape[0], P.dtype)
    R = jax.jacfwd(lambda d: model.report_of(model.move(x, d), params))(z)
    var = jnp.einsum("ij,jk,ik->i", R, P, R)
    return {"mean": model.report_of(x, params), "std": jnp.sqrt(jnp.maximum(var, 0.0))}


def gaussian_sample(model, x, P, key, n):
    """`n` twin states drawn from the Gaussian belief `(x, P)`."""
    e = jax.random.normal(key, (n, P.shape[0]), P.dtype) @ psd_factor(P).T
    return jax.vmap(lambda d: model.move(x, d))(e)

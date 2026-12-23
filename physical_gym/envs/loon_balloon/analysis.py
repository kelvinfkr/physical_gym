# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Covariance of the forecast error and the wind analysis of the flight computer: published forecast + own GPS winds.

The analysis is a 4D-Var in observation space: B H' (H B H' + R)^-1 d.  B is its static part, fitted
on real balloon winds minus GEFS, plus the localised ensemble term with the MEAN spread of the ensemble instead of the spread of the day."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...core import fast

from . import windgen as G
from .grid import GZ

LEADS = jnp.array([0.0, 3.0, 6.0, 12.0, 24.0])  # h
NOBS = 48  # half-hourly winds kept (24 h)
R_SD = jnp.exp(jnp.asarray(G.THETA["noise"]))  # observation error [m/s], fitted
SPREAD = jnp.exp(G.THETA["beta"]) * G.SPREAD


class Obs(NamedTuple):
    """Log of the balloon's own winds."""

    x: jnp.ndarray  # [NOBS, 4]  km, km, ln p, h
    ub: jnp.ndarray  # [NOBS, 2]  forecast wind there
    d: jnp.ndarray  # [NOBS, 2]  measured minus forecast
    ok: jnp.ndarray  # [NOBS]


def empty():
    """A log without readings."""
    return Obs(jnp.zeros((NOBS, 4)), jnp.zeros((NOBS, 2)), jnp.zeros((NOBS, 2)), jnp.zeros(NOBS, bool))


def add(o, i, x, ub, wind):
    """The log with reading number `i`; the oldest is overwritten."""
    i = i % NOBS
    return Obs(o.x.at[i].set(x), o.ub.at[i].set(ub), o.d.at[i].set(wind - ub), o.ok.at[i].set(True))


def _sd_ens(z):
    return jax.vmap(lambda f: fast.interp(z, G.LNP4, f))(SPREAD)  # [2, n]


def cov(xa, ua, xb, ub):
    """Covariance of the forecast error between two point sets: [2, na, nb]; x [n, 4], u [n, 2] forecast wind."""
    t = G.THETA

    def d2(a, b, L):
        q, r = a / L, b / L
        return sum((q[:, None, c] - r[None, :, c]) ** 2 for c in range(4))  # written out: one kernel with what follows

    k = (
        _sd_ens(xa[:, 2])[:, :, None]
        * _sd_ens(xb[:, 2])[:, None]
        * jnp.exp(-0.5 * d2(xa, xb, jnp.exp(jnp.array([t["loc_h"], t["loc_h"], t["loc_z"], t["loc_t"]]))))
    )
    for j in range(3):
        sh = lambda x, u: x.at[:, :2].add(-3.6 * t["adv"][j] * u * x[:, 3:])
        r = jnp.sqrt(d2(sh(xa, ua), sh(xb, ub), jnp.exp(jnp.array([t["lx"][j], t["ly"][j], t["lz"][j], t["lt"][j]]))) + 1e-10)
        k = k + jnp.exp(2 * t["sig"][j])[:, None, None] * ((1 + jnp.sqrt(3.0) * r) * jnp.exp(-jnp.sqrt(3.0) * r) if j == 0 else jnp.exp(-r))
    ph = lambda x: x / jnp.array([1000.0, 1000.0, 1.0, 24.0]) @ t["wk"].T
    pa, pb = ph(xa), ph(xb)
    for j in range(4):
        k = k + jnp.exp(2 * t["wsig"][j])[:, None, None] * jnp.exp(-0.5 * d2(xa, xb, jnp.exp(t["wl"][j]))) * jnp.cos(
            pa[:, None, j] - pb[None, :, j]
        )
    return k


def prior_var(z):
    """[2, n] variance of the forecast error at ln p = z."""
    t = G.THETA
    return _sd_ens(z) ** 2 + (jnp.exp(2 * t["sig"]).sum(0) + jnp.exp(2 * t["wsig"]).sum(0))[:, None]


def increment(o, now, fc, fg, x, y):
    """Posterior wind above and below (x, y) for all leads and levels.

    fc [lead, level, 2], fg [lead, level, 2, 2 (east, north)] per 100 km: published forecast around (x, y).  Returns the corrected wind, its
    gradient and the posterior / prior variance ratio [lead, level]."""
    rel = o.x.at[:, 3].add(-now)
    C = cov(rel, o.ub, rel, o.ub) + jax.vmap(jnp.diag)(R_SD[:, None] ** 2 + jnp.where(o.ok, 0.0, 1e6) + 1e-3)
    L = jnp.linalg.cholesky(C)
    al = jax.vmap(lambda l, d: jax.scipy.linalg.cho_solve((l, True), d))(L, jnp.where(o.ok[:, None], o.d, 0.0).T)
    lead, z = (v.reshape(-1) for v in jnp.meshgrid(LEADS, GZ, indexing="ij"))
    n = len(lead)
    F, dF = fc.reshape(n, 2), fg.reshape(n, 2, 2)
    r0 = jnp.stack([x, y])

    def mean(r):
        """r: horizontal offset in units of 100 km."""
        q = jnp.concatenate([jnp.broadcast_to(r0 + 100.0 * r, (n, 2)), z[:, None], lead[:, None]], -1)
        u = F + dF @ r
        k = cov(rel, o.ub, q, u)
        return u.T + jnp.einsum("cn,cnq->cq", al, k), k

    o0 = jnp.zeros(2)
    (m, k), (gx, _) = jax.jvp(mean, (o0,), (jnp.array([1.0, 0.0]),))
    _, (gy, _) = jax.jvp(mean, (o0,), (jnp.array([0.0, 1.0]),))
    W = jax.scipy.linalg.solve_triangular(L, k, lower=True)
    unc = jnp.clip(1 - (W**2).sum(1) / prior_var(z), 0.0, 1.0).mean(0)
    sh = (len(LEADS), len(GZ))
    return m.T.reshape(sh + (2,)), jnp.stack([gx.T, gy.T], -1).reshape(sh + (2, 2)), unc.reshape(sh)

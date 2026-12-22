# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Frozen-flow von Karman turbulence on a periodic box of plane waves, and its Shack-Hartmann slopes (JAX).

W(r, t) = sum_l sum_k a_lk cos(k r) + b_lk sin(k r)      [optical path difference, m]
Each layer drifts with its wind (a rotation of every (a, b) pair) and decorrelates ("boils") at a rate that grows as
kappa^(2/3) (eddy turnover in the inertial range).  Units: m, s; slopes in detector pixels.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .layout import RC

D_SUB = 0.9                           # [m] subaperture on the primary (GRAVITY Collaboration 2017, sect. on CIAO)
D_PUPIL = 8.0                         # [m] VLT unit telescope entrance pupil (docs/envs/adaptive_optics.md)
OBSC = 1.12 / 8.0                     # central obscuration (M2)
PX = 0.5 / 206264.806                 # [rad] detector pixel on the sky, 0.5 arcsec (GRAVITY Collaboration 2017)
LAM = 500e-9                          # [m] reference wavelength of r0


class Modes:
    """Half-plane of plane waves [cycles/m]: lattice of spacing 1/B up to k1, coarser lattice of spacing 1/B2 up to kmax.

    `area` is the spectral area each wave stands for.  B2 only has to exceed the pupil, B also limits how long a
    drifting pattern can be remembered before it re-enters the periodic box.
    """

    def __init__(self, B=20.0, k1=0.35, B2=11.0, kmax=1.25):
        kx, ky, ar = [], [], []
        for b, lo, hi in ((B, 0.0, k1), (B2, k1, kmax)):
            n = int(np.ceil(hi * b))
            ii, jj = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1), indexing="ij")
            ii, jj = ii.ravel(), jj.ravel()
            r = np.hypot(ii, jj) / b
            keep = ((jj > 0) | ((jj == 0) & (ii > 0))) & (r <= hi) & (r > lo)
            kx.append(ii[keep] / b), ky.append(jj[keep] / b)
            ar.append(np.full(keep.sum(), 0.5 * np.pi * (hi ** 2 - lo ** 2) / keep.sum()))
        self.B, self.k1, self.B2, self.kmax = B, k1, B2, kmax
        self.kx, self.ky, self.area = np.concatenate(kx), np.concatenate(ky), np.concatenate(ar)
        self.k = np.hypot(self.kx, self.ky)
        self.n = len(self.k)


def subap_xy():
    """Subaperture centres on the pupil [m]; x along detector columns, y along detector rows."""
    return (RC[:, 1] - 4.0) * D_SUB, (RC[:, 0] - 4.0) * D_SUB


def slope_matrix(m: Modes, d=D_SUB):
    """(2 NS, 2 n): slopes [px] per unit (a, b) [m] of every mode; average gradient over square subapertures."""
    x, y = subap_xy()
    ph = 2 * np.pi * (np.outer(x, m.kx) + np.outer(y, m.ky))
    att = np.sinc(m.kx * d) * np.sinc(m.ky * d) * 2 * np.pi / PX
    gx, gy = m.kx * att, m.ky * att
    return np.concatenate([np.concatenate([-gx * np.sin(ph), gx * np.cos(ph)], 1), np.concatenate([-gy * np.sin(ph), gy * np.cos(ph)], 1)], 0)


def phase_matrix(m: Modes, x, y):
    """Values of the cosine and sine waves (columns) at the positions `x`, `y` (rows)."""
    ph = 2 * np.pi * (np.outer(x, m.kx) + np.outer(y, m.ky))
    return np.concatenate([np.cos(ph), np.sin(ph)], 1)


def var_modes(m, r0, L0):
    """Variance [m^2] of each of a_k, b_k for a von Karman spectrum (Fried parameter r0 at 500 nm, outer scale L0)."""
    psd = 0.0229 * r0 ** (-5.0 / 3.0) * (jnp.asarray(m.k) ** 2 + L0 ** -2) ** (-11.0 / 6.0)      # rad^2 m^2 at 500 nm
    return 2.0 * psd * jnp.asarray(m.area) * (LAM / (2 * jnp.pi)) ** 2


def decay(k, gam, pw=2.0 / 3.0):
    """Decorrelation rate [1/s] of a wave of k cycles/m; gam = rate at 1 cycle/m (pw = 2/3: eddy turnover)."""
    return gam * k ** pw


def autocov(x):
    """Matern-3/2 temporal correlation of the co-moving pattern (smooth in time, no 1/f^2 wings)."""
    return (1.0 + x) * jnp.exp(-x)


def slope_cov(p, m: Modes, S, taus):
    """Model covariance <s(t + tau) s(t)^T> for lags taus, (len(taus), 2NS, 2NS), without noise.

    p: dict with arrays r0f (r0^-5/3 of each layer), vx, vy [m/s], gam [1/s], and scalar L0 [m].
    """
    k = jnp.asarray(m.k)
    Sa, Sb = jnp.asarray(S[:, :m.n]), jnp.asarray(S[:, m.n:])

    def layer(r0f, vx, vy, gam):
        var = var_modes(m, 1.0, p["L0"]) * r0f

        def one(tau):
            th = 2 * jnp.pi * (m.kx * vx + m.ky * vy) * tau
            w = var * autocov(decay(k, gam, p.get("pw", 2.0 / 3.0)) * tau)
            c, s = w * jnp.cos(th), w * jnp.sin(th)
            # a' = a c - b s ; b' = a s + b c
            return (Sa * c + Sb * s) @ Sa.T + (Sb * c - Sa * s) @ Sb.T
        return jax.vmap(one)(taus)
    return jax.vmap(layer)(p["r0f"], p["vx"], p["vy"], p["gam"]).sum(0)

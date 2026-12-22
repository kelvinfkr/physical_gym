# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Telescope, atmosphere, Shack-Hartmann sensor, deformable mirror and image in JAX (the plant; differentiable, jit, vmap).

Atmosphere: drifting FFT phase screens (von Karman), NOT the plane-wave state space of the twin.  Wavefronts are optical
path differences [m] on a grid of 8 x 8 points per subaperture (0.1125 m) with one guard point on each side.
Sensor: mean gradient over each subaperture (geometric optics) + read noise.  Mirror: shapes of the 60 MACAO electrodes
recovered from the instrument's own interaction matrix, acting one frame after the command (as in the telemetry).
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from . import turb as T
from .layout import RC

NPS = 8                                   # grid points per subaperture
NG = 9 * NPS + 2                          # 74: 72 + guard
DX = T.D_SUB / NPS                        # 0.1125 m
_c = (np.arange(NG) - (NG - 1) / 2) * DX
YY, XX = np.meshgrid(_c, _c, indexing="ij")
RR = np.hypot(XX, YY)
PUPIL = ((RR <= T.D_PUPIL / 2) & (RR >= T.OBSC * T.D_PUPIL / 2)).astype(float)      # row = y, column = x
NSCREEN = 2048                            # 230 m screens
LAM_K = 2.2e-6                            # [m] imaging wavelength (K band)


def screen_filter(L0, n=NSCREEN, dx=DX):
    """Amplitude filter that turns white noise into a von Karman phase screen for r0 = 1 m."""
    f = np.fft.fftfreq(n, dx)
    k2 = f[:, None] ** 2 + f[None] ** 2
    psd = 0.0229 * (k2 + L0 ** -2) ** (-11 / 6)                      # r0 = 1 m at 500 nm [rad^2 m^2]
    psd[0, 0] = 0.0
    return np.sqrt(psd) / (n * dx) * n ** 2 * T.LAM / (2 * np.pi)    # -> OPD [m] per unit white noise


def _cubic(u):
    return jnp.stack([((-0.5 * u + 1.0) * u - 0.5) * u, (1.5 * u - 2.5) * u * u + 1.0, ((-1.5 * u + 2.0) * u + 0.5) * u, (0.5 * u - 0.5) * u * u])


_r0 = 1 + NPS * RC[:, 0]
_c0 = 1 + NPS * RC[:, 1]
_ii = np.stack([np.arange(a, a + NPS) for a in _r0])          # rows of every subaperture
_jj = np.stack([np.arange(a, a + NPS) for a in _c0])


def slopes_of(w):
    """Mean gradient over every subaperture [px]; w (NG, NG) in metres."""
    ex = 0.5 * (w[:, 1:] + w[:, :-1])                          # values on the vertical grid lines
    ey = 0.5 * (w[1:] + w[:-1])
    gx = (ex[_ii, (_c0 + NPS - 1)[:, None]] - ex[_ii, (_c0 - 1)[:, None]]).mean(1)
    gy = (ey[(_r0 + NPS - 1)[:, None], _jj] - ey[(_r0 - 1)[:, None], _jj]).mean(1)
    return jnp.concatenate([gx, gy]) / T.D_SUB / T.PX


def detilt_basis():
    """Orthonormal piston, tip, tilt on the pupil."""
    P = PUPIL.ravel() > 0
    B = np.stack([np.ones(P.sum()), XX.ravel()[P], YY.ravel()[P]], 1)
    return np.linalg.qr(B)[0]


def strehl(w, lam=LAM_K):
    """Instantaneous on-axis Strehl ratio of OPD maps (..., NG, NG)."""
    P = jnp.asarray(PUPIL)
    a = (P * jnp.exp(2j * jnp.pi * w / lam)).sum((-1, -2)) / P.sum()
    return jnp.abs(a) ** 2


def psf(w, lam=LAM_K, pad=512):
    """Image (pad, pad) of a point source, peak of the perfect pupil = 1; pixel = lam / (pad DX) rad."""
    P = jnp.asarray(PUPIL)
    f = jnp.fft.fftshift(jnp.fft.fft2(P * jnp.exp(2j * jnp.pi * w / lam), (pad, pad)))
    return jnp.abs(f) ** 2 / P.sum() ** 2
# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Interpolation, the forecast grid of the planner and spectral samples of random fields."""

import jax
import jax.numpy as jnp

KM = 111.195  # km per degree of latitude
GT = jnp.arange(0.0, 24.1, 2.0)
GZ = jnp.linspace(jnp.log(4800.0), jnp.log(14500.0), 16)
GX = jnp.linspace(-900.0, 900.0, 11)


def multilinear(f, idx):
    """f [c, n1..nk] at fractional indices idx [k] -> [c] (clamped)."""
    lo = []
    fr = []
    for i, n in zip(idx, f.shape[1:]):
        i = jnp.clip(i, 0.0, n - 1.0)
        a = jnp.clip(jnp.floor(i), 0, n - 2).astype(int)
        lo.append(a)
        fr.append(i - a)
    out = 0.0
    k = len(idx)
    for c in range(2**k):
        w = 1.0
        j = []
        for d in range(k):
            b = (c >> d) & 1
            w = w * (fr[d] if b else 1 - fr[d])
            j.append(lo[d] + b)
        out = out + w * f[(slice(None),) + tuple(j)]
    return out


def features(key, kind, n):
    """Spectral samples [n, 4] and phases of a unit Matern field: kind 0 -> nu 3/2, kind 1 -> nu 1/2, kind 2 -> Gaussian."""
    a, b, c = jax.random.split(key, 3)
    z = jax.random.normal(a, (n, 4))
    if kind == 0:
        z = z * jnp.sqrt(3.0 / (jax.random.normal(b, (n, 3)) ** 2).sum(-1, keepdims=True))
    elif kind == 1:
        z = z / jnp.maximum(jnp.abs(jax.random.normal(b, (n, 1))), 0.02)
    return z, 2 * jnp.pi * jax.random.uniform(c, (n,))


def on_grid(f, x, y, lnp, tau, cx, cy):
    """f [c, T, Z, Y, X] at lead tau (h)."""
    dx = GX[1] - GX[0]
    return multilinear(f, (tau / 2.0, (lnp - GZ[0]) / (GZ[1] - GZ[0]), (cy - y - GX[0]) / dx, (x - cx - GX[0]) / dx))

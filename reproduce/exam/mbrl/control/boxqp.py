# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Box-constrained quadratic program by projected Newton ("Control-Limited
Differential Dynamic Programming", ICRA 2014, Appendix I, Eq. 14-19 and Algorithm I), written with a fixed
number of iterations and masks so that it runs inside vmap and scan."""
from __future__ import annotations

import jax
import jax.numpy as jnp

ALPHAS = 0.5 ** jnp.arange(8)


def clamped(x, g, lo, hi):
    """Eq. 15a: at a bound with the gradient pushing outwards."""
    return ((x <= lo) & (g > 0)) | ((x >= hi) & (g < 0))


def masked_solve(H, free, rhs):
    """Solve H_ff y_f = rhs_f, y_c = 0. ``rhs`` [n, k]."""
    f = free.astype(H.dtype)
    Hf = H * f[:, None] * f[None, :] + jnp.diag(1.0 - f)
    return jnp.linalg.solve(Hf, rhs * f[:, None])


def box_qp(H, q, lo, hi, x0, iters: int = 6):
    """min 1/2 x'Hx + q'x, lo <= x <= hi. Returns (x, free set at the solution)."""
    def f(x):
        return 0.5 * x @ H @ x + q @ x

    def body(x, _):
        g = q + H @ x
        free = ~clamped(x, g, lo, hi)
        dx = -masked_solve(H, free, g[:, None])[:, 0]                      # Eq. 17, same step in difference form
        cand = jnp.clip(x + ALPHAS[:, None] * dx, lo, hi)                  # Eq. 18, all step sizes at once
        gain = f(x) - jax.vmap(f)(cand)
        ok = gain >= 0.1 * ((x - cand) @ g)                                # Eq. 19 with gamma = 0.1
        best = jnp.argmax(ok)                                              # largest accepted step
        return jnp.where(jnp.any(ok), cand[best], x), None

    x, _ = jax.lax.scan(body, jnp.clip(x0, lo, hi), None, length=iters)
    return x, ~clamped(x, q + H @ x, lo, hi)

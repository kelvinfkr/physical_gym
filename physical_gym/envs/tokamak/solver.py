# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The equilibrium of one time step by Anderson acceleration, differentiated through the implicit function theorem.

core.step finds the current distribution w = G(w) by 40 relaxed Picard sweeps and is differentiated through all of them.
Here the same fixed point is found by a few accelerated sweeps from the previous step's solution, and its derivative by
solving the linearised equation dw = G_w dw + G_d dd at the solution (forward and reverse mode; no sweep is stored).
Eight sweeps are closer to the converged solution than 40 relaxed ones (tests/test_tokamak.py).
The twin uses this solver; the plant keeps core.step, on which the validation comparisons were made."""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import core

N_SWEEPS = 8


class Drive(NamedTuple):
    """Everything the equilibrium of one step depends on."""
    c: jax.Array       # (C,) A, conductor currents if the new plasma current vanished
    psi: jax.Array     # Wb, their flux on the grid
    psi_l: jax.Array   # Wb, and at the limiter
    Psi: jax.Array     # Wb, flux linked by the plasma at the previous step
    prof: core.Profile
    axis: jax.Array    # (2,) m, search seed of the magnetic axis
    Ainv: jax.Array    # (C, C) inverse of M_cc + dt R


def anderson(G, x0, n: int, m: int = 3, ridge: float = 1e-7):
    """n evaluations of G combined by Anderson acceleration (type II, window m; Walker & Ni 2011). Returns the last
    iterate and the 1-norm of the last correction."""
    H = jnp.zeros((m,) + x0.shape, x0.dtype)

    def body(c, k):
        x, X, F, xp, fp, _ = c
        f = G(x) - x
        push = lambda h, d: jnp.where(k > 0, jnp.roll(h, 1, 0).at[0].set(d), h)
        X, F = push(X, x - xp), push(F, f - fp)
        A = F @ F.T
        s = 1.0 / jnp.sqrt(jnp.diag(A) + 1e-30)                    # the differences shrink by orders of magnitude: equilibrate
        ok = (jnp.arange(m) < k).astype(x0.dtype)
        As = A * s[:, None] * s * ok[:, None] * ok + jnp.diag(1.0 - ok) + ridge * jnp.eye(m, dtype=x0.dtype)
        g = jnp.linalg.solve(As, ok * s * (F @ f)) * s * ok
        g = jnp.where(jnp.all(jnp.isfinite(g)), g, 0.0)            # singular in single precision: an ordinary sweep instead
        return (x + f - g @ (X + F), X, F, x, f, jnp.abs(f).sum()), None
    c, _ = jax.lax.scan(body, (x0, H, H, x0, jnp.zeros_like(x0), jnp.ones((), x0.dtype)), jnp.arange(n))
    return c[0], c[5]


def fixed_point(G, w0, d, n: int, m: int, n_diff: int):
    """w = G(w, d) from w0. Derivatives with respect to d only: the solution does not depend on the starting point."""
    @jax.custom_jvp
    def solve(w0, d):
        return anderson(lambda w: G(w, d), w0, n, m)

    @solve.defjvp
    def _(primals, tangents):
        w0, d = primals
        w, res = solve(w0, d)
        _, Gw = jax.linearize(lambda w: G(w, d), w)
        _, b = jax.jvp(lambda d: G(w, d), (d,), (tangents[1],))
        lin = lambda A, b: anderson(lambda x: x + b - A(x), b, n_diff, m)[0]
        dw = jax.lax.custom_linear_solve(lambda x: x - Gw(x), b, lin, transpose_solve=lin)
        return (w, res), (dw, jnp.zeros_like(res))
    return solve(w0, d)


@core.full_precision
def step(st: core.Static, pl: core.Plasma, v, prof: core.Profile, n_iter: int = N_SWEEPS, fac: core.Factored = None, Ainv=None,
         window: int = 3, n_diff: int | None = None):
    """Drop-in for core.step: same equations, arguments and results. n_iter: accelerated sweeps; n_diff: sweeps of the
    linearised equation (default n_iter)."""
    shp = st.pmask.shape
    Ai = st.Ainv if Ainv is None else Ainv
    b = st.M_cc @ pl.I + st.M_cp @ (pl.Ip * pl.w) + st.dt * v

    def field(w, d):
        """Plasma current, flux on the grid and at the limiter, conductor currents of a current distribution."""
        cw = d.Ainv @ (st.M_cp @ w)
        K, K_l = (st.K @ w, st.K_l @ w) if fac is None else (fac.M_gp @ w - fac.M_gc @ cw, fac.Lp @ w - fac.Lc @ cw)
        ip = (d.Psi - w @ d.psi[st.Pidx]) / (w @ K[st.Pidx] + st.dt * d.prof.R_p)
        return ip, ip * K + d.psi, ip * K_l + d.psi_l, d.c - ip * cw

    def sweep(w, d):
        _, psi, psi_l, _ = field(w, d)
        bd = core.boundary(psi.reshape(shp), psi_l, d.axis, st)
        s = core.shape_fn(*core.plasma_region(psi[st.Pidx], bd, st), st, d.prof)
        tot = s.sum()
        return jnp.where(tot > 0, s / jnp.where(tot > 0, tot, 1.0), w)

    c = Ai @ b
    psi_c, psi_cl = (st.H @ b, st.H_l @ b) if fac is None else (fac.M_gc @ c, fac.Lc @ c)
    d = Drive(c, psi_c, psi_cl, pl.Psi, prof, pl.axis, Ai)
    w, res = fixed_point(sweep, pl.w, d, n_iter, window, n_iter if n_diff is None else n_diff)
    ip, psi, psi_l, I = field(w, d)
    bd = core.boundary(psi.reshape(shp), psi_l, d.axis, st)
    new = core.Plasma(I=I, w=w, Ip=ip, Psi=w @ psi[st.Pidx], axis=jnp.stack([bd["ra"], bd["za"]]))
    return new, dict(psi=psi.reshape(shp), residual=res, **bd)

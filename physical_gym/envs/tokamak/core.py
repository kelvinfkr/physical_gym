# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Free-boundary evolutive equilibrium (massless plasma) in JAX: one implicit-Euler time step.

Model (sources in docs/envs/tokamak.md):
  * conductors (coils and vessel bands, C circuits):  d/dt [M_cc I + M_cp J] + R_hat I = v
  * plasma current J on the P grid cells, in force balance at every instant (Grad-Shafranov),
    with the toroidal current density
        j_phi = lambda [beta0 R/R0 + (1-beta0) R0/R] (1 - psiN^alpha_m)^alpha_n   inside the LCFS
  * total plasma current from the plasma circuit equation (current-weighted flux):
        d/dt (sum_j w_j psi_j) + R_p Ip = 0,   w = J/Ip
  * LCFS flux psi_b = max(flux of the limiter points seen from the axis, X-point flux of saddles seen from the axis).

Implicit Euler in the circuits lets us eliminate I analytically: for a trial plasma current J,
    I^{n+1} = Ainv (b - M_cp J),     b = M_cc I^n + M_cp J^n + dt v,    A = M_cc + dt R_hat
    psi(grid) = K J + H b,           K = M_gp - M_gc Ainv M_cp,   H = M_gc Ainv
so every Picard iteration is one (N x P) mat-vec; there is no per-environment factorisation.
"""
from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp


class Static(NamedTuple):
    K: jax.Array
    H: jax.Array
    K_l: jax.Array
    H_l: jax.Array
    M_cc: jax.Array
    M_cp: jax.Array
    Ainv: jax.Array
    Rhat: jax.Array
    Pidx: jax.Array
    Rp: jax.Array
    Zp: jax.Array
    pmask: jax.Array
    Rg: jax.Array
    Zg: jax.Array
    lim: jax.Array
    dt: float
    dR: float
    dZ: float
    R0: float


def make_static(mats, dtype=jnp.float32):
    f = lambda k: jnp.asarray(mats[k], dtype)
    return Static(K=f("K"), H=f("H"), K_l=f("K_l"), H_l=f("H_l"), M_cc=f("M_cc"), M_cp=f("M_cp"),
                  Ainv=f("Ainv"), Rhat=f("Rhat"), Pidx=jnp.asarray(mats["P"], jnp.int32), Rp=f("Rp"),
                  Zp=f("Zp"), pmask=jnp.asarray(mats["pmask"]), Rg=f("R"), Zg=f("Z"), lim=f("lim"),
                  dt=float(mats["dt"]), dR=float(mats["dR"]), dZ=float(mats["dZ"]), R0=float(mats["R0"]))


class Profile(NamedTuple):
    beta0: jax.Array     # pressure-driven fraction of the current density (sets beta_p)
    alpha_m: jax.Array   # profile exponents (alpha_n sets peaking / internal inductance)
    alpha_n: jax.Array
    R_p: jax.Array       # plasma loop resistance (ohm)


class Plasma(NamedTuple):
    I: jax.Array         # (C,) circuit ampere-turns
    w: jax.Array         # (P,) normalised current distribution, sum = 1
    Ip: jax.Array        # plasma current (A)
    Psi: jax.Array       # current-weighted flux sum_j w_j psi_j (Wb)
    axis: jax.Array      # (2,) magnetic axis R, Z (search seed for the next step)


def double_precision():
    """Context in which jax computes in 64 bit (jax.experimental.enable_x64 before the function moved to jax.enable_x64)."""
    if hasattr(jax, "enable_x64"):
        return jax.enable_x64(True)
    from jax.experimental import enable_x64
    return enable_x64()


# ------------------------------------------------------------------ grid analysis
def _derivs(psi, dR, dZ):
    pR = (jnp.roll(psi, -1, 1) - jnp.roll(psi, 1, 1)) / (2 * dR)
    pZ = (jnp.roll(psi, -1, 0) - jnp.roll(psi, 1, 0)) / (2 * dZ)
    pRR = (jnp.roll(psi, -1, 1) - 2 * psi + jnp.roll(psi, 1, 1)) / dR**2
    pZZ = (jnp.roll(psi, -1, 0) - 2 * psi + jnp.roll(psi, 1, 0)) / dZ**2
    pRZ = (jnp.roll(jnp.roll(psi, -1, 0), -1, 1) - jnp.roll(jnp.roll(psi, -1, 0), 1, 1)
           - jnp.roll(jnp.roll(psi, 1, 0), -1, 1) + jnp.roll(jnp.roll(psi, 1, 0), 1, 1)) / (4 * dR * dZ)
    nz, nr = psi.shape
    interior = jnp.zeros((nz, nr), bool).at[1:-1, 1:-1].set(True)
    return pR, pZ, pRR, pZZ, pRZ, interior


def _neighbours_cmp(x, op):
    out = jnp.ones(x.shape, bool)
    for dz in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if dz == 0 and dr == 0:
                continue
            out = out & op(x, jnp.roll(jnp.roll(x, dz, 0), dr, 1))
    return out


def _newton(idx, psi, d, st):
    pR, pZ, pRR, pZZ, pRZ = (a.ravel()[idx] for a in d[:5])
    det = pRR * pZZ - pRZ**2
    safe = jnp.where(jnp.abs(det) > 0, det, 1.0)
    dr = -(pZZ * pR - pRZ * pZ) / safe
    dz = -(-pRZ * pR + pRR * pZ) / safe
    dr = jnp.clip(dr, -st.dR, st.dR)
    dz = jnp.clip(dz, -st.dZ, st.dZ)
    nr = st.Rg.shape[0]
    r = st.Rg[idx % nr] + dr
    z = st.Zg[idx // nr] + dz
    val = psi.ravel()[idx] + pR * dr + pZ * dz + 0.5 * (pRR * dr**2 + 2 * pRZ * dr * dz + pZZ * dz**2)
    return r, z, val


def interp(psi, st, r, z):
    """Bilinear interpolation of a grid field at points r, z (any shape)."""
    nr, nz = st.Rg.shape[0], st.Zg.shape[0]
    fr = jnp.clip((r - st.Rg[0]) / st.dR, 0, nr - 1 - 1e-4)
    fz = jnp.clip((z - st.Zg[0]) / st.dZ, 0, nz - 1 - 1e-4)
    i, k = jnp.floor(fr).astype(jnp.int32), jnp.floor(fz).astype(jnp.int32)
    a, b = fr - i, fz - k
    return ((1 - a) * (1 - b) * psi[k, i] + a * (1 - b) * psi[k, i + 1]
            + (1 - a) * b * psi[k + 1, i] + a * b * psi[k + 1, i + 1])


def analyse(psi, axis_prev, st, n_cand=4, n_line=12):
    """Magnetic axis (local max nearest the previous axis) and lower/upper X-points."""
    d = _derivs(psi, st.dR, st.dZ)
    pR, pZ, pRR, pZZ, pRZ, interior = d
    det = pRR * pZZ - pRZ**2
    region = interior & st.pmask
    RR = jnp.broadcast_to(st.Rg[None, :], psi.shape)
    ZZ = jnp.broadcast_to(st.Zg[:, None], psi.shape)
    # axis
    is_max = region & _neighbours_cmp(psi, jnp.greater_equal) & (pRR < 0) & (det > 0)
    dist2 = (RR - axis_prev[0]) ** 2 + (ZZ - axis_prev[1]) ** 2
    score = jnp.where(is_max, dist2, jnp.inf).ravel()
    fallback = jnp.argmax(jnp.where(region, psi, -jnp.inf).ravel())
    ia = jnp.where(jnp.isfinite(score.min()), jnp.argmin(score), fallback)
    ra, za, psia = _newton(ia, psi, d, st)
    axis_ok = jnp.isfinite(score.min())
    # X-points: saddle nodes that are local minima of |grad psi|^2
    g2 = (pR**2 + pZ**2) / jnp.maximum(RR, 1e-3) ** 2
    sad = region & (det < 0) & _neighbours_cmp(g2, jnp.less_equal)

    def pick(half):
        cand = jnp.where(sad & half & (psi < psia), psi, -jnp.inf).ravel()
        vals, idx = jax.lax.top_k(cand, n_cand)
        rx, zx, px = _newton(idx, psi, d, st)
        t = jnp.linspace(0.0, 1.0, n_line + 2)[1:-1]
        lr = ra + t[None, :] * (rx[:, None] - ra)
        lz = za + t[None, :] * (zx[:, None] - za)
        line = interp(psi, st, lr, lz)
        seen = jnp.all(line >= px[:, None] - 1e-4 * jnp.abs(psia - px[:, None]), axis=1)
        ok = jnp.isfinite(vals) & seen
        k = jnp.argmax(ok)  # first valid (highest psi) candidate
        return rx[k], zx[k], px[k], ok[k]

    xl = pick(ZZ < za)
    xu = pick(ZZ > za)
    return (ra, za, psia, axis_ok), xl, xu


def shape_fn(psiN, inside, st, prof):
    R = st.Rp
    f = prof.beta0 * R / st.R0 + (1 - prof.beta0) * st.R0 / R
    # Outside, x = 1 would give 0 ** alpha_n, whose derivative is infinite for alpha_n < 1 and, times the zero of the
    # clip or of the branch not taken, NaN. The points that carry no current get another base before the power.
    y = 1.0 - jnp.clip(psiN, 0.0, 1.0) ** prof.alpha_m
    on = inside & (y > 0.0)
    return jnp.where(on, f * jnp.where(on, y, 0.5) ** prof.alpha_n, 0.0)


def boundary(psi_grid, psi_lim, axis_prev, st, n_line=12):
    (ra, za, psia, aok), xl, xu = analyse(psi_grid, axis_prev, st)
    # limiter flux: only limiter points the axis "sees" (psi does not dip below the point's value on the straight
    # line from the axis). In a diverted configuration the wall near a divertor coil, beyond the X-point, has a
    # higher flux than the separatrix and must not define the boundary.
    t = jnp.linspace(0.0, 1.0, n_line + 2)[1:-1]
    line = interp(psi_grid, st, ra + t[None, :] * (st.lim[:, :1] - ra), za + t[None, :] * (st.lim[:, 1:] - za))
    seen = jnp.all(line >= psi_lim[:, None] - 1e-3 * jnp.abs(psia - psi_lim[:, None]), axis=1)
    plim = jnp.where(jnp.any(seen), jnp.max(jnp.where(seen, psi_lim, -jnp.inf)), psi_lim.max())
    pb = plim
    pb = jnp.where(xl[3], jnp.maximum(pb, xl[2]), pb)
    pb = jnp.where(xu[3], jnp.maximum(pb, xu[2]), pb)
    diverted = (xl[3] & (xl[2] > plim)) | (xu[3] & (xu[2] > plim))
    return dict(ra=ra, za=za, psia=psia, axis_ok=aok, psib=pb, psi_lim=plim, diverted=diverted,
                xl=xl, xu=xu)


def plasma_region(psi_p, bd, st):
    span = bd["psia"] - bd["psib"]
    psiN = (bd["psia"] - psi_p) / jnp.where(span > 0, span, 1.0)
    inside = (psiN < 1.0) & (span > 0)
    xl, xu = bd["xl"], bd["xu"]
    inside = inside & ~(xl[3] & (st.Zp < xl[1])) & ~(xu[3] & (st.Zp > xu[1]))
    return psiN, inside


class Factored(NamedTuple):
    """Green's matrices for the unfactored form psi = M_gp J + M_gc I (same numbers as K, H; see step)."""
    M_gp: jax.Array
    M_gc: jax.Array
    Lp: jax.Array
    Lc: jax.Array


def make_factored(mats, dtype=jnp.float32):
    return Factored(*(jnp.asarray(mats[k], dtype) for k in ("M_gp", "M_gc", "Lp", "Lc")))


def full_precision(fn):
    """Trace fn with full-precision matrix products. On recent NVIDIA GPUs jax multiplies float32 matrices in TF32
    (relative error 1e-3) by default, which moves the boundary by centimetres within an episode. No effect on the CPU or in float64."""
    @functools.wraps(fn)
    def g(*a, **k):
        with jax.default_matmul_precision("highest"):
            return fn(*a, **k)
    return g


# Picard iterations per time step of the plant and of the controllers' inner model. With 8 the current distribution lags
# behind and the vertical growth rate of the lower-single-null plasma comes out 16 % low.
N_ITER = 40


@full_precision
def step(st: Static, pl: Plasma, v, prof: Profile, n_iter: int = N_ITER, relax: float = 0.7, fac: Factored = None, Ainv=None):
    """One implicit-Euler step. v: (C,) volts per turn on every circuit (zeros on vessel bands).
    With fac and Ainv the eliminated matrices K, H are not used: psi = M_gp J + M_gc Ainv (b - M_cp J) is evaluated
    as written, so Ainv = (M_cc + dt R_hat)^-1 may depend on a traced conductor resistance (the twin estimates the
    vessel resistance this way). Both forms give the same step."""
    b = st.M_cc @ pl.I + st.M_cp @ (pl.Ip * pl.w) + st.dt * v
    shp = st.pmask.shape
    if fac is None:
        Ai = st.Ainv
        Hb, Hb_l = st.H @ b, st.H_l @ b
        K_of = lambda w: (st.K @ w, st.K_l @ w)
    else:
        Ai = st.Ainv if Ainv is None else Ainv
        Ab = Ai @ b
        Hb, Hb_l = fac.M_gc @ Ab, fac.Lc @ Ab

        def K_of(w):
            c = Ai @ (st.M_cp @ w)
            return fac.M_gp @ w - fac.M_gc @ c, fac.Lp @ w - fac.Lc @ c

    def solve_given(w):
        Kw, Kw_l = K_of(w)
        Kw_p = Kw[st.Pidx]
        ip = (pl.Psi - w @ Hb[st.Pidx]) / (w @ Kw_p + st.dt * prof.R_p)
        psi = ip * Kw + Hb
        psi_l = ip * Kw_l + Hb_l
        return ip, psi, psi_l

    def body(carry, _):
        w, axis, _r = carry
        ip, psi, psi_l = solve_given(w)
        bd = boundary(psi.reshape(shp), psi_l, axis, st)
        psiN, inside = plasma_region(psi[st.Pidx], bd, st)
        s = shape_fn(psiN, inside, st, prof)
        tot = s.sum()
        w_new = jnp.where(tot > 0, s / jnp.where(tot > 0, tot, 1.0), w)
        res = jnp.abs(w_new - w).sum()
        w = (1 - relax) * w + relax * w_new
        return (w, jnp.stack([bd["ra"], bd["za"]]), res), None

    (w, axis, res), _ = jax.lax.scan(body, (pl.w, pl.axis, jnp.asarray(1.0, pl.w.dtype)), None, length=n_iter)
    ip, psi, psi_l = solve_given(w)
    J = ip * w
    I = Ai @ (b - st.M_cp @ J)
    Psi = w @ psi[st.Pidx]
    bd = boundary(psi.reshape(shp), psi_l, axis, st)
    new = Plasma(I=I, w=w, Ip=ip, Psi=Psi, axis=jnp.stack([bd["ra"], bd["za"]]))
    return new, dict(psi=psi.reshape(shp), residual=res, **bd)

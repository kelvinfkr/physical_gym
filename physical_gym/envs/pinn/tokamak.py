# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Force balance of the tokamak twin (Grad-Shafranov equation) by an operator network.

At every control step the twin has to find a plasma current distribution that is in force balance with the coil
and vessel fields: a nonlinear fixed point w = G(w). ``tokamak/solver.py`` finds it with 8 accelerated sweeps from the
previous step's solution.

The network has the DeepONet form

    psiN(R, Z; drive) = psiN_ref(R, Z) + sum_k trunk_k(R, Z) branch_k(drive),

a function of the coordinates that holds for all drives, so nothing is retrained for a new equilibrium; on the
twin's grid the trunk collapses to one constant matrix. psiN is the normalised flux (0 on the axis, 1 on the boundary).

Satisfied exactly by the network, for any weights:
  * the exterior problem: flux = Green's functions times currents, for the plasma, the coils and the vessel, so there is no
    artificial boundary condition on a box;
  * the current profile family j = lambda (beta0 R/R0 + (1 - beta0) R0/R)(1 - psiN^am)^an inside the boundary, >= 0, zero
    outside, and its normalisation; the plasma-circuit and conductor equations.

Learned: the shape of psiN. The loss is the Grad-Shafranov residual in integral form: put psiN into the source,
apply the inverse elliptic operator (the Green's matrix), find axis and boundary, and compare the resulting psiN' with
psiN. This is the residual of  Delta* psi = -2 pi mu0 R j(psi)  preconditioned with the exact inverse of Delta*;
the plain differential residual is ill conditioned (Krishnapriyan et al. 2021) and is only used as a check
(``gs_residual``). A sweep and a residual evaluation are the same computation, therefore a prediction can be corrected
by a few exact sweeps, and the size of the last correction is an error signal that needs neither an ensemble nor a
reference solution.

Accuracy, speed and the limits of its use: docs/envs/pinn.md.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...mbrl.common import mlp_apply, mlp_init
from .battery import exact, huber

BASIS = Path(__file__).with_name("data") / "tokamak_basis.npz"


class Drive(NamedTuple):
    """Everything the equilibrium of one step depends on."""
    c: jax.Array         # [C] (M_cc + dt R)^-1 b: conductor currents if the new plasma current vanished
    Psi: jax.Array       # Wb, flux linked by the plasma at the previous step
    beta0: jax.Array
    alpha_m: jax.Array
    alpha_n: jax.Array
    R_p: jax.Array
    axis: jax.Array      # [2] search seed for the magnetic axis
    Ainv: jax.Array      # [C, C]


class Sizes(NamedTuple):
    hidden: tuple = (256, 256, 256)
    rank: int = 64
    trunk: tuple = (64, 64)
    modes: int = 24


@lru_cache(None)
def _core():
    with jax.ensure_compile_time_eval():       # the first call may come from inside a jit
        from ..tokamak import core
    return core


def directions(A) -> np.ndarray:
    """Singular directions of ``A``, each times its singular value. Their signs are arbitrary and differ between builds of LAPACK, and a network is only right in the
    ones that it was trained in. The ones of the limited plasma are therefore kept in a file; other matrices are decomposed here."""
    with np.load(BASIS) as f:
        kept = f["basis"]
    if kept.shape[1] == A.shape[1] and np.abs(kept.T @ kept - A.T @ A).max() < 1e-4 * np.abs(A.T @ A).max():
        return kept
    _, s, Vt = np.linalg.svd(A, full_matrices=False)
    return s[:, None] * Vt


class Balance:
    """Force balance of one environment object (its grid, Green's matrices and reference equilibrium)."""

    def __init__(self, env, sizes: Sizes = Sizes()):
        core = _core()
        self.core, self.env, self.st, self.sizes = core, env, env.st, sizes
        self.fac = env.fac if env.fac is not None else core.make_factored(env.mats, jnp.float32)
        m = env.mats
        self.idx = np.asarray(m["P"], np.int32)
        self.shp = np.asarray(m["pmask"]).shape
        # reference field and drive coordinates: leading singular directions of (conductor currents -> flux at the plasma)
        G = np.asarray(m["M_gc"], np.float64)[self.idx]
        c0 = np.asarray(env.I_ref, np.float64)
        w0 = np.asarray(env.w0, np.float64)
        psi = np.asarray(m["M_gp"], np.float64)[self.idx] @ (env.Ip0 * w0) + G @ c0
        on = w0 > 0
        self.span = float(psi[on].max() - psi[on].min())
        q0 = (psi[on].max() - psi) / self.span
        self.psiN0 = jnp.asarray(np.where((q0 < 1) & ~on, 2 - q0, q0), jnp.float32)
        G1 = G[on] / self.span
        G1 = G1 - G1.mean(0)                                          # a uniform flux moves nothing
        k = sizes.modes
        self.enc = jnp.asarray(directions(G1 / np.sqrt(len(G1)))[:k] * 20.0, jnp.float32)      # unit = 5 % of the flux span
        self.back = jnp.asarray(np.linalg.pinv(np.asarray(self.enc, np.float64)), jnp.float32)   # coordinates -> conductor currents
        self.c0 = jnp.asarray(c0, jnp.float32)
        R, Z = np.asarray(m["Rp"]), np.asarray(m["Zp"])
        self.xy = jnp.asarray(np.c_[(R - R.mean()) / (np.ptp(R) / 2), (Z - Z.mean()) / (np.ptp(Z) / 2)], jnp.float32)
        self.n_in = k + 5

    # ---- drive ----------------------------------------------------------------------------------------------
    @exact
    def drive(self, pl, v, prof, Ainv=None) -> Drive:
        st = self.st
        Ainv = st.Ainv if Ainv is None else Ainv
        b = st.M_cc @ pl.I + st.M_cp @ (pl.Ip * pl.w) + st.dt * v
        return Drive(Ainv @ b, pl.Psi, prof.beta0, prof.alpha_m, prof.alpha_n, prof.R_p, pl.axis, Ainv)

    # ---- one sweep = one residual evaluation -----------------------------------------------------------------
    @exact
    def field(self, w, d: Drive):
        """Flux on the grid and at the limiter for a current distribution (Green's functions, conductors eliminated)."""
        f, st = self.fac, self.st
        cw = d.Ainv @ (st.M_cp @ w)
        K, K_l = f.M_gp @ w - f.M_gc @ cw, f.Lp @ w - f.Lc @ cw
        H, H_l = f.M_gc @ d.c, f.Lc @ d.c
        ip = (d.Psi - w @ H[self.idx]) / (w @ K[self.idx] + st.dt * d.R_p)
        return ip, ip * K + H, ip * K_l + H_l, d.c - ip * cw

    def current(self, psiN, d: Drive, inside=None):
        """Normalised current distribution of a flux shape."""
        prof = self.core.Profile(d.beta0, d.alpha_m, d.alpha_n, d.R_p)
        s = self.core.shape_fn(psiN, psiN < 1.0 if inside is None else inside, self.st, prof)
        tot = s.sum()
        return jnp.where(tot > 0, s / jnp.where(tot > 0, tot, 1.0), self.env.w0)

    @exact
    def sweep(self, w, axis, d: Drive):
        ip, psi, psi_l, _ = self.field(w, d)
        bd = self.core.boundary(psi.reshape(self.shp), psi_l, axis, self.st)
        psiN, inside = self.core.plasma_region(psi[self.idx], bd, self.st)
        # Behind an X-point the flux is below the boundary value again without carrying current. Reflecting it there
        # makes "psiN < 1" the plasma, so that the network needs no separate X-point logic.
        return self.current(psiN, d, inside), jnp.where((psiN < 1.0) & ~inside, 2.0 - psiN, psiN), bd

    def finish(self, w, d: Drive, res):
        """The step's result for a given current distribution, as ``core.step`` forms it. ``res`` None: the residual is that of the
        distribution itself, the 1-norm of what one sweep would change, in the unit of the solvers."""
        ip, psi, psi_l, I = self.field(w, d)
        bd = self.core.boundary(psi.reshape(self.shp), psi_l, d.axis, self.st)
        if res is None:                      # field and boundary are known: the rest of one sweep costs next to nothing
            psiN, inside = self.core.plasma_region(psi[self.idx], bd, self.st)
            res = jnp.abs(self.current(psiN, d, inside) - w).sum()
        pl = self.core.Plasma(I=I, w=w, Ip=ip, Psi=w @ psi[self.idx], axis=jnp.stack([bd["ra"], bd["za"]]))
        return pl, dict(bd, psi=psi.reshape(self.shp), residual=res)

    def solve(self, w0, d: Drive, n: int = 8, window: int = 3):
        """Fixed point by ``n`` accelerated sweeps from ``w0``, with implicit derivatives (tokamak/solver.py)."""
        from ..tokamak import solver
        return solver.fixed_point(lambda w, d: self.sweep(w, d.axis, d)[0], w0, d, n, window, max(n, 4))

    # ---- network ----------------------------------------------------------------------------------------------
    @exact
    def coordinates(self, d: Drive):
        """The drive in 29 dimensionless numbers (linear in the drive)."""
        e, nc = self.env, self.env.ncoil
        # the vessel resistance enters through the inverse matrix: one number, its mean effect on the vessel block
        ves = jnp.trace(d.Ainv[nc:, nc:]) / jnp.trace(self.st.Ainv[nc:, nc:]) - 1.0
        x = self.enc @ (d.c - self.c0)
        return jnp.concatenate([x, jnp.stack([(d.Psi - e.Psi0) / self.span * 20.0, (d.beta0 - e.prof0["beta0"]) * 5.0,
                                           (d.alpha_n - e.prof0["alpha_n"]) * 3.0, (d.alpha_m - 2.0) * 3.0, ves * 100.0])]).astype(jnp.float32)

    def features(self, net, d: Drive):
        """Coordinates in units of their spread in the training pool, softly limited."""
        mu, sd = jax.lax.stop_gradient(net["norm"])
        return 4.0 * jnp.arcsinh((self.coordinates(d) - mu) / sd / 4.0)

    def init(self, key, norm=None):
        """``norm``: (mean, sd) of the drive coordinates in the training pool."""
        k1, k2 = jax.random.split(key)
        s = self.sizes
        one = jnp.ones(self.n_in, jnp.float32)
        return {"norm": (0.0 * one, one) if norm is None else norm,
                "branch": mlp_init(k1, (self.n_in, *s.hidden, s.rank), out_scale=0.1),
                "lin": jnp.zeros((self.n_in, s.rank), jnp.float32),
                "trunk": mlp_init(k2, (12, *s.trunk, s.rank), out_scale=1.0)}

    @exact
    def trunk(self, net):
        """[P, rank] values of the coordinate functions at the grid cells."""
        x, y = self.xy[:, 0], self.xy[:, 1]
        f = jnp.stack([x, y] + [g(k * a) for k in (1.5, 3.0) for a in (x, y) for g in (jnp.sin, jnp.cos)]
                      + [x * y, x**2 - y**2], 1)
        return mlp_apply(net["trunk"], f, jnp.tanh)

    @exact
    def psi_n(self, net, d: Drive, T=None):
        f = self.features(net, d)
        T = self.trunk(net) if T is None else T
        return self.psiN0 + 0.1 * (T @ (mlp_apply(net["branch"], f, jax.nn.silu) + f @ net["lin"]))

    def predict(self, net, d: Drive, T=None):
        return self.current(self.psi_n(net, d, T), d)

    # ---- losses ------------------------------------------------------------------------------------------------
    def _err(self, a, b):
        """Flux shapes are compared where the plasma is or could be (psiN < 1.2); unit 1e-3 of the flux span."""
        on = jax.lax.stop_gradient(jnp.minimum(a, b) < 1.2)
        return jnp.sum(huber((a - b) * 1e3) * on) / jnp.maximum(on.sum(), 1)

    def equation_loss(self, net, d: Drive, T=None):
        p = self.psi_n(net, d, T)
        _, p2, _ = self.sweep(self.current(p, d), d.axis, d)
        return self._err(p, jnp.nan_to_num(p2, nan=2.0))

    # ---- independent check ----------------------------------------------------------------------------------------
    @exact
    def gs_residual(self, w, d: Drive):
        """Relative size of  Delta* psi + 2 pi mu0 R j  (five-point stencil, psi in Wb) inside the plasma."""
        st = self.st
        ip, psi, _, _ = self.field(w, d)
        psi = psi.reshape(self.shp) - psi.mean()
        dR, dZ, R = st.dR, st.dZ, st.Rg
        a = (R / (R + 0.5 * dR) * (jnp.roll(psi, -1, 1) - psi) - R / (R - 0.5 * dR) * (psi - jnp.roll(psi, 1, 1))) / dR**2
        z = (jnp.roll(psi, -1, 0) - 2 * psi + jnp.roll(psi, 1, 0)) / dZ**2
        src = 2 * jnp.pi * 4e-7 * jnp.pi * st.Rp * (ip * w / (dR * dZ))
        r = (a + z).ravel()[self.idx] + src
        on = w > 0
        return jnp.sqrt(jnp.sum(r**2 * on) / jnp.sum(src**2 * on))


# ---- the twin with the network as its solver ---------------------------------------------------------------------
def make_step(bal: Balance, net, n: int = 0):
    """A drop-in for ``core.step``: the network's prediction, corrected by ``n`` accelerated sweeps. The reported residual is the size of the last
    correction, or of the correction that one sweep would make if n = 0. The environment treats it like that of its solver: a plasma whose
    residual exceeds the limit counts as lost, one above a fifth of it as not converged."""
    T = bal.trunk(net)

    def step(st, pl, v, prof, n_iter=None, relax=None, fac=None, Ainv=None):
        d = bal.drive(pl, v, prof, Ainv)
        w, res = bal.predict(net, d, T), None
        if n:
            w, res = bal.solve(w, d, n)
        return bal.finish(w, d, res)
    return step


def with_solver(env, step):
    """``env`` (a twin) with its force-balance solver replaced by ``step``; sensors, reward, loss of plasma and noise are the
    environment's own code."""
    if env.role == "plant":
        raise ValueError("a network replaces the twin, never the plant")
    import copy
    e = copy.copy(env)
    e._equilibrium, e.solver = step, "network"
    return e

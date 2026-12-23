# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Reference equilibrium (offline, float64): coil currents that put the LCFS on a target shape.

Inverse free-boundary problem in the usual isoflux form:
Picard on the plasma current; at each iteration the shaping-coil currents solve a Tikhonov least
squares problem psi(p_k) - psi(p_0) = 0 on target boundary points p_k. Vessel currents are zero
(steady state), Ip and the profile are fixed, the OH and G currents are fixed inputs.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import core
from .machine import Machine, build


def miller(R0, a, kappa, delta, n=24, z0=0.0):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([R0 + a * np.cos(th + np.arcsin(delta) * np.sin(th)), z0 + kappa * a * np.sin(th)], 1)


def lsn_points(R0, a, kappa, delta, kappa_l, delta_l, n=24, gap_deg=28.0):
    """Lower-single-null target: Miller upper half (kappa, delta), a more elongated and triangular lower
    half (kappa_l, delta_l) whose bottom is the X-point (R0 - delta_l a, -kappa_l a). Boundary points
    closer than gap_deg to the bottom are dropped (the separatrix has a corner there); the X-point itself
    is returned separately and gets the conditions psi = psi_b, B_R = B_Z = 0."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    up = np.sin(th) >= 0
    k, d = np.where(up, kappa, kappa_l), np.where(up, delta, delta_l)
    pts = np.stack([R0 + a * np.cos(th + np.arcsin(d) * np.sin(th)), k * a * np.sin(th)], 1)
    keep = np.abs(((np.degrees(th) - 270.0 + 180.0) % 360.0) - 180.0) > gap_deg
    return pts[keep], np.array([R0 - delta_l * a, -kappa_l * a])


DEFAULT_TARGET = dict(R0=0.875, a=0.245, kappa=1.55, delta=0.25)
# kappa / kappa_l chosen from a scan of the growth rate of a rigid-displacement model: 1.30/1.50 -> 84 /s,
# 1.35/1.60 -> 322 /s, 1.40/1.65 -> 626 /s, 1.45/1.70 -> 1112 /s, 1.50/1.80 -> 2605 /s (ideal-wall margin 0.10).
# The fast coil G is small and far from the plasma: holding the plasma 3 mm off its equilibrium height costs about
# 6 times its current limit, at any of these growth rates. The chosen target keeps the growth rate at a few
# hundred per second (rigid model 173 /s) with the static coil loading at 0.92 of the limits.
LSN_TARGET = dict(R0=0.88, a=0.225, kappa=1.33, delta=0.25, kappa_l=1.62, delta_l=0.40)
DEFAULT_PROFILE = dict(beta0=0.35, alpha_m=2.0, alpha_n=1.6)


def design(machine=Machine(), Ip=250e3, target=None, profile=None, I_oh=0.0, gamma=1e-8,
           n_iter=300, relax=0.5, dt=1e-4, x_weight=1.0):
    """x_weight: weight of the X-point conditions of a lower-single-null target relative to the boundary points."""
    target = dict(LSN_TARGET if (target or {}).get("kappa_l") else DEFAULT_TARGET, **(target or {}))
    profile = dict(DEFAULT_PROFILE, **(profile or {}))
    lsn = "kappa_l" in target
    pts, xpt = lsn_points(**target) if lsn else (miller(**target), None)
    mats = build(machine, dt=dt, gap_points=pts, x_point=xpt)
    with core.double_precision():
        st = core.make_static(mats, jnp.float64)
        prof = core.Profile(jnp.float64(profile["beta0"]), jnp.float64(profile["alpha_m"]),
                            jnp.float64(profile["alpha_n"]), jnp.float64(0.0))
        names = mats["coil_names"]
        ncoil = mats["ncoil"]
        shaping = [i for i, n in enumerate(names) if n[0] in "EF"]
        i_oh = names.index("OH")
        Gp, Gc = mats["Gp"], mats["Gc"][:, :ncoil]
        M_gp, M_gc = mats["M_gp"], mats["M_gc"][:, :ncoil]
        Lp, Lc = mats["Lp"], mats["Lc"][:, :ncoil]
        Pidx = mats["P"]
        shp = mats["pmask"].shape
        # initial current: uniform inside the target ellipse
        Rp, Zp = mats["Rp"], mats["Zp"]
        w = (((Rp - target["R0"]) / target["a"]) ** 2 + (Zp / (target["kappa"] * target["a"])) ** 2 < 0.8).astype(float)
        w /= w.sum()
        Ic = np.zeros(ncoil)
        Ic[i_oh] = I_oh
        axis = np.array([target["R0"], 0.0])
        scale = 1e5                      # unknowns in units of 100 kAt
        A = (Gc[1:, shaping] - Gc[:1, shaping]) * scale
        if lsn:
            # X-point rows: psi(x) = psi(p_0) and B_R = B_Z = 0 at x. Field rows are scaled by 2 pi R_x * (a/2) so
            # that a residual of 1 Wb in flux and the flux change of that field across a/2 weigh the same.
            Xp, Xc = mats["Xp"], mats["Xc"][:, :ncoil]
            fs = 2 * np.pi * xpt[0] * 0.5 * target["a"]
            XA = x_weight * np.vstack([Xc - Gc[:1], fs * mats["xBR_c"][:, :ncoil], fs * mats["xBZ_c"][:, :ncoil]])
            XP = x_weight * np.vstack([Xp - Gp[:1], fs * mats["xBR_p"], fs * mats["xBZ_p"]])
            A = np.vstack([A, XA[:, shaping] * scale])
        Areg = np.vstack([A, np.sqrt(gamma) * np.eye(len(shaping))])
        hist = []
        for _ in range(n_iter):
            J = Ip * w
            rhs = -((Gp[1:] - Gp[:1]) @ J) - (Gc[1:, i_oh] - Gc[0, i_oh]) * I_oh
            if lsn:
                rhs = np.concatenate([rhs, -(XP @ J) - XA[:, i_oh] * I_oh])
            sol, *_ = np.linalg.lstsq(Areg, np.concatenate([rhs, np.zeros(len(shaping))]), rcond=None)
            Ic[shaping] = sol * scale
            psi = M_gp @ J + M_gc @ Ic
            psi_l = Lp @ J + Lc @ Ic
            bd = core.boundary(jnp.asarray(psi.reshape(shp)), jnp.asarray(psi_l), jnp.asarray(axis), st)
            psiN, inside = core.plasma_region(jnp.asarray(psi[Pidx]), bd, st)
            s = np.asarray(core.shape_fn(psiN, inside, st, prof))
            w_new = s / s.sum()
            res = np.abs(w_new - w).sum()
            w = (1 - relax) * w + relax * w_new
            axis = np.array([float(bd["ra"]), float(bd["za"])])
            hist.append(res)
        J = Ip * w
        psi = M_gp @ J + M_gc @ Ic
        psi_l = Lp @ J + Lc @ Ic
        bd = core.boundary(jnp.asarray(psi.reshape(shp)), jnp.asarray(psi_l), jnp.asarray(axis), st)
        bd = jax.tree.map(np.asarray, bd)
    I = np.zeros(mats["nC"])
    I[:ncoil] = Ic
    Psi = float(w @ psi[Pidx])
    return dict(mats=mats, target=target, profile=profile, target_pts=pts, I=I, w=w, Ip=Ip, Psi=Psi,
                axis=np.array([bd["ra"], bd["za"]]), psi=psi.reshape(shp), bd=bd, residual=float(hist[-1]))

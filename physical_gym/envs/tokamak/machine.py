# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Machine geometry (a TCV-class compact, highly shapeable tokamak) and precomputed inductance matrices.

The coordinates below are a self-designed layout in the style of a compact shaping tokamak
(inner and outer shaping coil columns, a series central solenoid, a rectangular conducting
vessel, an in-vessel fast vertical-control coil pair). They are NOT the coordinates of any real
device; class-level numbers (R0, a, B0, Ip range) come from published TCV descriptions
(docs/envs/tokamak.md, Sources). Everything in this file is numpy float64 and runs once per configuration.

Circuit variables are ampere-turns (I_hat = N I) and volts per turn (v_hat = V/N), so the
circuit equation of every coil reads v_hat = R_hat I_hat + d(Lambda)/dt with Lambda the flux
linked per turn, and R_hat = R/N^2 = rho 2 pi R_c / (f A). Turn counts only enter the supply limits.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .green import field_from_rects, flux_from_rects, mutual_rects

RHO_CU = 1.72e-8     # ohm m, copper at 20 C
RHO_SS = 7.4e-7      # ohm m, austenitic stainless steel 316 at 20 C


@dataclass(frozen=True)
class Coil:
    name: str
    rects: tuple            # ((R, Z, w, h, weight), ...) weight = turns-fraction sign in series
    turns: int
    fill: float = 0.6       # copper fill factor of the winding pack
    i_max_a: float = 7.5e3  # supply current limit per turn (A)
    v_max_v: float = 1.4e3  # supply voltage limit (V)


def _shaping_coils():
    coils = []
    zs = (0.085, 0.255, 0.425, 0.595)
    # inner column E1..E8 (top to bottom)
    for k, z in enumerate((zs[3], zs[2], zs[1], zs[0], -zs[0], -zs[1], -zs[2], -zs[3])):
        coils.append(Coil(f"E{k + 1}", ((0.555, z, 0.05, 0.16, 1.0),), turns=34))
    # outer column F1..F8 (top to bottom)
    fpos = ((1.10, 0.88), (1.24, 0.60), (1.28, 0.33), (1.28, 0.11),
            (1.28, -0.11), (1.28, -0.33), (1.24, -0.60), (1.10, -0.88))
    for k, (r, z) in enumerate(fpos):
        coils.append(Coil(f"F{k + 1}", ((r, z, 0.07, 0.12, 1.0),), turns=38))
    return coils


def _oh_coil():
    zc = np.linspace(-0.665, 0.665, 8)
    return Coil("OH", tuple((0.44, float(z), 0.08, 0.18, 1.0) for z in zc), turns=143,
                i_max_a=31e3 / 143 * 7.0, v_max_v=2.0e3)


def _g_coil():
    # fast vertical-stabilisation pair inside the vessel behind the limiter chamfers, anti-series
    # (up-down antisymmetric field); kept a few cm away from the magnetic probes
    return Coil("G", ((1.13, 0.72, 0.02, 0.03, 1.0), (1.13, -0.72, 0.02, 0.03, -1.0)),
                turns=2, fill=0.8, i_max_a=2.0e3, v_max_v=0.6e3)


@dataclass(frozen=True)
class Machine:
    coils: tuple = field(default_factory=lambda: tuple([_oh_coil()] + _shaping_coils() + [_g_coil()]))
    vessel_box: tuple = (0.60, 1.18, -0.79, 0.79)   # R_in, R_out, Z_bot, Z_top of the wall mid-surface
    vessel_t: float = 0.015                         # wall thickness (m)
    vessel_seg: float = 0.07                        # target segment length (m)
    limiter_box: tuple = (0.625, 1.125, -0.755, 0.755)
    limiter_chamfer: float = 0.10
    grid_nr: int = 33
    grid_nz: int = 65
    n_probe: int = 38
    R0: float = 0.88
    B0: float = 1.43

    # ---- geometry helpers -------------------------------------------------------------------
    def limiter_polygon(self):
        r0, r1, z0, z1 = self.limiter_box
        c = self.limiter_chamfer
        return np.array([(r0, z0 + c), (r0, z1 - c), (r0 + c, z1), (r1 - c, z1), (r1, z1 - c),
                         (r1, z0 + c), (r1 - c, z0), (r0 + c, z0)])

    def limiter_points(self, spacing=0.01):
        poly = self.limiter_polygon()
        pts = []
        for a, b in zip(poly, np.roll(poly, -1, 0)):
            n = max(int(np.ceil(np.linalg.norm(b - a) / spacing)), 1)
            t = np.arange(n) / n
            pts.append(a[None] + t[:, None] * (b - a)[None])
        return np.concatenate(pts)

    def grid(self):
        r0, r1, z0, z1 = self.limiter_box
        R = np.linspace(r0, r1, self.grid_nr)
        Z = np.linspace(z0, z1, self.grid_nz)
        return R, Z

    def vessel_rects(self):
        r0, r1, z0, z1 = self.vessel_box
        t, s = self.vessel_t, self.vessel_seg
        rects = []
        for zz in (z0, z1):  # floor and roof
            n = int(np.ceil((r1 - r0) / s))
            e = np.linspace(r0, r1, n + 1)
            for a, b in zip(e[:-1], e[1:]):
                rects.append((0.5 * (a + b), zz, b - a, t))
        for rr in (r0, r1):  # inner and outer walls
            n = int(np.ceil((z1 - z0) / s))
            e = np.linspace(z0, z1, n + 1)
            for a, b in zip(e[:-1], e[1:]):
                rects.append((rr, 0.5 * (a + b), t, b - a))
        rects = np.array(rects)
        # resistance of each toroidal band: rho 2 pi R / (cross-section)
        res = RHO_SS * 2 * np.pi * rects[:, 0] / (rects[:, 2] * rects[:, 3])
        return rects, res

    def probes(self):
        """Tangential B_p probes and flux loops on a contour 1.5 cm inside the vessel wall."""
        r0, r1, z0, z1 = self.vessel_box
        d = 0.015 + 0.5 * self.vessel_t
        r0, r1, z0, z1 = r0 + d, r1 - d, z0 + d, z1 - d
        per = 2 * ((r1 - r0) + (z1 - z0))
        s = (np.arange(self.n_probe) + 0.5) / self.n_probe * per
        pts, tang = [], []
        edges = [((r0, z0), (r1, z0)), ((r1, z0), (r1, z1)), ((r1, z1), (r0, z1)), ((r0, z1), (r0, z0))]
        lens = [np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in edges]
        cum = np.concatenate([[0], np.cumsum(lens)])
        for si in s:
            k = int(np.searchsorted(cum, si, side="right") - 1)
            a, b = np.array(edges[k][0]), np.array(edges[k][1])
            u = (b - a) / lens[k]
            pts.append(a + (si - cum[k]) * u)
            tang.append(u)  # counter-clockwise in the (R, Z) plane
        return np.array(pts), np.array(tang)


def point_in_polygon(px, pz, poly):
    inside = np.zeros(np.shape(px), bool)
    x0, z0 = poly[-1]
    for x1, z1 in poly:
        cond = ((z1 > pz) != (z0 > pz)) & (px < (x0 - x1) * (pz - z1) / (z0 - z1 + 1e-300) + x1)
        inside ^= cond
        x0, z0 = x1, z1
    return inside


def build(machine: Machine = Machine(), dt: float = 1e-4, gap_points=None, x_point=None):
    """All matrices needed at run time (numpy float64). Shapes: N grid nodes, P plasma nodes,
    C circuits (coils first, then vessel bands), L limiter points, M probes."""
    m = machine
    Rg, Zg = m.grid()
    dR, dZ = Rg[1] - Rg[0], Zg[1] - Zg[0]
    RR, ZZ = np.meshgrid(Rg, Zg)                       # (NZ, NR)
    cells = {"R": RR.ravel(), "Z": ZZ.ravel(), "w": np.full(RR.size, dR), "h": np.full(RR.size, dZ)}
    poly = m.limiter_polygon()
    # a node may carry plasma current if its centre lies inside the limiter by half a cell
    inner = point_in_polygon(RR.ravel(), ZZ.ravel(), poly)
    shrink = np.array([point_in_polygon(RR.ravel() + sr * 0.5 * dR, ZZ.ravel() + sz * 0.5 * dZ, poly)
                       for sr in (-1, 1) for sz in (-1, 1)]).all(0)
    pmask = inner & shrink
    P = np.nonzero(pmask)[0]
    pcells = {k: v[P] for k, v in cells.items()}

    # conductors: coil rectangles and vessel bands as filaments; W maps filaments -> circuits
    fil, Wrows = [], []
    for c in m.coils:
        row = []
        for (r, z, w, h, wt) in c.rects:
            fil.append((r, z, w, h))
            row.append((len(fil) - 1, wt))
        Wrows.append(row)
    vrect, vres = m.vessel_rects()
    for k, (r, z, w, h) in enumerate(vrect):
        fil.append((r, z, w, h))
        Wrows.append([(len(fil) - 1, 1.0)])
    fil = np.array(fil)
    nC, nF = len(Wrows), len(fil)
    W = np.zeros((nC, nF))
    for i, row in enumerate(Wrows):
        for j, wt in row:
            W[i, j] = wt
    F = {"R": fil[:, 0], "Z": fil[:, 1], "w": fil[:, 2], "h": fil[:, 3]}
    ncoil = len(m.coils)
    Rhat = np.zeros(nC)
    for i, c in enumerate(m.coils):
        Rhat[i] = sum(RHO_CU * 2 * np.pi * r / (c.fill * w * h) for (r, z, w, h, wt) in c.rects)
    Rhat[ncoil:] = vres

    M_ff = mutual_rects(F, F, same=True)
    M_cc = W @ M_ff @ W.T
    M_fg = mutual_rects(F, cells)
    M_cg = W @ M_fg                                     # (C, N) flux at circuits per amp in node cell
    M_pp = mutual_rects(pcells, pcells, same=True)
    M_gg_P = np.empty((RR.size, len(P)))                # (N, P)
    M_gg_P[P] = M_pp
    M_gg_P[~pmask] = mutual_rects({k: v[~pmask] for k, v in cells.items()}, pcells)
    M_cp = M_cg[:, P]

    # limiter points, probes, flux loops, gap control points: direct Green's functions
    lim = m.limiter_points()
    ppos, ptan = m.probes()
    def obs_mats(R, Z):
        Fp = flux_from_rects(pcells, R, Z)                # (k, P)
        Ff = flux_from_rects(F, R, Z) @ W.T                # (k, C)
        return Fp, Ff
    Lp, Lc = obs_mats(lim[:, 0], lim[:, 1])
    FLp, FLc = obs_mats(ppos[:, 0], ppos[:, 1])
    BRp, BZp = field_from_rects(pcells, ppos[:, 0], ppos[:, 1])
    BRf, BZf = field_from_rects(F, ppos[:, 0], ppos[:, 1])
    Bt_p = BRp * ptan[:, :1] + BZp * ptan[:, 1:]
    Bt_c = (BRf * ptan[:, :1] + BZf * ptan[:, 1:]) @ W.T

    M_gc = M_cg.T
    out = dict(
        R=Rg, Z=Zg, dR=dR, dZ=dZ, P=P, pmask=pmask.reshape(RR.shape), Rp=pcells["R"], Zp=pcells["Z"],
        ncoil=ncoil, nC=nC, Rhat=Rhat, M_cc=M_cc, M_cp=M_cp, M_gc=M_gc, M_gp=M_gg_P, M_pp=M_pp,
        lim=lim, Lp=Lp, Lc=Lc, probe_pos=ppos, probe_tan=ptan,
        Bt_p=Bt_p, Bt_c=Bt_c, FLp=FLp, FLc=FLc, dt=dt, vessel=vrect, fil=fil, W=W,
        coil_names=[c.name for c in m.coils],
        i_max=np.array([c.i_max_a * c.turns for c in m.coils]),
        v_max=np.array([c.v_max_v / c.turns for c in m.coils]),
        R0=m.R0, B0=m.B0,
    )
    out.update(time_matrices(out, dt, Rhat))
    if gap_points is not None:
        gp = np.asarray(gap_points)
        out["gap_pts"] = gp
        out["Gp"], out["Gc"] = obs_mats(gp[:, 0], gp[:, 1])
        bRp, bZp = field_from_rects(pcells, gp[:, 0], gp[:, 1])
        bRf, bZf = field_from_rects(F, gp[:, 0], gp[:, 1])
        out["gBR_p"], out["gBZ_p"], out["gBR_c"], out["gBZ_c"] = bRp, bZp, bRf @ W.T, bZf @ W.T
    if x_point is not None:
        xp = np.asarray(x_point, float).reshape(1, 2)
        out["x_pt"] = xp[0]
        out["Xp"], out["Xc"] = obs_mats(xp[:, 0], xp[:, 1])
        bRp, bZp = field_from_rects(pcells, xp[:, 0], xp[:, 1])
        bRf, bZf = field_from_rects(F, xp[:, 0], xp[:, 1])
        out["xBR_p"], out["xBZ_p"], out["xBR_c"], out["xBZ_c"] = bRp, bZp, bRf @ W.T, bZf @ W.T
    return out


def time_matrices(mats, dt, Rhat):
    """Implicit-Euler elimination of the circuits (core.py docstring): A = M_cc + dt R_hat."""
    A = mats["M_cc"] + dt * np.diag(Rhat)
    Ainv = np.linalg.inv(A)
    return dict(Ainv=Ainv, K=mats["M_gp"] - mats["M_gc"] @ Ainv @ mats["M_cp"], H=mats["M_gc"] @ Ainv,
                K_l=mats["Lp"] - mats["Lc"] @ Ainv @ mats["M_cp"], H_l=mats["Lc"] @ Ainv, dt=dt, Rhat=Rhat)

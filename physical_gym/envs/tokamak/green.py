# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Axisymmetric magnetostatics of toroidal current filaments (numpy, float64, offline precompute).

All fluxes are total poloidal flux in Wb through the circle of radius R at height Z
(Phi = 2*pi*psi_per_radian), so a Green's function value is directly a mutual inductance in H.

Equations:
  G1  mutual inductance of two coaxial circles (Maxwell):
      M = mu0 sqrt(aR) [ (2/k - k) K(k^2) - (2/k) E(k^2) ],  k^2 = 4aR / ((a+R)^2 + dz^2)
  G2  field of a circular loop (closed form with K, E), consistent with B_R = -(1/2piR) dPhi/dZ,
      B_Z = (1/2piR) dPhi/dR
  G3  self inductance of a thin ring of rectangular section via the geometric mean distance:
      L = mu0 R (ln(8R/g) - 2),  g = 0.2235 (w + h)   (Grover)
  G4  current in a rectangle is uniform; mutual inductances between rectangles are averaged over
      Gauss points of both (piecewise-constant Galerkin, symmetric positive definite).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ellipe, ellipk

MU0 = 4e-7 * np.pi


def flux_filament(Rs, Zs, R, Z):
    """Flux (Wb) through circle (R, Z) per ampere in a filament at (Rs, Zs). Broadcasts."""
    Rs, Zs, R, Z = np.broadcast_arrays(*(np.asarray(x, np.float64) for x in (Rs, Zs, R, Z)))
    dz = Z - Zs
    k2 = 4.0 * Rs * R / ((Rs + R) ** 2 + dz**2)
    k2 = np.clip(k2, 1e-300, 1.0 - 1e-15)
    k = np.sqrt(k2)
    return MU0 * np.sqrt(Rs * R) * ((2.0 / k - k) * ellipk(k2) - (2.0 / k) * ellipe(k2))


def field_filament(Rs, Zs, R, Z):
    """(B_R, B_Z) in T at (R, Z) per ampere in a filament at (Rs, Zs)."""
    Rs, Zs, R, Z = np.broadcast_arrays(*(np.asarray(x, np.float64) for x in (Rs, Zs, R, Z)))
    dz = Z - Zs
    a2 = (Rs - R) ** 2 + dz**2
    b2 = (Rs + R) ** 2 + dz**2
    b = np.sqrt(b2)
    k2 = np.clip(1.0 - a2 / b2, 0.0, 1.0 - 1e-15)
    K, E = ellipk(k2), ellipe(k2)
    c = MU0 / np.pi
    BR = c * dz / (2.0 * a2 * b * R) * ((Rs**2 + R**2 + dz**2) * E - a2 * K)
    BZ = c / (2.0 * a2 * b) * ((Rs**2 - R**2 - dz**2) * E + a2 * K)
    return BR, BZ


def self_inductance_rect(R, w, h):
    """Self inductance (H) of a thin ring of radius R with a w x h rectangular section (G3)."""
    g = 0.2235 * (np.asarray(w) + np.asarray(h))
    return MU0 * np.asarray(R) * (np.log(8.0 * np.asarray(R) / g) - 2.0)


def _gauss(n):
    x, wt = np.polynomial.legendre.leggauss(n)
    return 0.5 * x, 0.5 * wt  # nodes on [-1/2, 1/2], weights sum to 1


def _rect_points(R, Z, w, h, n):
    """Gauss points (P, n*n) and weights for P rectangles."""
    x, wt = _gauss(n)
    dR = np.add.outer(np.zeros_like(x), x).T.ravel()  # (n*n,) R offsets
    dZ = np.add.outer(x, np.zeros_like(x)).T.ravel()
    ww = np.outer(wt, wt).ravel()
    R = np.asarray(R, np.float64)[:, None]
    Z = np.asarray(Z, np.float64)[:, None]
    return R + np.asarray(w)[..., None] * dR, Z + np.asarray(h)[..., None] * dZ, np.broadcast_to(ww, (R.shape[0], ww.size))


def mutual_rects(A, B, same=False, n_far=2, n_near=4, near_factor=4.0, chunk=256):
    """Mutual inductance matrix (len(A) x len(B)) between uniform-current rectangles (G4).

    A, B: dicts with arrays R, Z, w, h. If `same`, A is B and the diagonal uses G3.
    Pairs whose centre distance is below near_factor * max size use n_near^2 Gauss points per
    rectangle, the rest n_far^2.
    """
    nA, nB = len(A["R"]), len(B["R"])
    out = np.empty((nA, nB))
    pa_f = _rect_points(A["R"], A["Z"], A["w"], A["h"], n_far)
    pb_f = _rect_points(B["R"], B["Z"], B["w"], B["h"], n_far)
    pa_n = _rect_points(A["R"], A["Z"], A["w"], A["h"], n_near)
    pb_n = _rect_points(B["R"], B["Z"], B["w"], B["h"], n_near)
    size_a = np.maximum(A["w"], A["h"])
    size_b = np.maximum(B["w"], B["h"])
    for i0 in range(0, nA, chunk):
        sl = slice(i0, min(i0 + chunk, nA))
        Ra, Za, wa = (x[sl] for x in pa_f)
        Rb, Zb, wb = pb_f
        G = flux_filament(Rb[None, :, None, :], Zb[None, :, None, :], Ra[:, None, :, None], Za[:, None, :, None])
        out[sl] = np.einsum("ijpq,ip,jq->ij", G, wa, wb)
        d = np.hypot(A["R"][sl, None] - B["R"][None, :], A["Z"][sl, None] - B["Z"][None, :])
        near = d < near_factor * np.maximum(size_a[sl, None], size_b[None, :])
        ii, jj = np.nonzero(near)
        if ii.size:
            Ra, Za, wa = (x[sl][ii] for x in pa_n)
            Rb, Zb, wb = (x[jj] for x in pb_n)
            Gn = flux_filament(Rb[:, None, :], Zb[:, None, :], Ra[:, :, None], Za[:, :, None])
            out[sl][ii, jj] = np.einsum("kpq,kp,kq->k", Gn, wa, wb)
    if same:
        idx = np.arange(nA)
        out[idx, idx] = self_inductance_rect(A["R"], A["w"], A["h"])
        out = 0.5 * (out + out.T)
    return out


def field_from_rects(B, R, Z, n=2):
    """(B_R, B_Z) at points (R, Z) per ampere in each rectangle of B: two (P x len(B)) arrays."""
    Rb, Zb, wb = _rect_points(B["R"], B["Z"], B["w"], B["h"], n)
    BR, BZ = field_filament(Rb[None], Zb[None], np.asarray(R)[:, None, None], np.asarray(Z)[:, None, None])
    return (BR * wb[None]).sum(-1), (BZ * wb[None]).sum(-1)


def flux_from_rects(B, R, Z, n=2):
    """Flux at points (R, Z) per ampere in each rectangle of B (P x len(B))."""
    Rb, Zb, wb = _rect_points(B["R"], B["Z"], B["w"], B["h"], n)
    G = flux_filament(Rb[None], Zb[None], np.asarray(R)[:, None, None], np.asarray(Z)[:, None, None])
    return (G * wb[None]).sum(-1)

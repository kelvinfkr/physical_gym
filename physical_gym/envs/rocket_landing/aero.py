# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Aerodynamic coefficients of the booster flying engines-first, and of the lattice (grid) fins.

Form of the body normal force: slender-body potential term plus viscous cross-flow term,
    C_N = sin(2 a) cos(a/2) + eta C_dc (A_p / A) sin^2(a)
(Allen & Perkins, NACA Report 1048, 1951; Jorgensen, NASA TR R-474, 1977).  The axial-force table is that of a
flat-faced cylinder in axial flow and the grid-fin slope table reproduces only the documented qualitative trend
(transonic loss from cell choking, Washington & Miller, AIAA 93-0035).  All tabulated numbers are chosen, without a source,
and each episode multiplies them by hidden factors.
"""
from __future__ import annotations

_M_CA = (0.0, 0.6, 0.8, 0.95, 1.1, 1.3, 1.6, 2.0, 3.0, 5.0)
_CA = (0.86, 0.88, 0.95, 1.10, 1.38, 1.46, 1.50, 1.53, 1.57, 1.60)
_M_FIN = (0.0, 0.6, 0.8, 0.92, 1.05, 1.3, 1.6, 2.2, 3.0, 5.0)
_CNA_FIN = (3.2, 3.3, 3.0, 2.3, 2.0, 2.5, 3.0, 2.7, 2.3, 1.8)
CDC = 1.2            # cross-flow drag coefficient of a circular cylinder (subcritical)
ETA_SUB = 0.71       # finite-length factor for L/D about 13 in subsonic cross-flow
DCA_LEGS = 0.55      # axial-force increment with the four legs deployed
FIN_SAT = 0.40       # rad, soft saturation of the lattice normal force


def interp(x, xs, ys):
    """Linear interpolation of floats, constant beyond the ends."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    return ys[lo] + (ys[hi] - ys[lo]) * (x - xs[lo]) / (xs[hi] - xs[lo])


def ca_body(mach: float, legs: float = 0.0) -> float:
    """Axial-force coefficient of the body."""
    return interp(mach, _M_CA, _CA) + DCA_LEGS * legs

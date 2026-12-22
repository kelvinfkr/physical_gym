# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Reconstructors: matrices that turn slopes into commands or wavefronts.

Timing (as in the telemetry): the slopes s(t) of frame t are read, the command c(t) is computed from them and acts on frame t + 1.
Tip-tilt belongs to a separate mirror; every quantity here has the mean slope (tip, tilt) removed, for all controllers alike.
"""
from __future__ import annotations

import numpy as np

from . import optsim as O, tilt as W, turb as T
from .layout import NS

STROKE = 1.0                                  # |command| limit in the units of the telemetry (largest recorded on UT1: 0.81; the limit itself is set by us)
ALL = np.arange(NS)
MT = W.detilt(ALL)                            # tilt removal with every subaperture


# ------------------------------------------------------------------ classical controllers: c = leak c - gain R s   (or POLC)
def modal_reconstructor(im, nmodes):
    """Truncated pseudo-inverse of the (tilt-removed) interaction matrix."""
    U, S, Vt = np.linalg.svd(MT @ im, full_matrices=False)
    return (Vt[:nmodes].T / S[:nmodes]) @ U[:, :nmodes].T


def pupil_basis(shapes):
    """Mirror shapes on the pupil points with piston, tip, tilt removed, (points, 60), and the projector's basis."""
    sel = np.flatnonzero(O.PUPIL.ravel() > 0)
    B = O.detilt_basis()
    F = shapes.reshape(60, -1)[:, sel].T
    return F - B @ (B.T @ F), sel, B


def polc_reconstructor(m, shapes, r0, L0, noise, mu, im=None):
    """Pseudo-open-loop minimum-variance control (Gilles 2005): von Karman wavefront estimate, then least-squares mirror fit."""
    F, sel, B = pupil_basis(shapes)
    S = MT @ T.slope_matrix(m)
    v = np.tile(np.asarray(T.var_modes(m, r0, L0)), 2)
    Ph = T.phase_matrix(m, O.XX.ravel()[sel], O.YY.ravel()[sel])
    Ph = Ph - B @ (B.T @ Ph)
    E = (Ph * v) @ S.T @ np.linalg.inv((S * v) @ S.T + noise * np.eye(2 * NS))
    G = F.T @ F / len(sel)
    return -np.linalg.solve(G + mu * np.trace(G) / 60 * np.eye(60), F.T @ E / len(sel))



# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Removal of tip and tilt, which belong to a separate mirror, from the slopes."""
from __future__ import annotations

import numpy as np

from .layout import NS


def detilt(obs):
    """(2NS, 2NS) operator: subtract the mean x / y slope of the subapertures `obs` from every slope."""
    M = np.eye(2 * NS)
    for a in (0, NS):
        M[np.ix_(range(a, a + NS), a + np.asarray(obs))] -= 1.0 / len(obs)
    return M

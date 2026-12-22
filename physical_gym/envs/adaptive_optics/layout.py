# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Layout of the 68 lenslets. Slopes are stored as [x of 68 subapertures, y of 68 subapertures] in detector pixels."""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = (5, 7, 9, 9, 8, 9, 9, 7, 5)
NS = 68


def grid_index():
    """Row and column of each of the 68 lenslets on the 9 x 9 grid."""
    out = []
    for r, n in enumerate(ROWS):
        cols = [c for c in range(9) if c != 4] if n == 8 else list(range((9 - n) // 2, (9 - n) // 2 + n))
        out += [(r, c) for c in cols]
    return np.array(out)


RC = grid_index()

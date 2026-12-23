# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""One spelling for equal content, the basis of every hash."""
from __future__ import annotations

import json

def canonical(x) -> bytes:
    """One spelling for equal content. Raises ValueError for a number that is not finite and TypeError for anything that JSON does not know."""
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"), ensure_ascii=False).encode()

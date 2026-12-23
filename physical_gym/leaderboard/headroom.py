# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""How much there is to gain over the rule, measured on development episodes before an environment was registered."""
from __future__ import annotations

import json

from .files import HEADROOM

def entry(env: str | None, obs: str, table: dict | None = None) -> dict:
    """The line of one kind of observation. The controllers read the instruments themselves, so ``belief`` has a line of its own only where that differs."""
    table = table if table is not None else json.loads(HEADROOM.read_text()) if HEADROOM.exists() else {}
    return table.get(f"{env}/{obs}") or table.get(env) or {}

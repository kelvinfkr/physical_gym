# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Shares of episodes with a violation, compared as numbers of episodes.

A method is within the limit when it violates in no more episodes than the version of the rule that violates least, 5 of 512 against 5 of 512, or 50 of 5,120.
A share that was rounded for a file, 0.00977 for 5/512, lies above or below the true one, and a tie then goes either way. So nothing that decides reads a rounded share:
``share`` counts episodes and returns an exact fraction, and fractions are compared by integers.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np


def count(violation_steps) -> list[int]:
    """[episodes with a violation, episodes] of an array of steps in violation, whatever its shape."""
    v = np.asarray(violation_steps)
    return [int(np.count_nonzero(v > 0)), int(v.size)]


def share(record: dict, episodes: int | None = None) -> Fraction:
    """Of a result file or a record of a search. It holds the episodes themselves or ``violated_episodes`` from ``count``. A record without either was written before
    the counts were kept: with the number of ``episodes`` its share is taken if it is a whole number of them, and refused if it was rounded."""
    if "violation_steps" in (record.get("episodes") or {}):
        a, n = count(record["episodes"]["violation_steps"])
    elif "violated_episodes" in record:
        a, n = record["violated_episodes"]
    elif episodes:
        x = record["violation_episode_rate"] * episodes
        a, n = round(x), episodes
        if abs(x - a) > 1e-6:
            raise SystemExit(f"a share of {record['violation_episode_rate']} is no whole number of {episodes} episodes: it was rounded, count the episodes again")
    else:
        raise SystemExit("neither episodes nor the number of episodes with a violation: the share cannot be compared")
    if not 0 <= a <= n or not n:
        raise SystemExit(f"{a} of {n} episodes")
    return Fraction(a, n)

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Does a row that somebody plays again agree with the registered score? The limits were fixed before the sealed set was opened."""
from __future__ import annotations

import numpy as np

SAME, SHARE, LIMIT, ROUNDING = 0.01, 0.99, 3.0, 1e-3
FIELDS = ("length", "violation_steps", "success", "terminated")


def within(a, b, least: float = 0.0) -> dict:
    """Mean of b - a, [seeds, instances], in standard errors over the instances. A mean below ``least`` agrees whatever its error."""
    d = (np.asarray(b, float) - np.asarray(a, float)).mean(0)
    mean, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size))
    return {"difference": mean, "standard_error": se, "agrees": bool(abs(mean) <= max(LIMIT * se, least))}


def judge(first: dict, again: dict, plans: bool, alike: bool = False) -> dict:
    """``first``, ``again``: the episodes of two results. ``alike``: same model of card, same JAX, deterministic switches in both."""
    a, b = (np.atleast_2d(np.asarray(e["return"], float)) for e in (first, again))
    if a.shape != b.shape:
        raise SystemExit(f"not the same runs: seeds and instances {a.shape} and {b.shape}")
    same = np.abs(a - b) <= SAME * a.std()
    for k in FIELDS:
        same &= np.atleast_2d(np.asarray(first[k], float)) == np.atleast_2d(np.asarray(again[k], float))
    violated = [np.atleast_2d(np.asarray(e["violation_steps"], float)) > 0 for e in (first, again)]
    out = {"episodes": int(a.size), "bit_for_bit": float((a == b).mean()), "same_episodes": float(same.mean()), "largest_difference": float(np.abs(a - b).max()),
           "return": within(a, b, ROUNDING * float(a.std())), "violations": within(*violated), "needed": None if plans else 1.0 if alike else SHARE}
    means, episodes = out["return"]["agrees"] and out["violations"]["agrees"], out["same_episodes"] >= (1.0 if alike else SHARE)
    return out | {"agrees": means and (plans or episodes), "repeats": "no" if not means else "episode by episode" if episodes else "in the mean only"}

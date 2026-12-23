# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Rows that were trained until the score stopped rising: each with its own number of steps, never ranked."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import identity, protocol as P
from .files import read

VERDICTS = {"flat": "stopped rising", "flat_provisional": "stopped rising, provisional (2 seeds)", "cap": "still rising at the cap"}
NEEDED = ("steps", "steps_of", "verdict", "seeds", "card_hours", "devices", "gain_last_quarter", "threshold", "return_mean_last_quarter", "search_trials", "tried_for_long")


def is_long(r: dict) -> bool:
    return r.get("budget") == "long" or "long" in r


def check(r: dict, f) -> dict:
    """Refuses a file whose numbers would be misread."""
    if missing := [k for k in NEEDED if k not in r.get("long", {})]:
        raise SystemExit(f"{f}: the block 'long' lacks {', '.join(missing)}")
    long = r["long"]
    if long["steps_of"] not in ("plant", "twin") or long["verdict"] not in (*VERDICTS, "running"):
        raise SystemExit(f"{f}: unknown steps_of or verdict")
    if long["seeds"] != len(r["train_seeds"]) or long["verdict"] == "flat" and long["seeds"] < 3:
        raise SystemExit(f"{f}: the seeds do not fit the verdict or the file")
    return r


def load(folders, official: bool, paper: bool = False) -> dict[str, dict]:
    """{env: {(method, obs): result}}, runs that are still going left out. One row per method and observation: a second one would be a second try."""
    from .sealed import expected
    envs: dict = {}
    for f in sorted(f for d in folders for f in Path(d).rglob("*__long*.json") if not official or len(f.relative_to(d).parts) == 2):   # official: skip checks and attempts further down
        r = read(f)
        if "summary" not in r:
            continue                                            # curves, episodes
        r = check({"policy": r.get("algo"), **r}, f)
        if bool(r.get("official")) != official:
            raise SystemExit(f"{f}: {'not an official result' if official else 'an official result does not belong in a development table'}")
        if official and (r["protocol_sha256"] != P.PROTOCOL_SHA256 or r["eval_set_sha256"] != expected(r["env"], paper)):
            raise SystemExit(f"{f}: not a result of the current protocol")
        if r["long"]["verdict"] == "running":
            continue
        if "curves" not in r and (beside := f.with_suffix(".curves.json")).exists():
            d = json.loads(beside.read_text())
            r["curves"] = d.get("curves", d) if isinstance(d, dict) else d
        rows, key = envs.setdefault(r["env"], {}), (r["policy"], r["obs"])
        if key in rows:
            raise SystemExit(f"{f}: a second long run of {key}")
        rows[key] = r
    return envs


def digests(params, n: int) -> list[str]:
    """A hash per seed over the named arrays alone, independent of the training labels and pickle format."""
    import jax
    hashes = [hashlib.sha256() for _ in range(n)]
    leaves = jax.tree_util.tree_leaves_with_path(params)
    if {np.shape(x)[:1] for _, x in leaves} != {(n,)}:
        raise SystemExit("params do not hold as many seeds as registered")
    for path, value in leaves:
        x = np.asarray(value)
        header = identity.canonical([[(type(k).__name__, str(k)) for k in path], str(x.dtype), x.shape[1:]])
        for i, h in enumerate(hashes):
            h.update(header)
            h.update(x[i:i + 1].tobytes())
    return [h.hexdigest() for h in hashes]


def for_page(envs: dict) -> list[dict]:
    """The rows for the web page, beside the ranked cells and never among them."""
    keep = ("steps", "steps_of", "verdict", "learned", "seeds", "card_hours", "devices", "gain_last_quarter", "gain_ci95", "threshold", "return_mean_last_quarter", "search_trials", "tried_for_long",
            "planned_seeds", "remark", "remark_zh")
    return [{"env": e, "method": p, "obs": o, "return": r["summary"]["return"], "violation_episode_rate": r["summary"]["violation_episode_rate"], "ranked": False,
             **{k: r["long"].get(k) for k in keep}, "design_access": r.get("design_access"), "curves": r.get("curves")} for e, rows in envs.items() for (p, o), r in rows.items()]

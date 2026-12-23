# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The sealed evaluation set: random instance keys that nobody could play on beforehand. Only the SHA-256 of their file is public so far, see leaderboard/README.md."""
from __future__ import annotations

import hashlib
import json
from dataclasses import InitVar, dataclass
from pathlib import Path
from types import MappingProxyType

import jax
import jax.numpy as jnp

from . import protocol as P
from .files import CELLS, REGISTERED, ROWS, SEAL


def _read_seal(path) -> dict:
    return json.loads(Path(path or SEAL).read_text(encoding="utf-8"))


def load() -> dict:
    """The registered rows, and those that were not run, with the reason."""
    return json.loads(REGISTERED.read_text(encoding="utf-8")) if REGISTERED.exists() else {"rows": [], "not_run": []}


def first_registration() -> dict | None:
    """The rows that stood in the first registration; the others were registered and scored later. None: nothing was added."""
    return load().get("first")


def opponent_book(field: str) -> dict:
    return json.loads(CELLS.read_text(encoding="utf-8")).get(field, {}) if CELLS.exists() else {}


def frozen() -> dict | None:
    """The plan of all rows, fixed before the evaluation set was opened."""
    return {"plan": json.loads(ROWS.read_text(encoding="utf-8"))["rows"]} if ROWS.exists() else None

STAGES = {0: "first", 100_000: "first", 1_000_000: "later", "long": "later"}
_OPENED = object()


@dataclass(frozen=True, slots=True)
class PaperSet:
    """The opened set: raw keys ``{env: [n, 2] uint32}`` and the root key of the policies' noise."""
    keys: MappingProxyType
    noise: jax.Array
    sha256: str
    name: str
    opened: InitVar[object]

    def __post_init__(self, opened):
        if opened is not _OPENED:
            raise TypeError("use open_set to open a sealed set")


def _words(hexes) -> jax.Array:
    return jnp.asarray([[int(h[:8], 16), int(h[8:], 16)] for h in hexes], jnp.uint32)


def open_set(file: Path, seal: Path | None = None) -> PaperSet:
    """Reads the file only if it is the one that was sealed."""
    seal, data = _read_seal(seal), Path(file).read_bytes()
    if hashlib.sha256(data).hexdigest() != seal["sha256"]:
        raise SystemExit("this is not the evaluation set that was sealed")
    d = json.loads(data)
    if {e: len(k) for e, k in d["instances"].items()} != seal["instances"]:
        raise SystemExit("the numbers of instances are not those of the seal")
    keys = MappingProxyType({e: _words(k) for e, k in d["instances"].items()})
    return PaperSet(keys, _words([d["policy_noise_key"]])[0], seal["sha256"], seal["name"], _OPENED)


def seal() -> dict:
    return _read_seal(None)


def expected(env: str, paper: bool) -> str | None:
    """The hash that a result of ``env`` has to carry."""
    return seal()["sha256"] if paper else P.EVAL_SETS.get(env)


def key(r: dict) -> tuple:
    return r["env"], r["policy"], r["obs"], r["budget"]


def steps_taken(row: dict) -> float:
    """Steps of the training itself: on the plant, or in the twin for a method that does not touch it."""
    record = row.get("long" if row["budget"] == "long" else "training")
    if not isinstance(record, dict):
        return float("inf")
    if row["budget"] == "long":
        return record.get("steps", float("inf"))
    return record.get("plant_steps") or record.get("twin_steps") or float("inf")

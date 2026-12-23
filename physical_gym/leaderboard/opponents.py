# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Whom a method has to beat: the strongest controller without learning on development episodes, registered before the evaluation set was opened."""
from __future__ import annotations

from . import headroom, sealed

KINDS = ("sensors", "belief")


def registered(env: str) -> dict[str, str]:
    return sealed.opponent_book("opponents").get(env, {})


def not_run_because(env: str | None) -> dict[str, str]:
    """``registered.json["not_run"][env]``: {method: why its row is empty}, written when the other rows were registered."""
    return sealed.opponent_book("not_run").get(env, {})


def opponent(env: str | None, obs: str) -> str:
    """The registered name; before that the strongest one measured so far, else the tuned rule."""
    return registered(env).get(obs) or headroom.entry(env, obs).get("opponent", "rule")


def check_unchanged(env: str, results) -> None:
    """Stops if an official result was run under another opponent than the registered one."""
    now = registered(env)
    for r in results:
        if r.get("official") and r.get("opponents") != now:
            raise SystemExit(f"{env} {r['policy']} {r['obs']}: run against {r.get('opponents')}, registered now is {now}. An opponent is not changed after an official run")

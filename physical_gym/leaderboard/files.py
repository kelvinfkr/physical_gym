# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Where the files of the evaluation are, and how a result is read."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

_BESIDE = Path(__file__).resolve().parents[2] / "leaderboard"
DATA = Path(os.environ.get("PHYSICAL_GYM_LEADERBOARD") or (_BESIDE if _BESIDE.is_dir() else "leaderboard"))
"""Folder ``leaderboard`` of the repository. It is not part of an installed package."""
RESULTS, SEAL, REGISTERED = DATA / "results", DATA / "evaluation_set.json", DATA / "registered_rows.json"
ROWS, CELLS, HEADROOM = DATA / "planned_rows.json", DATA / "opponents.json", DATA / "headroom.json"
METRICS: dict = {'battery-fastcharge-v1': {'charging_time': ('length', 0.06666666666666667, 'min', 'Charging time, 22 min if the target is missed'), 'plating_time': ('plating_margin', 0.06666666666666667, 'min', 'Time with the graphite potential below 0 V')}}
"""Physical quantities reported beside the return: {environment: {name: (source, factor, unit, label)}}. The source is the length of the episode or a limit."""


BUILT_ON = {**dict.fromkeys(("residual", "twin_residual", "ppo_on_rule", "ppo_recurrent_on_rule", "sac_on_rule", "shac_on_rule", "shac_on_rule_20m", "mbpo_on_rule", "tdmpc2_on_rule", "dreamer_on_rule", "pets_on_rule",
                             "ppo_dr_on_rule", "ppo_dr_on_rule_20m", "cem_on_rule", "mppi_on_rule"), "rule"),
            "cem_on_twin_rule": "twin_rule", "mppi_on_twin_rule": "twin_rule",
            **dict.fromkeys(("residual_on_rule_over_cap", "ppo_on_rule_over_cap", "sac_on_rule_over_cap"), "rule_over_cap"),
            **dict.fromkeys(("residual_on_twin_mpc", "ppo_on_twin_mpc", "sac_on_twin_mpc", "shac_on_twin_mpc", "shac_on_twin_mpc_20m"), "twin_mpc"),
            **dict.fromkeys(("residual_on_lqg", "ppo_on_lqg", "ppo_recurrent_on_lqg", "sac_on_lqg", "shac_on_lqg", "shac_on_lqg_20m", "cem_on_lqg", "mppi_on_lqg", "mppi_on_lqg_in_pinn"), "lqg"), "mppi_on_rule_in_pinn": "rule", "mppi_on_twin_rule_in_pinn": "twin_rule"}      # method -> the baseline it corrects


def result_path(out: Path, env: str, policy: str, budget: int, obs: str) -> Path:
    return out / env / (f"{policy}__{obs}.json" if budget == 0 else f"{policy}__{obs}__{budget}.json")


def changed_reward(config: dict) -> bool:
    """Is the reward seen in training with these settings another one than the reward that is scored?"""
    return bool(config.get("price", 0.0)) or config.get("shaping", "none") != "none" or bool(config.get("reward_shift", 0.0))


def read(path: Path) -> dict:
    """A result with its episodes: ``<name>.json`` and the lists ``[training seed][instance]`` from ``<name>.npz`` beside it."""
    r, beside = json.loads(Path(path).read_text(encoding="utf-8")), Path(path).with_suffix(".npz")
    if "episodes" not in r and beside.exists():
        with np.load(beside) as z:
            x = {k: np.round(z[k].astype(float), 6).tolist() for k in z.files}
        r["episodes"] = {k: v for k, v in x.items() if "/" not in k}
        r["episodes"]["violation_steps_by_kind"] = {k.partition("/")[2]: v for k, v in x.items() if k.startswith("kind/")}
    return r


def write(path: Path, result: dict) -> None:
    """The counterpart of ``read``."""
    r = dict(result)
    e = dict(r.pop("episodes"))
    kinds = e.pop("violation_steps_by_kind", {})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **{k: np.asarray(v) for k, v in e.items()}, **{f"kind/{k}": np.asarray(v) for k, v in kinds.items()})
    path.write_text(json.dumps(r, allow_nan=False) + "\n", encoding="utf-8")

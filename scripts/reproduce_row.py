# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Train one row of the leaderboard once, with the settings of the table, and compare it with our training seeds.

    python scripts/reproduce_row.py --env adaptive-optics-v1 --row ppo_on_rule [--seed 0] [--episodes 512]

The evaluation instances of the leaderboard are left alone: the policy is scored on fresh episodes. So that easy and hard episodes do not
matter, the number to compare is the difference to a controller without learning (the one the table refers to) on the same episodes.
The script says whether this difference lies inside the range of our training seeds, and if not, whether the error of the two means explains it.
"""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

import physical_gym as pg

BOARD = Path(__file__).resolve().parents[1] / "leaderboard"


def published(d: dict, env: str, row: str, obs: str) -> tuple[np.ndarray, str, float]:
    """(difference to the reference per training seed, name of the reference, standard error of the published difference)"""
    cells = {(c["method"], c["obs"]): c for c in d["cells"] if c["env"] == env and c["budget"] == d["main_budget"] and c["status"] == "run"}
    against = next(c["baseline"]["method"] for c in d["comparisons"] if c["env"] == env and c["budget"] == d["main_budget"])
    c, ref = cells[row, obs], cells[against, "sensors"]
    lo, hi = (c.get("minus_baseline") or {"ci": [0.0, 0.0]})["ci"]
    return np.array([s["return"] for s in c["per_seed"]]) - ref["return"]["mean"], against, (hi - lo) / 3.92


def compare(paired: np.ndarray, ours: np.ndarray, error: float) -> dict:
    """Where the mean of the paired differences lies among the training seeds of the table."""
    mean, own = float(paired.mean()), float(paired.std(ddof=1) / np.sqrt(len(paired)))
    lo, hi, slack = float(ours.min()), float(ours.max()), 2 * float(np.hypot(own, error))
    return {"difference": mean, "standard_error": own, "table_seeds": [lo, hi], "inside_range": lo <= mean <= hi, "agrees": lo - slack <= mean <= hi + slack}


def main(argv=None) -> dict:
    """Command line: train, score and compare one row."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if not (BOARD / "settings.json").exists():
        raise SystemExit("there are no official results yet, so there is no row to compare with")
    settings = json.loads((BOARD / "settings.json").read_text(encoding="utf-8"))
    ap.add_argument("--env", choices=sorted(settings), required=True)
    ap.add_argument("--row", required=True, help="a name of settings.json; `name@belief` is the policy on the reconstructed state")
    ap.add_argument("--seed", type=int, default=0, help="training seed")
    ap.add_argument("--episodes", type=int, default=512)
    ap.add_argument("--episode-seed", type=int, default=1000)
    ap.add_argument("--json", type=Path, help="also write the result to this file")
    a = ap.parse_args(argv)
    if a.row not in settings[a.env]:
        ap.error(f"--row must be one of {', '.join(settings[a.env])}")
    jax.config.update("jax_default_matmul_precision", "float32")              # as for the table: GPUs shorten matrix products by default
    s, log = settings[a.env][a.row], {}
    if "baseline" in s:
        print(f'pg.baselines("{a.env}")["{s["baseline"]}"]', flush=True)
        policy, obs = pg.baselines(a.env)[s["baseline"]], None
    else:
        call = {k: s[k] for k in ("steps", "obs", "on", "scale", "stack", "reward_shift") if k in s} | s["config"]
        call, obs = {k: tuple(v) if isinstance(v, list) else v for k, v in call.items()}, s.get("obs")
        print(f'pg.learn("{a.env}", "{s["algo"]}", seed={a.seed}, ' + ", ".join(f"{k}={v!r}" for k, v in call.items()) + ")", flush=True)
        policy, log = pg.learn(a.env, s["algo"], seed=a.seed, **call)
    ours, against, error = published(json.loads((BOARD / "LEADERBOARD.json").read_text(encoding="utf-8")), a.env, a.row.split("@")[0], obs or "sensors")
    score = lambda p, o=None: pg.evaluate(a.env, p, seed=a.episode_seed, episodes=a.episodes, obs=o)["returns"]
    r = compare(score(policy, obs) - score(pg.baselines(a.env)[against]), ours, error)
    out = {"env": a.env, "row": a.row, "seed": a.seed, "episodes": a.episodes, "minus": against, **r,
           **{k: log[k] for k in ("plant_steps", "twin_steps", "wall_time_s") if k in log}}
    verdict = "inside their range" if r["inside_range"] else "outside their range, by no more than the error of the means" if r["agrees"] else "OUTSIDE their range"
    print(f"return minus {against}: {r['difference']:.4g}, standard error {r['standard_error']:.2g}; our {len(ours)} runs: {ours.min():.4g} to {ours.max():.4g}: {verdict}")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    main()

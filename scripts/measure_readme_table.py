# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The table in the README: every policy on the same 256 plant episodes, learned policies with five training seeds.
Writes docs/envs/toy_tank/readme_table.json. About ten minutes on a CPU."""
import json
from pathlib import Path

import jax

import physical_gym as pg

ENV, SEEDS = "toy-tank-v1", range(10, 15)
LEARNERS = {"ppo": 500_000, "shac": 1_000_000}


def score(policy):
    """Return, worst 5 % and overflow rate over 256 episodes."""
    s = pg.evaluate(ENV, policy, seed=1000, episodes=256)
    return {"return": round(s["return_mean"], 3), "worst_5pct": round(s["worst_5pct"], 2), "overflow": round(s["violation_rate"]["overflow"], 4)}


rows = {name: {"runs": [score(policy)]} for name, policy in pg.baselines(ENV).items()}
for algo, steps in LEARNERS.items():
    runs = []
    for seed in SEEDS:
        policy, log = pg.learn(ENV, algo=algo, steps=steps, seed=seed)
        runs.append({"seed": seed, **score(policy)})
        print(algo, runs[-1], flush=True)
    rows[algo] = {"plant_steps": log["plant_steps"], "twin_steps": log["twin_steps"], "runs": runs}
out = {"what": "256 plant episodes, evaluation seed 1000, the same for every policy; learned policies take the mean action, training seeds 10 to 14; not a benchmark result",
       "env": ENV, "version": pg.__version__, "jax": jax.__version__, "device": jax.devices()[0].device_kind, "rows": rows}
(Path(__file__).resolve().parents[1] / "docs/envs/toy_tank/readme_table.json").write_text(json.dumps(out, indent=1) + "\n")

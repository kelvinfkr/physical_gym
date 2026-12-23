# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The table in docs/envs/toy_tank.md: controllers, and learners with five training seeds each at the last checkpoint, all on the same 256 plant episodes.
Writes docs/envs/toy_tank/baselines.json and baselines_learners.json. About an hour on a CPU; name rows to measure only those, `controllers` for the first file."""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp

import physical_gym as pg
from physical_gym.core import make
from physical_gym.core.wrappers import History
from physical_gym.mbrl import make_pair
from physical_gym.mbrl.evaluate import make_evaluator, summarize
from physical_gym.mbrl.plant import ContinuousAction, Plant
from physical_gym.mbrl.scenarios import register_pair
from physical_gym.mbrl.train import run

ENV, SEEDS = "toy-tank-v1", range(10, 15)
OUT = Path(__file__).resolve().parents[1] / "docs/envs/toy_tank/baselines_learners.json"


def variant(last: int = 1, true_state: bool = False):
    """Plant and twin that show the last readings, or the true state. The package refuses the latter to a learner unless told so: it is for the reference rows."""
    plant, twin = (make(name, obs_level="full" if true_state else "sensors") for name in (ENV, "toy-tank-twin-v1"))
    sample = plant.sample_params
    if last > 1:
        plant, twin = History(plant, last), History(twin, last)
    return make_pair(ENV)._replace(plant=Plant(ContinuousAction(plant), sample, allow_oracle=true_state), twin=ContinuousAction(twin))


register_pair("tank-last-4", lambda: variant(last=4))
register_pair("tank-last-8", lambda: variant(last=8))
register_pair("tank-true-state", lambda: variant(true_state=True))
INPUTS = {"sensors": (ENV, {}), "belief": (ENV, {"obs_level": "belief"}), "history4": ("tank-last-4", {}), "history8": ("tank-last-8", {}), "full": ("tank-true-state", {})}
ROWS = {**{f"shac_{x}": ("shac", x, 0) for x in ("sensors", "history4", "history8", "belief", "full")},
        "ppo_sensors_100000": ("ppo", "sensors", 100_000), **{f"ppo_{x}_1000000": ("ppo", x, 1_000_000) for x in ("sensors", "history8", "belief", "full")}}



def controllers() -> dict:
    """Constant valve positions, and the proportional rule on the gauge and on the true level."""
    fixed = lambda v: lambda pp, obs, key: jnp.array([2.0 * v - 1.0])          # noqa: E731  valve in [0, 1] as a flat action in [-1, 1]

    def rule(bias, gain):
        def act(pp, obs, key):
            level = obs["level"] if "level_valid" not in obs else jnp.where(obs["level_valid"] > 0.5, obs["level"], 1.0)
            return jnp.array([2.0 * jnp.clip(bias + gain * (level - 1.0), 0.0, 1.0) - 1.0])
        return act
    rows = {**{f"const_valve_{v}": (ENV, fixed(v)) for v in (0.4, 0.6, 0.8, 1.0)}, "p_rule_sensors_b0.6_g2.0": (ENV, rule(0.6, 2.0)),
            "p_rule_sensors_b0.7_g2.0": (ENV, rule(0.7, 2.0)), "oracle_rule_full": ("tank-true-state", rule(0.6, 2.0))}
    out = {}
    for name, (env, act) in rows.items():
        r = summarize(make_evaluator(make_pair(env), act, 256, flat_obs=False)(None, jax.random.PRNGKey(99_999)))
        out[name] = {"return": [round(r["eval_mean_return"], 2)], "overflow": [round(r["eval_violation_rate"], 3)], "cvar5": [round(r["eval_cvar5_return"], 1)]}
        print(name, out[name], flush=True)
    return out


jax.config.update("jax_default_matmul_precision", "highest")
about = dict(status="development, 256 fixed episodes, eval seed 99999; not a registered evaluation", code=f"version {pg.__version__}, jax {jax.__version__}, {jax.devices()[0].device_kind}; default settings of the learners")
if not sys.argv[1:] or "controllers" in sys.argv:
    OUT.with_name("baselines.json").write_text(json.dumps({"env": ENV, **about, "rows": controllers()}, indent=1) + "\n")
out = {**json.loads(OUT.read_text()), **about, "training_seeds": list(SEEDS), "checkpoint": "last"}
for row in [r for r in sys.argv[1:] or ROWS if r != "controllers"]:
    algo, seen, budget = ROWS[row]
    name, options = INPUTS[seen]
    runs = [run(name, algo, budget, seed, env_kwargs=options) for seed in SEEDS]
    out["rows"][row] = {"return": [round(r["eval"]["eval_mean_return"], 2) for r in runs], "overflow": [round(r["eval"]["eval_violation_rate"], 3) for r in runs],
                        "cvar5": [round(r["eval"]["eval_cvar5_return"], 1) for r in runs], "plant_steps": [r["ledger"]["real_steps"] for r in runs]}
    print(row, out["rows"][row], flush=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")

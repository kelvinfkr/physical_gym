# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The table of docs/surrogates.md: the same learners with the same settings on the plant, in the twin and in fitted surrogates.

    python scripts/measure_surrogate_table.py out.json [--env Pendulum-v1 toy-tank-v1] [--seeds 3]

Library defaults everywhere, nothing was tuned. Each seed fits its own surrogate. Finished rows are kept, so the script can be run again."""
import argparse
import json
import os
import warnings

import jax.numpy as jnp

import physical_gym as pg
from physical_gym.mbrl import make_pair
from physical_gym.mbrl.common import TwinState

INSIDE = {"ppo": 500_000, "sac": 100_000, "shac": 1_000_000, "cem": 0}
FITS = {"surrogate of the twin": dict(data="twin", steps=100_000, kind="mlp"), "surrogate of the plant": dict(data="plant", steps=20_000, kind="mlp"),
        "twin + residual": dict(data="plant", steps=20_000, kind="residual")}


def twin_as_model(env):
    """The twin behind the interface of a surrogate, for learners that `learn` offers on the plant only."""
    pair = make_pair(env)

    def step(params, state, action, key):
        s, o, r, d, info = pair.twin.env.step(state.env_state, action, key, state.params)
        return TwinState(s, state.params), o, r, d & ~info["truncated"], info.get("violations", {})
    return pg.Surrogate(env, step, {"none": jnp.zeros(1)})


def rows(env, seed):
    """(learner, where, function that trains)"""
    for algo in ("ppo", "sac"):
        for steps in (20_000, 100_000):
            yield algo, f"plant, {steps:,} steps", lambda a=algo, n=steps: pg.learn(env, a, steps=n, seed=seed)
    yield "ppo", "twin", lambda: pg.learn(env, "ppo_twin", steps=INSIDE["ppo"], seed=seed)
    yield "sac", "twin", lambda: pg.learn(env, "sac", model=twin_as_model(env), steps=INSIDE["sac"], seed=seed)
    yield "shac", "twin", lambda: pg.learn(env, "shac", steps=INSIDE["shac"], seed=seed)
    yield "cem", "twin", lambda: pg.learn(env, "cem", seed=seed)
    for where in FITS:
        for algo, steps in INSIDE.items():
            yield algo, where, lambda a=algo, n=steps, w=where: pg.learn(env, a, model=fitted(env, w, seed), seed=seed, **({"steps": n} if n else {}))


_fits = {}


def fitted(env, where, seed):
    if (env, where, seed) not in _fits:
        _fits.clear()
        _fits[env, where, seed] = pg.fit_surrogate(env, seed=seed, **FITS[where])[0]
    return _fits[env, where, seed]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--env", nargs="+", default=["Pendulum-v1", "toy-tank-v1"])
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    done = json.load(open(a.out)) if os.path.exists(a.out) else {}

    def keep(key, value):
        done[key] = value
        with open(a.out + ".tmp", "w") as f:
            json.dump(done, f, indent=1)
        os.replace(a.out + ".tmp", a.out)
        print(key, {k: v for k, v in value.items() if k != "table"}, flush=True)
    for env in a.env:
        for name, policy in pg.baselines(env).items():
            if f"{env} | {name}" not in done:
                s = pg.evaluate(env, policy, seed=1000, episodes=256)
                keep(f"{env} | {name}", {k: s[k] for k in ("return_mean", "worst_5pct")})
        for seed in range(a.seeds):
            for algo, where, train in rows(env, seed):
                key = f"{env} | {algo} | {where} | {seed}"
                if key in done:
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")                   # the share of steps outside the data is in the row
                    policy, log = train()
                s = pg.evaluate(env, policy, seed=1000, episodes=256)
                keep(key, {"return_mean": s["return_mean"], "worst_5pct": s["worst_5pct"], "plant_steps": log["plant_steps"],
                           **{k: log.get(k, 0) for k in ("twin_steps", "surrogate_steps", "fit_time_s", "fit_id")}, "learn_time_s": log["wall_time_s"],
                           "share_outside": (log.get("range_check") or {}).get("share_outside")})
            for where in FITS:
                key = f"{env} | check | {where} | {seed}"
                if key not in done:
                    r = pg.check_surrogate(env, fitted(env, where, seed), against="plant")
                    keep(key, {**r, "table": str(r)})
                    print(r, flush=True)


if __name__ == "__main__":
    main()

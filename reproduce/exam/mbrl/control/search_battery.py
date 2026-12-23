# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
from __future__ import annotations

from itertools import groupby
import json

import jax
import jax.numpy as jnp
import numpy as np
from physical_gym.leaderboard import protocol as P
from physical_gym.leaderboard.evaluate import run_episodes
from physical_gym.leaderboard.violations import count, share
from ...runs import envs
from ...runs.confirm import EPISODES as FRESH, SEED as FRESH_SEED, SEEDS, TOP, order
from ...runs.tune import coarse, near
from . import battery, grad_mpc, ilqr, oracle_mpc
from .battery_sysid import calibrate
from .loop import as_core_policy

INSIDE = ("margin", "width", "T_margin")           # numbers inside the plan
SEED, EPISODES = P.PROTOCOL["tune_seed"], 256
_COMMON = dict(static=("grid", "scenarios", "replan", "iterations"), grid=("choice", (10, 4), (15, 4), (20, 3), (20, 4), (30, 2)),
               replan=("choice", 1, 2, 5, 10, 20), iterations=("choice", 1, 2, 4, 8), width=("log", 3e-4, 5e-3), T_margin=("uniform", -0.5, 1.0))
_PLAN = dict(_COMMON, scenarios=("choice", 1, 4, 8, 16, 32), margin=("uniform", -3e-3, 6e-3))
_DEFAULT = dict(grid=(20, 3), replan=5, iterations=2, width=1e-3, T_margin=0.0, margin=1e-3)
DEFAULTS = {"grad_mpc": dict(_DEFAULT, scenarios=8), "sysid_mpc": dict(_DEFAULT, scenarios=8), "ilqr": dict(_DEFAULT, iterations=10, margin=5e-3),
            "oracle_mpc": dict(_DEFAULT, margin=0.0, width=5e-4)}
LABEL = {"grad_mpc": "Gradient MPC in the twin (projected Newton)", "sysid_mpc": "Gradient MPC in the twin calibrated on plant steps",
         "ilqr": "Box-constrained iterative LQR in the twin", "oracle_mpc": "Gradient MPC that knows the true cell"}
FIRST = {"ilqr": 40}                                 # iterations of the first plan of a charge; 15 for the Newton solver
BLOCK = 512                                          # plants times scenarios solved side by side


def program(task, algo, s, block=BLOCK):
    """(plant, policy, policy parameters without the numbers of INSIDE) of one group of settings."""
    h, hold = s["grid"]
    kw = dict(horizon=h, hold=hold, replan=s["replan"], iterations=s["iterations"], first_iterations=FIRST.get(algo, 15), solve_batch=max(1, block // s.get("scenarios", 1)))
    opts = dict(horizon=h, hold=hold)
    if algo == "ilqr":
        ctrl, pair, plant = ilqr.controller(task.pair, ilqr.Config(**kw, problem_options=opts)), task.pair, task.raw_plant
    elif algo == "oracle_mpc":
        pair, view = oracle_mpc.oracle_pair(task.pair)
        ctrl = oracle_mpc.controller(pair, oracle_mpc.Config(**kw, interp="linear", problem_options=opts), view)
        plant = type(task.raw_plant)(view, pair.plant._sample, allow_oracle=True)
    else:
        cfg = grad_mpc.Config(**kw, interp="linear", scenarios=s["scenarios"], problem_options=opts)
        ctrl, pair, plant = grad_mpc.controller(task.pair, cfg), task.pair, task.raw_plant
    return plant, as_core_policy(pair, ctrl, None), ctrl.problem.params


def with_numbers(prior, s):
    p = prior._replace(**{k: jnp.float32(s[k]) for k in INSIDE})
    m = s.get("scenarios", 1)
    return p if m == 1 else jax.tree.map(lambda x: jnp.broadcast_to(x, (m,) + jnp.shape(x)), p)


def stack(pps):
    return jax.tree.map(lambda *x: jnp.stack(x), *pps)


def registered(task, algo, setting, params=None, block=BLOCK):
    """(plant, policy, policy parameters) of a battery row from its ``config``. ``params``: the stored parameters of one calibration, for
    ``sysid_mpc``. ``sysid_mpc+nocal`` has the setting of ``sysid_mpc`` and the prior the twin comes with."""
    if (algo == "sysid_mpc") != (params is not None):
        raise ValueError("sysid_mpc needs stored parameters, every other controller has none")
    s = {k: tuple(v) if isinstance(v, list) else v for k, v in setting.items()}
    plant, policy, base = program(task, algo.removesuffix("+nocal"), s, block)
    return plant, policy, with_numbers(base, s) if params is None else params


def _prior(task, seed, budget):
    pr, used, report = calibrate(task.pair, None, jax.random.PRNGKey(seed), budget)
    pr = battery.BatteryPrior(**{k: jnp.asarray(np.asarray(v).tolist(), jnp.float32) for k, v in pr._asdict().items()})
    return pr, used, report


def calibrated(task, s, budget, seeds):
    """Fit the prior of the battery planner once per seed, on at most ``STEPS`` plant steps whatever the budget of the table."""
    from ...leaderboard.learners import Trained
    from .entry import STEPS
    _, policy, _ = program(task, "sysid_mpc", s)
    out = []
    for seed in seeds:
        pr, used, report = _prior(task, seed, min(int(budget), STEPS))
        out.append(Trained(policy, with_numbers(pr, s), used, {}, extra={"plan": report}))
    return out


def measure(task, plant, policy, pps, seed=SEED, episodes=EPISODES):
    ep = run_episodes(plant, policy, stack(pps), P.instance_keys(seed, episodes), task.horizon, task.pair.violations, (0,) * len(pps), 1)
    return [{"return": float(r.mean()), "se": float(r.std() / np.sqrt(len(r))), "violation_episode_rate": float((v > 0).mean()), "violated_episodes": count(v),
             "violation_steps": float(v.mean()), "plant_steps": int(n.sum())} for r, v, n in zip(ep["return"], ep["violation_steps"], ep["length"])]


def _rule(task, seed=SEED, episodes=EPISODES):
    """All versions of the environment's rule on the same instances, and the lowest of their violation shares."""
    r = {k: _score(task, task.baselines[k], seed, episodes) for k in envs.rule_versions("battery", task.baselines)}
    return {**r, "limit": min(x["violation_episode_rate"] for x in r.values()), "plant_steps": sum(x["plant_steps"] for x in r.values())}


def _score(task, policy, seed, episodes):
    ep = run_episodes(task.raw_plant, policy, None, P.instance_keys(seed, episodes), task.horizon, task.pair.violations, (0,), 1)
    r, v = ep["return"][0], ep["violation_steps"][0]
    return {"return": float(r.mean()), "se": float(r.std() / np.sqrt(len(r))), "violation_episode_rate": float((v > 0).mean()), "violated_episodes": count(v), "violation_steps": float(v.mean()),
            "plant_steps": int(ep["length"].sum())}


def search(task):
    algo = "sysid_mpc"
    space = _PLAN
    names = [k for k in space if k != "static"]
    prior, used, _ = _prior(task, 11, 1000)
    rng = np.random.default_rng([4, sum(map(ord, algo))])

    def go(settings):
        records = []
        for _, group in groupby(settings, key=lambda s: json.dumps([s[k] for k in space["static"]])):
            block = list(group)
            plant, policy, _ = program(task, algo, block[0])
            res = measure(task, plant, policy, [with_numbers(prior, s) for s in block])
            records.extend({"setting": s, **r} for s, r in zip(block, res))
        return records

    one = go([DEFAULTS[algo]] + [dict(DEFAULTS[algo], margin=m) for m in (-1e-3, 3e-3, 7e-3)] + coarse(space, 20, rng))
    rule = _rule(task)
    limit = min(share(rule[k], EPISODES) for k in envs.rule_versions("battery", task.baselines))
    top = [r["setting"] for r in sorted(one, key=lambda r: order(r, limit, EPISODES), reverse=True)[:3]]
    more = []
    for i in range(3):
        shared = {k: near(space[k], top[i][k], rng) if i else top[i][k] for k in names if k in space["static"]}
        more += [{**shared, **{k: near(space[k], top[i][k], rng) for k in names if k not in space["static"]}} for _ in range(4)]
    trials = one + go(more)
    return {"rows": sorted(trials, key=lambda r: order(r, limit, EPISODES), reverse=True), "calibration_steps": used}


def choose(task, st):
    rule = _rule(task, FRESH_SEED, FRESH)
    limit = min(share(rule[k], FRESH) for k in envs.rule_versions("battery", task.baselines))
    priors = [_prior(task, 7000 + i, 1000)[0] for i in range(SEEDS)]
    rows = []
    for r in st["rows"][:TOP]:
        s = r["setting"]
        plant, policy, _ = program(task, "sysid_mpc", s)
        rs = [measure(task, plant, policy, [with_numbers(p, s)], FRESH_SEED, FRESH)[0] for p in priors]
        rows.append({"setting": s, "return": float(np.mean([x["return"] for x in rs])),
                     "violated_episodes": [int(sum(share(x, FRESH) for x in rs) * FRESH), len(rs) * FRESH]})
    best = max(rows, key=lambda r: order(r, limit, SEEDS * FRESH))
    return {"best": best["setting"], "best_score": best["return"], "limit": float(limit),
            "met_limit": share(best) <= limit, "candidates": rows}

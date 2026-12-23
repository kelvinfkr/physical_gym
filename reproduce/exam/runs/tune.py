# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Two rounds of random search. Related settings share a training program."""
from __future__ import annotations
import json
import math
import time
import jax
import numpy as np

from physical_gym.leaderboard import protocol as P
from physical_gym.leaderboard.evaluate import run_episodes
from ..leaderboard.learners import resolve
from physical_gym.mbrl.plant import Plant
from physical_gym.mbrl.scenarios import smooth_costs
from ..leaderboard.run import _seed
from . import envs

TUNE_EPISODES = 128


# ---- drawing settings ---------------------------------------------------------------------------------
def draw(spec, rng):
    kind, *a = spec
    if kind == "choice":
        return a[rng.integers(len(a))]
    v = math.exp(rng.uniform(math.log(a[0]), math.log(a[1]))) if kind == "log" else rng.uniform(*a)
    return float(f"{v:.3g}")


def near(spec, value, rng):
    """A draw in the neighbourhood of ``value``: a third of the range around it, a neighbouring choice with probability 0.4."""
    kind, *a = spec
    if kind == "choice":
        i = [json.dumps(x) for x in a].index(json.dumps(value))
        return a[int(np.clip(i + (rng.choice((-1, 1)) if rng.random() < 0.4 else 0), 0, len(a) - 1))]
    f, g = (math.log, math.exp) if kind == "log" else ((lambda x: x), (lambda x: x))
    lo, hi = f(a[0]), f(a[1])
    v = np.clip(f(max(value, a[0])) + (hi - lo) * rng.uniform(-1 / 6, 1 / 6), lo, hi)
    return float(f"{g(v):.3g}")


def split(space):
    static = space["static"]
    names = [k for k in space if k != "static"]
    return names, set(names if static == "all" else static)


def coarse(space, n, rng, block=4):
    """``n`` settings; settings that need their own program change once per ``block`` draws (every draw if all do).
    Their choices are dealt from a shuffled deck, so that a few blocks see every value before one comes again."""
    names, static = split(space)
    size = 1 if static == set(names) else block
    out, decks = [], {k: [] for k in names if k in static}

    def deal(k):
        if space[k][0] != "choice":
            return draw(space[k], rng)
        if not decks[k]:
            decks[k] = [space[k][1 + i] for i in rng.permutation(len(space[k]) - 1)]
        return decks[k].pop()
    while len(out) < n:
        shared = {k: deal(k) for k in names if k in static}
        out += [{**shared, **{k: draw(space[k], rng) for k in names if k not in static}} for _ in range(size)]
    return out[:n]


def at_edge(space, cfg, defaults, gamma=None):
    """Fields of ``cfg`` at the end of their range. ``gamma``: the discounts of the task, for the words "task" and "alternative"."""
    out, words = [], {"task": gamma["default"], "alternative": gamma["alternative"]} if gamma else {}
    for k, spec in space.items():
        if k == "static" or spec[0] == "choice" and all(isinstance(x, (str, bool, tuple)) for x in spec[1:]):
            continue
        v, a = cfg.get(k, defaults.get(k)), spec[1:]
        if k == "gamma":
            v, a = words.get(v, v), tuple(words.get(x, x) for x in a)
        if v is None or k == "price" and v == 0:                 # no price is an end, not an edge
            continue
        if spec[0] == "choice":
            edge = v in (min(a), max(a)) and len(a) > 2
        else:
            f = math.log if spec[0] == "log" else (lambda x: x)
            edge = not 0.05 < (f(max(v, a[0])) - f(a[0])) / (f(a[1]) - f(a[0])) < 0.95
        if edge:
            out.append(f"{k}={v}")
    return out


# ---- running them ---------------------------------------------------------------------------------------
def trials(task, learner, space, settings, seeds_each, steps, first_seed):
    """-> one record per setting: the return of every seed and the steps used. A setting that the learner refuses (``Learner.refuse``) is
    recorded with the reason and the lowest score, costs no step and leaves the seeds of the others as they are."""
    pair = task.pair
    cfgs = [resolve({**learner.defaults, **s}, task.gamma) for s in settings for _ in range(seeds_each)]
    seeds = [_seed(P.PROTOCOL["tune_seed"], first_seed + i) for i in range(len(cfgs))]
    why = [learner.refuse(pair, cfgs[i * seeds_each], steps) if learner.refuse else None for i in range(len(settings))]
    if any(why):
        fit = [i for i, w in enumerate(why) if not w]
        rows = [i * seeds_each + j for i in fit for j in range(seeds_each)]
        ran = _trials(task, learner, space, [settings[i] for i in fit], seeds_each, steps, [cfgs[k] for k in rows], [seeds[k] for k in rows]) if fit else []
        ran = dict(zip(fit, ran))
        no = {"returns": [-1e30] * seeds_each, "nonfinite_gradient_runs": 0, "violation_episode_rates": [1.0] * seeds_each, "finished_rates": [0.0] * seeds_each,
              "plant_steps": 0, "twin_steps": 0, "wall_s": 0.0}
        return [ran[i] if i in ran else {"setting": settings[i], "refused": why[i], **no} for i in range(len(settings))]
    return _trials(task, learner, space, settings, seeds_each, steps, cfgs, seeds)


def _trials(task, learner, space, settings, seeds_each, steps, cfgs, seeds):
    pair, by_twin = task.pair, not learner.uses_plant
    env = Plant(smooth_costs(pair.twin, False), pair.twin_sample, allow_oracle=True) if by_twin else pair.plant          # scores use the reward of the environment
    keys = P.instance_keys(P.PROTOCOL["tune_seed"], TUNE_EPISODES)
    t0 = time.perf_counter()
    runs = learner.train(pair, cfgs, steps, seeds)
    # runs that share the settings of the program share the policy function: one compiled evaluation for all of them
    _, static = split(space)
    groups: dict = {}
    for i, s in enumerate(settings):
        groups.setdefault(json.dumps({k: v for k, v in s.items() if k in static}, sort_keys=True), []).extend(range(i * seeds_each, (i + 1) * seeds_each))
    ret, used, viol, done = np.zeros(len(runs)), np.zeros(len(runs), int), np.zeros(len(runs)), np.zeros(len(runs))
    for idx in groups.values():
        pp = jax.tree.map(lambda *x: np.stack(x), *(runs[i].policy_params for i in idx))
        ep = run_episodes(env, runs[idx[0]].policy, pp, keys, task.horizon, pair.violations, (0,) * len(idx), 1 if learner.plans else None)
        ret[idx], used[idx] = ep["return"].mean(1), ep["length"].sum(1)
        viol[idx], done[idx] = (ep["violation_steps"] > 0).mean(1), envs.finished(ep, env).mean(1)
    recs = []
    for i, s in enumerate(settings):
        js = range(i * seeds_each, (i + 1) * seeds_each)
        rs = [runs[j] for j in js]
        bad = [r for r in rs if r.extra.get("finite_gradients", 1.0) < 1.0]
        n = int(used[list(js)].sum())
        recs.append({"setting": s, "returns": [float(ret[j]) if math.isfinite(ret[j]) else -1e30 for j in js], "nonfinite_gradient_runs": len(bad),
                     "violation_episode_rates": viol[list(js)].tolist(), "finished_rates": done[list(js)].tolist(),
                     "model_steps": sum(r.model_steps for r in rs),
                     "plant_steps": sum(r.plant_steps for r in rs) + (0 if by_twin else n),
                     "twin_steps": sum(r.twin_steps for r in rs) + (n if by_twin else 0)})
    wall = time.perf_counter() - t0
    for r in recs:
        r["wall_s"] = wall / len(recs)
    return recs


def score(rec):
    return -1e30 if rec["nonfinite_gradient_runs"] else float(np.mean(rec["returns"]))


def blocks(settings, space, size=8):
    """Neighbouring settings with the same program run together."""
    _, static = split(space)
    order = sorted(range(len(settings)), key=lambda i: json.dumps({k: v for k, v in settings[i].items() if k in static}, sort_keys=True, default=str))
    return [order[i:i + size] for i in range(0, len(order), size)]


def search(task, learner, space, env, steps):
    head = {"env": env, "algo": learner.name, "obs": task.obs, "trial_steps": steps, "space": space,
            "scored_in": "plant" if learner.uses_plant else "twin", "gamma": task.gamma, "defaults": learner.defaults}
    st = {"head": head, "round1": {}, "round2": {}}

    def go(name, settings, seeds_each, first):
        for block in blocks(settings, space):
            recs = trials(task, learner, space, [settings[i] for i in block], seeds_each, steps, first + 100 * block[0])
            st[name].update({str(i): r for i, r in zip(block, recs)})
            print(f"{name} {len(st[name])}/{len(settings)}", flush=True)
        return [st[name][str(i)] for i in range(len(settings))]

    rng = np.random.default_rng([0, sum(map(ord, learner.name))])
    start = [envs.FIRST.get((env, learner.name), {})]
    if env == "tokamak" and learner.name == "shac_on_lqg":
        from ..leaderboard.tuning.tokamak.tokrun import SHAC_FIRST
        start = SHAC_FIRST
    one = go("round1", start + coarse(space, 24 - len(start), rng), 2, 0)
    tuples = lambda s: {k: tuple(v) if isinstance(v, list) else v for k, v in s.items()}
    top = [tuples(r["setting"]) for r in sorted(one, key=score, reverse=True)[:3]]
    names, _ = split(space)
    fine = list(top)
    while len(fine) < 12:
        base = {**{k: v for k, v in learner.defaults.items() if k in names}, **top[len(fine) % 3]}
        fixed = {k: v for k, v in base.items() if k not in names}
        base = {k: (v if space[k][0] != "choice" or json.dumps(v) in [json.dumps(x) for x in space[k][1:]] else space[k][1]) for k, v in base.items() if k in names}
        fine.append({**{k: near(space[k], base[k], rng) if k in base else draw(space[k], rng) for k in names}, **fixed})
    two = go("round2", fine, 4, 50_000)
    best = max(two, key=score)
    st["best"], st["best_score"] = best["setting"], score(best)
    st["at_edge"] = at_edge(space, best["setting"], learner.defaults, task.gamma)
    for key in ("plant_steps", "twin_steps", "model_steps"):
        st[key + "_total"] = sum(r.get(key, 0) for r in one + two)
    return st

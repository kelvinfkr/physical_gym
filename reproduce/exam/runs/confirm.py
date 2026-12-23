# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Choose among the best eight settings on fresh episodes."""
from __future__ import annotations
import json
import jax
import numpy as np

from physical_gym.leaderboard import protocol as P
from physical_gym.leaderboard.evaluate import run_episodes
from ..leaderboard.learners import resolve
from ..leaderboard.run import _seed
from physical_gym.mbrl.plant import Plant
from physical_gym.mbrl.scenarios import smooth_costs
from physical_gym.leaderboard.violations import count, share
from . import envs
from .tune import score

SEED, EPISODES, SEEDS, TOP = 7_203, 512, 5, 8


def ranked(st) -> list[dict]:
    """Distinct settings, best first; a setting that ran in both rounds counts with the seeds of both. Refused settings are left out."""
    pool: dict = {}
    for r in (*st["round1"].values(), *st["round2"].values()):
        k = json.dumps(r["setting"], sort_keys=True)
        if k in pool:
            r = {**r, "returns": pool[k]["returns"] + r["returns"], "nonfinite_gradient_runs": pool[k]["nonfinite_gradient_runs"] + r["nonfinite_gradient_runs"]}
        pool[k] = r
    return sorted((r for r in pool.values() if not r.get("refused")), key=score, reverse=True)


def order(rec, limit, episodes=None):
    """Rank by return within the violation limit, then by fewest violations.
    ``episodes`` supplies the denominator when only the share is available."""
    s = share(rec, episodes)
    return (s <= limit, rec["return"] if s <= limit else -s)


def pick(recs, limit):
    """Among the candidates without a skipped update; if there is none, among all."""
    return max([r for r in recs if not r["nonfinite_gradient_runs"]] or recs, key=lambda r: order(r, limit, SEEDS * EPISODES))


def choose(task, learner, st, env_name):
    sensors = envs.load(env_name, "sensors")
    pair, by_twin, keys = task.pair, not learner.uses_plant, P.instance_keys(SEED, EPISODES)
    env = Plant(smooth_costs(pair.twin, False), pair.twin_sample, allow_oracle=True) if by_twin else pair.plant          # scores use the reward of the environment
    raw = sensors.raw_twin
    rule_env = Plant(smooth_costs(raw._env, False), raw._sample, allow_oracle=True) if by_twin else sensors.raw_plant

    def record(ep):
        done = envs.finished(ep, env).mean(1)
        return {"returns": ep["return"].mean(1).tolist(), "violation_episode_rates": (ep["violation_steps"] > 0).mean(1).tolist(), "finished_rates": done.tolist(),
                "return": float(ep["return"].mean()), "violation_episode_rate": float((ep["violation_steps"] > 0).mean()), "violated_episodes": count(ep["violation_steps"]), "failed_seeds": float((done < 0.5).mean()),
                "eval_steps": int(ep["length"].sum()),
                "episodes": {k: np.round(np.asarray(ep[k], float), 4).tolist() for k in ("return", "length", "violation_steps")}}      # [seeds, instances]

    rules = {}
    for r in envs.rule_versions(env_name, sensors.baselines):
        rules[r] = record(run_episodes(rule_env, sensors.baselines[r], None, keys, task.horizon, pair.violations, (0,), 1))
    least = min(share(r, EPISODES) for r in rules.values())
    recs = []
    for i, r in enumerate(ranked(st)[:TOP]):
        setting = {k: tuple(v) if isinstance(v, list) else v for k, v in r["setting"].items()}
        cfg = resolve({**learner.defaults, **setting}, task.gamma)
        runs = learner.train(pair, [cfg] * SEEDS, st["head"]["trial_steps"], [_seed(P.PROTOCOL["tune_seed"], 700_000 + 100 * i + j) for j in range(SEEDS)])
        pp = jax.tree.map(lambda *x: np.stack(x), *(q.policy_params for q in runs))
        ep = run_episodes(env, runs[0].policy, pp, keys, task.horizon, pair.violations, (0,) * SEEDS, 1 if learner.plans else None)
        rec = {"setting": r["setting"], "search_score": score(r), **record(ep), "model_steps": sum(q.model_steps for q in runs),
               "plant_steps": sum(q.plant_steps for q in runs), "twin_steps": sum(q.twin_steps for q in runs),
               "nonfinite_gradient_runs": sum(q.extra.get("finite_gradients", 1.0) < 1.0 for q in runs)}
        recs.append(rec)
        print(f"confirm {i + 1}  return {rec['return']:.4g}  violations {rec['violation_episode_rate']:.3f}", flush=True)
    if not recs:
        raise SystemExit("No setting finished the search")
    best = pick(recs, least)
    return {"best": best["setting"], "best_score": best["return"], "met_limit": share(best) <= least,
            "limit": float(least), "limits": {k: float(share(r)) for k, r in rules.items()}, "candidates": recs}

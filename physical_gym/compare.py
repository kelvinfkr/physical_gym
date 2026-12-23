# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""A table of several methods on one environment, laid out and computed like the leaderboard.

    result = pg.compare("my-env-v0", {"mine": "my_method", "PPO": "ppo", "PPO on the rule": dict(algo="ppo", on="rule", scale=0.2)}, steps=100_000)
    print(pg.table(result))

    python -m physical_gym.compare my-env-v0 --algo my_method --algo ppo --steps 100000 --seeds 5 --import my_package

The numbers are your own measurements, not leaderboard results: those come from tuned settings, ten seeds and the evaluation instances kept for them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .agents import learn
from .core.rollout import Policy
from .envs import baselines
from .evaluate import evaluate


def _interval(x: np.ndarray, draws: int = 2000) -> dict:
    """Mean and 95% interval of x [training seeds, episodes]; both are resampled, each on its own (Owen, arXiv:0712.1111)."""
    rng = np.random.default_rng(0)
    seeds, episodes = (rng.multinomial(n, [1 / n] * n, draws) / n for n in x.shape)
    return {"mean": float(x.mean()), "ci": [float(v) for v in np.percentile(np.einsum("ds,se,de->d", seeds, x, episodes), [2.5, 97.5])]}


MORE_STEPS = {"model_steps": "Model steps", "surrogate_steps": "Network steps"}          # columns of `table` that appear when a method used them


def compare(env: str, methods: dict, *, steps: int, seeds: int = 5, first_seed: int = 0, episodes: int = 256, episode_seed: int = 1000, against: str = "rule") -> dict:
    """Train every method `seeds` times, score all policies on the same episodes, and add the controllers of the environment that need no training.

    methods   {label: name of a method for `learn`, or a dict {"algo": name, further arguments of `learn`}, or a Policy that needs no training}
    steps     budget of each training, unless a method has its own `steps`
    first_seed  the trainings use the seeds first_seed, first_seed + 1, ...; take others than you used for tuning
    against   the controller of `baselines(env)` whose return is subtracted, episode by episode"""
    offered = baselines(env)
    if {"random", against} - set(offered):
        raise ValueError(f"{env} offers the controllers {sorted(offered)}; compare needs 'random' and {against!r}")
    if {"random", against} & set(methods):
        raise ValueError(f"{sorted({'random', against} & set(methods))}: these rows are added anyway, choose another label")
    if any(isinstance(m, dict) and "seed" in m for m in methods.values()):
        raise ValueError("the seeds of the trainings are set with first_seed and seeds")
    if seeds < 1 or episodes < 1:
        raise ValueError("seeds and episodes must be at least 1")
    rows, returns = [], {}

    def add(label, runs, obs=None):
        x = np.stack([r["returns"] for r, _ in runs])
        steps_taken = {k: [int(log.get(k, 0)) for _, log in runs] for k in ("plant_steps", "twin_steps", *MORE_STEPS)}
        tail = max(1, int(np.ceil(0.05 * episodes)))
        mean = lambda key: {k: float(np.mean([r[key][k] for r, _ in runs])) for k in runs[0][0][key]}
        returns[label] = x
        rows.append({"method": label, "seeds": len(runs), "return": _interval(x), "return_per_seed": x.mean(1).tolist(),
                     "worst_5pct": float(np.sort(x, 1)[:, :tail].mean()), "violation_rate": mean("violation_rate"),
                     "obs": obs or "default", **{k: round(float(np.mean(v))) for k, v in steps_taken.items()}, "steps_per_seed": steps_taken})
    score = lambda policy, obs=None: evaluate(env, policy, seed=episode_seed, episodes=episodes, obs=obs)
    for name in dict.fromkeys(("random", against)):
        add(name, [(score(offered[name]), {})])
    for label, m in methods.items():
        if isinstance(m, Policy):
            add(label, [(score(m), {})])
            continue
        m = {"algo": m} if isinstance(m, str) else dict(m)
        algo = m.pop("algo")
        m.setdefault("steps", 0 if algo in ("cem", "mppi") else steps)
        trained = [learn(env, algo, seed=s, **m) for s in range(first_seed, first_seed + seeds)]
        add(label, [(score(p, m.get("obs")), log) for p, log in trained], m.get("obs"))
    for r in rows:
        r["minus"] = None if r["method"] == against else _interval(returns[r["method"]] - returns[against])
    return {"env": env, "against": against, "episodes": episodes, "episode_seed": episode_seed, "first_seed": first_seed, "official": False,
            "rows": sorted(rows, key=lambda r: np.nan_to_num(-r["return"]["mean"], nan=np.inf))}


def table(result: dict) -> str:
    """The result of `compare` in Markdown, best method first."""
    def interval(v):
        if v is None:
            return ""
        size = max(map(abs, (v["mean"], *v["ci"])))
        f = lambda x: f"{x:.{0 if size >= 1000 else 1 if size >= 100 else 2 if size >= 1 else 4}f}"
        return f"{f(v['mean'])} [{f(v['ci'][0])}, {f(v['ci'][1])}]"
    limits = list(result["rows"][0]["violation_rate"])
    text = lambda s: str(s).replace("|", "\\|").replace("\n", " ")
    views = any(r["obs"] != "default" for r in result["rows"])
    more = {k: name for k, name in MORE_STEPS.items() if any(r.get(k) for r in result["rows"])}
    head = ["Method", *(["Sees"] if views else []), "Return", f"Minus {result['against']}", "Worst 5%", *(f"Violates {k}" for k in limits), "Training seeds", "Plant steps", "Twin steps",
            *more.values()]
    out = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for r in result["rows"]:
        out.append("| " + " | ".join([text(r["method"]), *([r["obs"]] if views else []), interval(r["return"]), interval(r["minus"]), f"{r['worst_5pct']:.4g}",
                                      *(f"{r['violation_rate'][k]:.1%}" for k in limits), str(r["seeds"]), f"{r['plant_steps']:,}", f"{r['twin_steps']:,}",
                                      *(f"{r[k]:,}" for k in more)]) + " |")
    return "\n".join(out) + f"\n\n**Unofficial.** `{result['env']}`, {result['episodes']} episodes, the same for every method. Mean with 95% interval; steps are means over the seeds."


def main(argv=None) -> dict:
    """Command line: train, score, print the table."""
    from .envs import import_modules
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("env")
    ap.add_argument("--algo", action="append", required=True, help="method of `learn`; repeat for more")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seeds", type=int, default=5, help="number of trainings of each method")
    ap.add_argument("--first-seed", type=int, default=0, help="the trainings use this seed and the ones after it")
    ap.add_argument("--episodes", type=int, default=256)
    ap.add_argument("--against", default="rule", help="controller whose return is subtracted")
    ap.add_argument("--import", dest="modules", action="append", default=[], help="module that registers your own environment or method")
    ap.add_argument("--json", type=Path, help="also write the result to this file")
    a = ap.parse_args(argv)
    if len(set(a.algo)) < len(a.algo):
        ap.error("a method is named twice")
    import_modules(a.modules)
    result = compare(a.env, {x: x for x in a.algo}, steps=a.steps, seeds=a.seeds, first_seed=a.first_seed, episodes=a.episodes, against=a.against)
    print(table(result))
    if a.json:
        a.json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    main()

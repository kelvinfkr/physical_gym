# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Unified command line of the model-based benchmark.

    python -m physical_gym.mbrl.train --env toy-tank-v1 --algo shac --budget 0 --seed 0
    python -m physical_gym.mbrl.train --env toy-tank-v1 --algo mbpo --budget 10000 --seed 0
    python -m physical_gym.mbrl.train --env toy-tank-v1 --algo ppo  --budget 100000 --seed 0

``--budget`` is the number of *plant* steps the learner may take; nothing else touches the plant
during learning. The run writes ``metrics.json`` with the same top-level layout as
``physical_gym.train.ppo`` (``config``, ``summary``, ``curves``, ``eval``) plus a ``ledger``:

    ledger.real_steps    plant steps actually taken by the learner (<= budget, enforced)
    ledger.twin_steps    steps taken in the mechanistic twin
    ledger.model_steps   steps imagined in a learned model

``curves.timesteps`` counts plant steps; ``curves.eval_mean_return`` etc. are referee scores of the
checkpoints on a fixed set of plant episodes (seed ``--eval-seed``), which the learner never sees.

Adding an algorithm: a module that defines

    Config                                   a dataclass (field ``num_checkpoints`` if it checkpoints)
    train(pair, cfg, key, budget) -> (policy, snaps, metrics, usage)
    make_act(pair, cfg) -> (act_fn, init_carry)

and one line ``physical_gym.register_algo("name", "package.module")``, see docs/adding_an_algorithm.md.
``snaps`` is the policy pytree with a leading checkpoint axis. ``metrics`` is a dict of training
curves. ``usage`` must hold ``real_steps``, ``num_checkpoints`` and ``checkpoint_real_steps`` and
may hold ``twin_steps``, ``model_steps``, ``plan``, ``curves`` (extra curves), ``config`` (the
resolved config). ``act_fn(policy, obs, key) -> action`` when ``init_carry`` is None, otherwise
``act_fn(policy, carry, obs, first, key) -> (action, carry)`` (see ``evaluate.make_evaluator``).
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import time
from pathlib import Path
from typing import NamedTuple

import jax
import numpy as np

from .evaluate import make_evaluator, summarize
from .scenarios import available, costs_with_gradients, make_pair


class AlgoSpec(NamedTuple):
    """Entry of the list of learners."""
    tier: str
    module: str
    config: str
    train: str
    make_act: str
    flat_obs: bool
    note: str


_ALGOS: dict[str, AlgoSpec] = {}


def register_algo(name: str, tier: str, module: str, *, config: str = "Config", train: str = "train",
                  make_act: str = "make_act", flat_obs: bool = True, note: str = "") -> None:
    """Register a learner by module path; the module is imported only when the algorithm is run."""
    _ALGOS[name] = AlgoSpec(tier, module, config, train, make_act, flat_obs, note)


def algorithms() -> dict[str, AlgoSpec]:
    """All learners by name."""
    return dict(_ALGOS)


def load_algo(name: str):
    """-> (spec, Config class, train fn, make_act fn). Exits with a clear message if unavailable."""
    if name not in _ALGOS:
        raise SystemExit(f"unknown --algo {name!r}; registered: {sorted(_ALGOS)}")
    spec = _ALGOS[name]
    try:
        mod = importlib.import_module(spec.module)
        found = getattr(mod, spec.train), getattr(mod, spec.make_act)
        if spec.tier == "own":
            from ..guard import guarded
            found = guarded(*found)
        return spec, getattr(mod, spec.config), *found
    except (ImportError, AttributeError) as e:
        installed = []
        for n, s in _ALGOS.items():
            try:
                m = importlib.import_module(s.module)
                if all(hasattr(m, a) for a in (s.config, s.train, s.make_act)):
                    installed.append(n)
            except ImportError:
                pass
        raise SystemExit(f"--algo {name} (tier {spec.tier}) is registered but not part of this installation "
                         f"({type(e).__name__}: {e}). {spec.note} Available now: {sorted(installed)}") from None


register_algo("shac", "T2", "physical_gym.mbrl.shac", config="SHACConfig", train="train_shac")
register_algo("mbpo", "T1", "physical_gym.mbrl.mbpo", config="MBPOConfig", train="train_mbpo")
register_algo("ppo", "T0", "physical_gym.mbrl.ppo_plant", config="PPOConfig", train="train", flat_obs=False)
register_algo("sac", "T0", "physical_gym.mbrl.sac", note="Model-free off-policy baseline.")
register_algo("ppo_recurrent", "T0", "physical_gym.mbrl.ppo_recurrent", flat_obs=False, note="PPO with a GRU.")
register_algo("td3", "T0", "physical_gym.mbrl.td3", note="Model-free off-policy baseline, deterministic policy.")
register_algo("pets", "T1", "physical_gym.mbrl.pets", note="Probabilistic ensemble + trajectory sampling + CEM.")
register_algo("tdmpc2", "T1", "physical_gym.mbrl.tdmpc", note="Latent world model + MPPI planning.")
register_algo("dreamer", "T1", "physical_gym.mbrl.dreamer", note="Recurrent world model + imagination.")
register_algo("mpc", "T2", "physical_gym.mbrl.planners", note="Sampling-based planning in the twin.")


def _tolist(x):
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(x, np.float64).ravel()]


def trained_with(cfg_d: dict, pair, metrics: dict, usage: dict) -> dict:
    """The discount per plant step and the factor on the reward that the learner trained with, next to the two
    numbers the pair declares. A learner's own ``gamma`` / ``discount`` / ``reward_scale`` setting wins over the
    pair's; a learner that multiplies rewards reports the factor as ``usage["reward_scale"]`` (or as a metric, if
    it is measured during training); one that reports nothing trained on the reward as the plant pays it."""
    gamma = next((cfg_d[k] for k in ("gamma", "discount") if cfg_d.get(k) is not None), pair.gamma)
    scale = usage.get("reward_scale", metrics.get("reward_scale", cfg_d.get("reward_scale")))
    scale = 1.0 if scale is None else float(np.asarray(scale).reshape(-1)[-1])
    return {"gamma": float(gamma), "reward_scale": scale,
            "pair_gamma": float(pair.gamma), "pair_reward_scale": float(pair.reward_scale)}


def run(env: str, algo: str, budget: int, seed: int, *, twin_steps: int | None = None,
        eval_episodes: int = 256, eval_seed: int = 99_999, num_checkpoints: int = 10,
        overrides: dict | None = None, env_kwargs: dict | None = None) -> dict:
    """Train one learner under a plant-step budget and score its checkpoints. Returns the metrics dict."""
    spec, Config, train_fn, make_act = load_algo(algo)
    declared = pair = make_pair(env, **(env_kwargs or {}))
    if algo == "shac":                     # differentiates the twin
        pair = pair._replace(twin=costs_with_gradients(pair.twin))
    fields = {f.name for f in dataclasses.fields(Config)}
    kw = dict(overrides or {})
    if algo in ("ppo", "ppo_recurrent", "sac", "td3") and "gamma" in kw:
        pair = pair._replace(gamma=float(kw["gamma"]))
    for name, value in (("num_checkpoints", num_checkpoints), ("twin_steps", twin_steps), ("seed", seed)):
        if name in fields and value is not None:
            kw.setdefault(name, value)
    cfg = Config(**kw)
    t0 = time.perf_counter()
    policy, snaps, metrics, usage = train_fn(pair, cfg, jax.random.PRNGKey(seed), int(budget))
    jax.block_until_ready(snaps)
    wall = time.perf_counter() - t0
    cfg = usage.get("config", cfg)
    ledger = {"budget": int(budget), "real_steps": int(usage["real_steps"]),
              "twin_steps": int(usage.get("twin_steps", 0)), "model_steps": int(usage.get("model_steps", 0))}
    if "plan" in usage:
        ledger["plan"] = usage["plan"]
    for k in ("nonfinite_updates", "nonfinite_model_updates"):      # skipped updates are never silent
        if k in usage:
            ledger[k] = usage[k]
    if "model_check" in usage:                                      # held-out errors of the learned correction, and whether the gate let it through ("use")
        ledger["model_check"] = usage["model_check"]
    if ledger["real_steps"] > budget:
        raise RuntimeError(f"learner took {ledger['real_steps']} plant steps, budget {budget}")

    act_fn, init_carry = make_act(pair, cfg)
    # policies without memory are cheap to run side by side; those with memory include the planners
    ev = make_evaluator(pair, act_fn, eval_episodes, flat_obs=spec.flat_obs, init_carry=init_carry, block=None if init_carry is None else 1)
    key = jax.random.PRNGKey(eval_seed)
    n_ckpt = int(usage["num_checkpoints"])
    scored = jax.device_get(ev.many(jax.tree.map(lambda x: x[:n_ckpt], snaps), key))
    evals = [summarize(jax.tree.map(lambda x: x[c], scored)) for c in range(n_ckpt)]

    last = jax.tree.map(lambda x: x[n_ckpt - 1], snaps) if n_ckpt else None
    same = n_ckpt and jax.tree.structure(policy) == jax.tree.structure(last) and all(
        np.asarray(a).tobytes() == np.asarray(b).tobytes() and np.shape(a) == np.shape(b) and np.asarray(a).dtype == np.asarray(b).dtype
        for a, b in zip(jax.tree.leaves(policy), jax.tree.leaves(last)))
    final = evals[-1] if same else summarize(jax.device_get(ev(policy, key)))
    curves = {"timesteps": [int(v) for v in usage["checkpoint_real_steps"]]}
    curves.update(usage.get("curves", {}))
    for k, v in metrics.items():
        curves["train_" + k] = v if isinstance(v, list) else _tolist(v)
    for k in ("eval_mean_return", "eval_cvar5_return", "eval_violation_rate", "eval_mean_length"):
        curves[k] = [e[k] for e in evals]
    dev = jax.devices()[0]
    cfg_d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(cfg).items()}
    total_sim = ledger["real_steps"] + ledger["twin_steps"] + ledger["model_steps"]
    return {
        "config": {**cfg_d, "env_name": env, "algo": algo, "tier": spec.tier, "seed": int(seed),
                   "budget": int(budget), **trained_with(cfg_d, declared, metrics, usage),
                   "eval_seed": int(eval_seed), "episode_steps": int(pair.episode_steps),
                   "obs_level": pair.plant.obs_level, "mismatch": pair.mismatch,
                   "device_platform": dev.platform, "device_kind": getattr(dev, "device_kind", str(dev)),
                   "jax_version": jax.__version__},
        "ledger": ledger,
        "summary": {"wall_time_s": wall, "steps_per_sec": total_sim / max(wall, 1e-9),
                    "final_return": final["eval_mean_return"],
                    "best_return": max(e["eval_mean_return"] for e in [*evals, final])},
        "curves": curves,
        "eval": final,
    }


def main(argv=None) -> dict:
    """Command line: train, evaluate and write metrics.json."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, help=f"one of {available()}")
    ap.add_argument("--algo", required=True, help=f"one of {sorted(_ALGOS)}")
    ap.add_argument("--budget", type=int, required=True, help="plant steps the learner may take")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--twin-steps", type=int, default=None, help="twin-step allowance (twin-based learners)")
    ap.add_argument("--eval-episodes", type=int, default=256)
    ap.add_argument("--eval-seed", type=int, default=99_999)
    ap.add_argument("--num-checkpoints", type=int, default=10)
    ap.add_argument("--override", default="{}", help="JSON dict of learner config overrides")
    ap.add_argument("--env-kwargs", default="{}", help="JSON dict passed to the pair factory")
    ap.add_argument("--matmul-precision", default="highest", choices=("highest", "default"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--import", dest="modules", action="append", default=[], help="module that registers your own environment or method")
    a = ap.parse_args(argv)
    from ..envs import import_modules
    import_modules(a.modules)
    if a.matmul_precision == "highest":
        jax.config.update("jax_default_matmul_precision", "highest")
    ov = {k: (tuple(v) if isinstance(v, list) else v) for k, v in json.loads(a.override).items()}
    out = run(a.env, a.algo, a.budget, a.seed, twin_steps=a.twin_steps, eval_episodes=a.eval_episodes,
              eval_seed=a.eval_seed, num_checkpoints=a.num_checkpoints, overrides=ov,
              env_kwargs=json.loads(a.env_kwargs))
    out["config"]["matmul_precision"] = a.matmul_precision
    print(json.dumps({"ledger": out["ledger"], "summary": out["summary"], "eval": out["eval"]}, indent=1))
    if a.out_dir:
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        (Path(a.out_dir) / "metrics.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    from physical_gym.mbrl.train import main as command
    command()

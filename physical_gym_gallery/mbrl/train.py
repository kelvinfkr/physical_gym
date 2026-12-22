"""Unified command line of the model-based benchmark.

    python -m physical_gym_gallery.mbrl.train --env toy-tank-v0 --algo shac --budget 0 --seed 0
    python -m physical_gym_gallery.mbrl.train --env toy-tank-v0 --algo ppo  --budget 100000 --seed 0

``--budget`` is the number of *plant* steps the learner may take; nothing else touches the plant
during learning. The run writes ``metrics.json`` with the same top-level layout as
``physical_gym_gallery.train.ppo`` (``config``, ``summary``, ``curves``, ``eval``) plus a ``ledger``:

    ledger.real_steps    plant steps actually taken by the learner (<= budget, asserted)
    ledger.twin_steps    steps taken in the mechanistic twin
    ledger.model_steps   steps imagined in a learned model

``curves.timesteps`` counts plant steps; ``curves.eval_mean_return`` etc. are referee scores of the
checkpoints on a fixed set of plant episodes (seed ``--eval-seed``), which the learner never sees.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .common import policy_act
from .evaluate import make_evaluator, summarize
from .scenarios import available, make_pair

ALGOS = ("shac", "ppo")
TIER = {"shac": "T2", "ppo": "T0"}


def _tolist(x):
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(x, np.float64).ravel()]


def _eval_checkpoints(pair, act_fn, snaps, n_ckpt, episodes, eval_seed, flat_obs=True):
    ev = make_evaluator(pair, act_fn, episodes, flat_obs=flat_obs)
    key = jax.random.PRNGKey(eval_seed)
    return [summarize(ev(jax.tree.map(lambda x: x[c], snaps), key)) for c in range(n_ckpt)]


def run(env: str, algo: str, budget: int, seed: int, *, twin_steps: int = 1_000_000,
        eval_episodes: int = 256, eval_seed: int = 99_999, num_checkpoints: int = 10,
        overrides: dict | None = None, env_kwargs: dict | None = None) -> dict:
    """Train one learner under a plant-step budget and score its checkpoints. Returns the metrics dict."""
    if algo not in ALGOS:
        raise ValueError(f"--algo must be one of {ALGOS}")
    pair = make_pair(env, **(env_kwargs or {}))
    overrides = dict(overrides or {})
    key = jax.random.PRNGKey(seed)
    t0 = time.perf_counter()
    ledger = {"budget": int(budget), "real_steps": 0, "twin_steps": 0, "model_steps": 0}
    curves: dict = {}

    if algo == "shac":
        from .shac import SHACConfig, train_shac
        cfg = SHACConfig(num_checkpoints=num_checkpoints, **overrides)
        per_iter = cfg.num_envs * cfg.horizon
        if "iterations" not in overrides:
            cfg.iterations = max(num_checkpoints, twin_steps // per_iter)
        cfg.iterations -= cfg.iterations % cfg.num_checkpoints
        policy, snaps, m, usage = train_shac(pair, cfg, key)
        ledger["nonfinite_updates"] = usage["nonfinite_updates"]      # skipped updates are never silent
        jax.block_until_ready(policy)
        n_ckpt = cfg.num_checkpoints
        per_ckpt = cfg.iterations // n_ckpt
        ledger["twin_steps"] = cfg.iterations * per_iter
        curves["timesteps"] = [0] * n_ckpt     # zero-shot: no plant step is used for learning
        curves["twin_steps"] = [(c + 1) * per_ckpt * per_iter for c in range(n_ckpt)]
        curves["train_grad_norm"] = _tolist(m["grad_norm"])
        curves["train_mean_step_reward_twin"] = _tolist(m["mean_step_reward"])
        curves["train_grad_finite"] = [bool(b) for b in np.asarray(m["grad_finite"])]
        act = lambda pp, o, k: policy_act(pp, o, k, True)
        flat = True
    else:  # ppo, model-free reference on the plant, same wrapper and action interface
        from ..train.ppo import PPOConfig, train_ppo
        cfg = PPOConfig(seed=seed, total_timesteps=int(budget), gamma=pair.gamma, **overrides)
        while cfg.num_envs * cfg.num_steps > budget and cfg.num_steps > 8:
            cfg.num_steps //= 2
        while cfg.num_envs * cfg.num_steps > budget and cfg.num_envs > 1:
            cfg.num_envs //= 2
        if cfg.num_envs * cfg.num_steps > budget:
            raise ValueError("budget too small for one PPO update")
        trained, _, hist = train_ppo(pair.plant, (), cfg)
        ledger["real_steps"] = hist["config"]["actual_timesteps"]
        curves.update({"train_" + k: v for k, v in hist["curves"].items() if k != "timesteps"})
        curves["train_timesteps"] = hist["curves"]["timesteps"]
        from ..train.ppo import build_agent_spec
        ac, _ = build_agent_spec(pair.plant, (), cfg)
        snaps = jax.tree.map(lambda x: x[None], trained)
        n_ckpt = 1
        curves["timesteps"] = [ledger["real_steps"]]

        def act(pp, o, k):
            dp, _ = ac.actor_step(pp.actor, pp.obs_rms, (), ac.obs_flattener(o), False)
            return ac.action_adapter.mode(dp)
        flat = False

    wall = time.perf_counter() - t0
    if ledger["real_steps"] > budget:
        raise RuntimeError(f"learner took {ledger['real_steps']} plant steps, budget {budget}")
    evals = _eval_checkpoints(pair, act, snaps, n_ckpt, eval_episodes, eval_seed, flat_obs=flat)
    for k in ("eval_mean_return", "eval_cvar5_return", "eval_violation_rate", "eval_mean_length"):
        curves[k] = [e[k] for e in evals]
    dev = jax.devices()[0]
    cfg_d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(cfg).items()}
    total_sim = ledger["real_steps"] + ledger["twin_steps"] + ledger["model_steps"]
    return {
        "config": {**cfg_d, "env_name": env, "algo": algo, "tier": TIER[algo], "seed": int(seed),
                   "budget": int(budget), "gamma": pair.gamma, "reward_scale": pair.reward_scale,
                   "eval_seed": int(eval_seed), "episode_steps": int(pair.episode_steps),
                   "obs_level": pair.plant.obs_level, "mismatch": pair.mismatch,
                   "device_platform": dev.platform, "device_kind": getattr(dev, "device_kind", str(dev)),
                   "jax_version": jax.__version__},
        "ledger": ledger,
        "summary": {"wall_time_s": wall, "steps_per_sec": total_sim / max(wall, 1e-9),
                    "final_return": evals[-1]["eval_mean_return"],
                    "best_return": max(e["eval_mean_return"] for e in evals)},
        "curves": curves,
        "eval": evals[-1],
    }


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, help=f"one of {available()}")
    ap.add_argument("--algo", required=True, choices=ALGOS)
    ap.add_argument("--budget", type=int, required=True, help="plant steps the learner may take")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--twin-steps", type=int, default=1_000_000, help="twin steps for --algo shac")
    ap.add_argument("--eval-episodes", type=int, default=256)
    ap.add_argument("--eval-seed", type=int, default=99_999)
    ap.add_argument("--num-checkpoints", type=int, default=10)
    ap.add_argument("--override", default="{}", help="JSON dict of learner config overrides")
    ap.add_argument("--env-kwargs", default="{}", help="JSON dict passed to the pair factory")
    ap.add_argument("--matmul-precision", default="highest", choices=("highest", "default"))
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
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
    main()

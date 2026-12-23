# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Score a policy on whole episodes."""
from __future__ import annotations

import warnings

import jax
import numpy as np

from .compat.functional import RandomizeParams, Wrapper
from .core.env import Env
from .core.registry import make
from .core.rollout import as_policy, rollout, with_own_keys
from .device import full_precision
from .envs import episode_steps
from .envs.entry import check_precision, entry


@full_precision
def evaluate(env: Env | str, policy, *, seed: int = 1000, episodes: int = 64, params=None, policy_params=None,
             max_steps: int | None = None, obs: str | None = None) -> dict:
    """Run `episodes` independent episodes to their end and return summary statistics.

    Every episode has its own instance of the plant, drawn with `env.sample_params` (pass `params` for a
    fixed instance). The same seed gives every policy the same instances, initial states and
    disturbances, so results can be compared pairwise through `returns`. Do not score with a seed that was used for training or tuning;
    `learn` starts at 0, this function at 1000. Matrix products have full 32 bit precision, as in
    training, unless you have chosen a precision yourself (`device.full_precision`).
      obs             what the policy sees, if `env` is a name: None (the readings) or "belief" (plus the reconstructed state)
      worst_5pct      mean return of the worst 5% of the episodes
      violation_rate  share of episodes in which each limit in info["violations"] was broken
      max_steps       ends every episode after so many steps; `complete` is then False, and the returns are those of a part of the task
      scored_on       "plant" or "twin": a score in the twin says how a policy does in the model, not in the system. It comes with a warning
    """
    if isinstance(env, str):
        from .assim import make as with_estimator
        check_precision(env)
        env = make(env) if obs is None else with_estimator(env, obs=obs)
    elif obs is not None:
        raise ValueError("obs needs the name of an environment, not an instance")
    inner = env.env if isinstance(env, RandomizeParams) else env             # drawing the instances is what happens here anyway
    if isinstance(inner, Wrapper):
        raise ValueError(f"evaluate plays the environment itself and would ignore {type(inner).__name__} without a word: "
                         "pass env.unwrapped or the name of the environment, and put what the wrapper does into the policy")
    env = getattr(env, "core", env)
    if getattr(env, "is_surrogate", False) or getattr(getattr(env, "env", None), "is_surrogate", False):
        raise ValueError("scores come from the plant: the physics of this environment is a trained network. To test the network itself use check_surrogate")
    env = entry(env)
    role = getattr(env.unwrapped, "role", "plant")
    if role == "twin":
        warnings.warn(f"{env.name} is a twin: this score is not that of the plant", stacklevel=2)
    key = jax.random.PRNGKey(seed)
    nominal, limit = env.default_params(), episode_steps(env)
    steps = min(int(max_steps or limit), limit)
    batched = params is None and hasattr(env, "sample_params")
    if batched:
        params = jax.vmap(env.sample_params)(jax.random.split(jax.random.fold_in(key, 1), episodes))
    elif params is None:
        params = nominal
    traj, _ = rollout(env, params, with_own_keys(as_policy(policy)), key, steps, episodes,
                      policy_params=policy_params, auto_reset=False, batched_params=batched)
    active = ~np.asarray(traj.info["frozen"])
    returns = (np.asarray(traj.reward, np.float64) * active).sum(0)
    tail = max(1, int(np.ceil(0.05 * episodes)))
    return {"return_mean": float(returns.mean()), "return_std": float(returns.std()),
            "worst_5pct": float(np.sort(returns)[:tail].mean()),
            "violation_rate": {k: float((np.asarray(v, bool) & active).any(0).mean())
                               for k, v in traj.info.get("violations", {}).items()},
            "costs_per_episode": {k: float((np.asarray(v, np.float64) * active).sum(0).mean())
                                  for k, v in traj.info.get("costs", {}).items()},
            "length_mean": float(active.sum(0).mean()), "episodes": episodes, "seed": seed, "scored_on": role, "complete": steps == limit,
            "returns": returns}

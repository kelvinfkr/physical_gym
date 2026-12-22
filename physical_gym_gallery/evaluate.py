"""Score a policy on whole episodes."""
from __future__ import annotations

import jax
import numpy as np

from .core.env import Env
from .core.registry import make
from .core.rollout import as_policy, rollout
from .envs import episode_steps


def evaluate(env: Env | str, policy, *, seed: int = 0, episodes: int = 64, params=None, policy_params=None,
             max_steps: int | None = None) -> dict:
    """Run `episodes` independent episodes to their end and return summary statistics.

    Every episode has its own instance of the plant, drawn with `env.sample_params` (pass `params` for a
    fixed instance). The same seed gives every policy the same instances, initial states and
    disturbances, so results can be compared pairwise through `returns`.
      worst_5pct      mean return of the worst 5% of the episodes
      violation_rate  share of episodes in which each limit in info["violations"] was broken
    """
    env = make(env) if isinstance(env, str) else getattr(env, "core", env)
    key = jax.random.PRNGKey(seed)
    nominal = env.default_params()
    batched = params is None and hasattr(env, "sample_params")
    if batched:
        params = jax.vmap(env.sample_params)(jax.random.split(jax.random.fold_in(key, 1), episodes))
    elif params is None:
        params = nominal
    traj, _ = rollout(env, params, as_policy(policy), key, int(max_steps or episode_steps(nominal)), episodes,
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
            "length_mean": float(active.sum(0).mean()), "episodes": episodes, "seed": seed, "returns": returns}

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Model-free reference (tier T0): the PPO of this package trained directly on the plant, through the
same sealed wrapper and the same flat action interface as the model-based learners."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

from ..train.ppo import PPOConfig, build_agent_spec, train_ppo
from ..device import full_precision

__all__ = ["PPOConfig", "train", "make_act"]


def _fit(cfg: PPOConfig, pair, budget: int) -> PPOConfig:
    """Shrink the rollout so that at least one update fits into the budget."""
    cfg = dataclasses.replace(cfg, total_timesteps=int(budget), gamma=pair.gamma)
    while cfg.num_envs * cfg.num_steps > budget and cfg.num_steps > 8:
        cfg = dataclasses.replace(cfg, num_steps=cfg.num_steps // 2)
    while cfg.num_envs * cfg.num_steps > budget and cfg.num_envs > 1:
        cfg = dataclasses.replace(cfg, num_envs=cfg.num_envs // 2)
    if cfg.num_envs * cfg.num_steps > budget:
        raise ValueError("budget too small for one PPO update")
    return cfg


@full_precision
def train(pair, cfg: PPOConfig, key, budget: int):
    """``key`` starts the run; ``cfg.seed`` is not used."""
    cfg = _fit(cfg, pair, budget)
    trained, _, hist = train_ppo(pair.plant, (), cfg, key=key)
    real = int(hist["config"]["actual_timesteps"])
    metrics = {k: v for k, v in hist["curves"].items()}
    usage = {"real_steps": real, "num_checkpoints": 1, "checkpoint_real_steps": [real], "config": cfg}
    return trained, jax.tree.map(lambda x: x[None], trained), metrics, usage


def make_act(pair, cfg: PPOConfig, deterministic: bool = True):
    """Mean action; ``deterministic=False`` samples as in training. With a GRU: the interface with memory, as ``ppo_recurrent.make_act``."""
    ac, _ = build_agent_spec(pair.plant, (), cfg)
    if cfg.recurrent:
        def remember(pp, carry, obs, first, key):
            dp, carry = ac.actor_step(pp.actor, pp.obs_rms, carry, ac.obs_flattener(obs), first)
            return ac.action_adapter.mode(dp) if deterministic else ac.action_adapter.sample(dp, key), carry
        return remember, jnp.zeros((cfg.hidden_dim,), jnp.float32)

    def act(pp, obs, key):
        dp, _ = ac.actor_step(pp.actor, pp.obs_rms, (), ac.obs_flattener(obs), False)
        return ac.action_adapter.mode(dp) if deterministic else ac.action_adapter.sample(dp, key)

    return act, None

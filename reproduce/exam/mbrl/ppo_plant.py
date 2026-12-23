# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
from __future__ import annotations

import dataclasses

from ..train.ppo import PPOConfig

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

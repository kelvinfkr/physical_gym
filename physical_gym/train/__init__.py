# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""PPO, SAC and TD3 as compiled JAX programs.

Only depends on ``jax``, ``numpy``, and the Python standard library.
"""
from __future__ import annotations

from .networks import (
    ActorCritic,
    ActorParams,
    AdamState,
    AgentParams,
    CriticParams,
    DenseParams,
    GRUParams,
    RunningNormState,
    TrunkParams,
    adam_init,
    adam_update,
    clip_by_global_norm,
    rms_init,
    rms_normalize,
    rms_update,
)
from .spaces_util import ActionAdapter, DistParams, ObsFlattener, sanitize_array

_PPO_EXPORTS = frozenset({"PPOConfig", "build_agent_spec", "compute_gae", "evaluate_policy", "train_ppo"})

__all__ = [
    "ActionAdapter",
    "ActorCritic",
    "ActorParams",
    "AdamState",
    "AgentParams",
    "CriticParams",
    "DenseParams",
    "DistParams",
    "GRUParams",
    "ObsFlattener",
    "PPOConfig",
    "RunningNormState",
    "TrunkParams",
    "adam_init",
    "adam_update",
    "build_agent_spec",
    "clip_by_global_norm",
    "compute_gae",
    "evaluate_policy",
    "rms_init",
    "rms_normalize",
    "rms_update",
    "sanitize_array",
    "train_ppo",
]


def __getattr__(name: str):
    # Lazy import of .ppo avoids Python runpy RuntimeWarning when running
    # `python -m physical_gym.train.ppo`.
    if name in _PPO_EXPORTS:
        from . import ppo as _ppo
        return getattr(_ppo, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

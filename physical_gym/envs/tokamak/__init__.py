# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Tokamak: hold position, shape and current of a vertically unstable plasma with 18 coil supplies, 10,000 times a second.

Task, physics, validation and limits: docs/envs/tokamak.md.
"""
from .env import MISMATCH, TokamakEnv, TokamakParams, TokamakState, make_env

LEARNER_DEFAULTS = {"ppo": {"num_envs": 256, "num_steps": 32, "recurrent": False, "hidden_dim": 256, "ent_coef": 0.0, "num_minibatches": 8}}


def baselines(**options) -> dict:
    """Controllers of the environment with their tuned settings, by name; `options` as in `make_env`."""
    return make_env("plant", **options).baselines()


__all__ = ["MISMATCH", "TokamakEnv", "TokamakParams", "TokamakState", "baselines", "make_env"]

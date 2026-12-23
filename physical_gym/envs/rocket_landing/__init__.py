# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Landing of a returning rocket booster on a moving deck: six degrees of freedom, slosh, wind, waves, one landing burn.

Task, physics, validation and limits: docs/envs/rocket_landing.md. No data files.
"""
from .env import MISMATCH, RocketLandingEnv, RocketParams, RocketState, make_env
from .learner import learner_action, learner_view

LEARNER_DEFAULTS = {"ppo": {"num_envs": 1024, "num_steps": 64, "recurrent": False, "hidden_dim": 256, "ent_coef": 0.0, "num_minibatches": 8, "lr": 3e-4}}


def baselines(**options) -> dict:
    """Controllers with their tuned settings, by name; `options` as in `make_env`."""
    return make_env("plant", **options).baselines()


__all__ = ["MISMATCH", "RocketLandingEnv", "RocketParams", "RocketState", "baselines", "learner_action", "learner_view", "make_env"]

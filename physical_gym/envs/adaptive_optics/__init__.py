# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Adaptive optics: hold the image of a star sharp with a deformable mirror, 500 times a second.

Task, physics, validation and limits: docs/envs/adaptive_optics.md. Calibration of the mirror: data/ (CC BY 4.0 source).
"""
from .env import MISMATCH, AdaptiveOpticsEnv, AOParams, AOState, PlantInstance, TwinInstance, make_env

LEARNER_DEFAULTS = {"ppo": {"num_envs": 256, "num_steps": 32, "recurrent": False, "hidden_dim": 128, "ent_coef": 0.0, "num_minibatches": 8}}


def baselines(**options) -> dict:
    """Controllers of the environment with their tuned settings, by name; `options` as in `make_env`."""
    from . import lqg
    env = make_env("plant", **options)
    return {**env.baselines(), **{law: lqg.tuned(env, law) for law in ("lqg", "wiener")}}


__all__ = ["MISMATCH", "AOParams", "AOState", "AdaptiveOpticsEnv", "PlantInstance", "TwinInstance", "baselines", "make_env"]

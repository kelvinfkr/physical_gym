# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Fast charge of one LFP/graphite cell: electrochemical-thermal model with SEI growth and lithium plating.

Task, physics, validation and limits: docs/envs/battery_fastcharge.md. Fitted parameters: data/ (CC BY 4.0 source).
"""
from .env import MISMATCH, BatteryFastChargeEnv, Cell, FastChargeParams, FastChargeState, make_env

LEARNER_DEFAULTS = {"ppo": {"num_envs": 256, "num_steps": 64, "recurrent": False, "hidden_dim": 128,
                            "ent_coef": 0.001, "num_minibatches": 8}}


def baselines() -> dict:
    return make_env("plant").baselines()


__all__ = ["MISMATCH", "BatteryFastChargeEnv", "Cell", "FastChargeParams", "FastChargeState", "baselines", "make_env"]

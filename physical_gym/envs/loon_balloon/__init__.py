# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Station keeping of a stratospheric balloon: no propulsion, only the choice of altitude, and winds that are measured at the balloon alone.

Task, physics, validation and limits: docs/envs/loon_balloon.md. Fitted parameters and eight boxes of real winds: data/ (sources in DATA_LICENSES.md).
"""

import jax.numpy as jnp

from .env import MISMATCH, LoonBalloonEnv, Params, State, features, make_env

LEARNER_DEFAULTS = {
    "ppo": {
        "num_envs": 2048,
        "num_steps": 96,
        "recurrent": False,
        "hidden_dim": 256,
        "lr": 5e-4,
        "gamma": 0.97,
        "gae_lambda": 0.95,
        "num_epochs": 4,
        "num_minibatches": 32,
        "ent_coef": 0.003,
    }
}  # for 20 million steps; one update takes 196,608
# planners in the twin, the best of 36 settings each; `scale` of a correction is an argument of `learn`: 0.435 for "cem", 0.169 for "mppi"
_PLAN = {"plan_over": "time", "hold": 1, "particles": 32, "stop_at_limit": True, "search_batch": 64, "base_in_plan": "held"}
LEARNER_DEFAULTS |= {
    "cem": {**_PLAN, "horizon": 24, "samples": 512, "elites": 51, "iterations": 6, "init_std": 1.0, "noise_beta": 1.0, "plan_gamma": 0.96},
    "cem_on_rule": {**_PLAN, "horizon": 48, "samples": 128, "elites": 12, "iterations": 4, "init_std": 1.5, "noise_beta": 2.0, "plan_gamma": 0.78},
    "mppi": {**_PLAN, "horizon": 48, "samples": 128, "iterations": 4, "init_std": 1.0, "temperature": 0.082, "plan_gamma": 0.96},
    "mppi_on_rule": {**_PLAN, "horizon": 96, "samples": 128, "iterations": 4, "init_std": 0.4, "temperature": 0.0259, "plan_gamma": 0.92},
}


def learner_view(obs):
    """What a neural policy should read: the observation of one balloon as 170 numbers of order one, winds turned towards the station."""
    return features(obs)


def controller_executed(memory, action):
    """Memory of a controller that runs the flight computer, after `action` was flown in place of its own; one balloon, no batch axis."""
    if not (isinstance(memory, tuple) and len(memory) == 3):  # no flight computer inside: the environment runs it, or none is used
        return memory
    belief, last, inner = memory
    return belief, jnp.reshape(action, last.shape), inner


def baselines(**options) -> dict:
    """Controllers of the environment with their tuned settings, by name; `options` as in `make_env`."""
    return make_env("plant", **options).baselines()


__all__ = ["MISMATCH", "LoonBalloonEnv", "Params", "State", "baselines", "controller_executed", "learner_view", "make_env"]

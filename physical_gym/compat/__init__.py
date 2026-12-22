# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Gymnasium-style use of every physical_gym environment, on the accelerator.

    from physical_gym.compat import make, make_vec, rollout

    env, params = make("Pendulum-v1")                       # one environment, pure functions
    obs, state = env.reset(key, params)
    obs, state, reward, terminated, truncated, info = env.step(key, state, action, params)

    envs, params = make_vec("Pendulum-v1", num_envs=4096)   # batched, auto-resetting
    model, mparams = make("Pendulum-v1", role="twin")       # mechanistic model to plan with
    plan = rollout(model, state, actions, mparams)          # differentiable open-loop simulation

`GymnasiumEnv` and `GymnasiumVectorEnv` (NumPy in and out, need the optional package `gymnasium`)
are imported only when asked for. See docs/api.md.
"""
from .functional import FunctionalEnv, RandomizeParams, VecEnv, Wrapper, make, make_vec, twin_id
from .model import Rollout, model_state, rollout, rollout_return, rollout_value_and_grad
from .wrappers import (Autoreset, ClipAction, FlattenObservation, NormalizeObservation, NormalizeReward,
                       RecordEpisodeStatistics, RescaleAction, RunningMeanStd, TimeLimit)

_OPTIONAL = ("GymnasiumEnv", "GymnasiumVectorEnv", "register_gymnasium", "to_gymnasium_space")

__all__ = ["FunctionalEnv", "RandomizeParams", "VecEnv", "Wrapper", "make", "make_vec", "twin_id",
           "Rollout", "model_state", "rollout", "rollout_return", "rollout_value_and_grad",
           "Autoreset", "ClipAction", "FlattenObservation", "NormalizeObservation", "NormalizeReward",
           "RecordEpisodeStatistics", "RescaleAction", "RunningMeanStd", "TimeLimit"]


def __getattr__(name):
    if name in _OPTIONAL:
        from . import gymnasium_adapter
        return getattr(gymnasium_adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

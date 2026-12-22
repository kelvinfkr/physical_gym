# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Plant / twin pairs.

    pair = make_pair("toy-tank-v1")
    pair.plant         # Plant (sealed; per-episode instance drawn at reset)
    pair.twin          # mechanistic model, same observation and action spaces as the plant
    pair.twin_sample   # key -> twin params (prior; never the plant's numbers)
    pair.mismatch      # registered list of differences between plant and twin
    pair.violations    # referee: full info -> {name: bool}

Every environment of the package has a pair; `register_pair` adds your own.
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax.numpy as jnp

from ..core.registry import make
from .lq import LQEnv
from .plant import ContinuousAction, Plant


class Pair(NamedTuple):
    """A sealed plant, its twin and what a learner may know about the task."""
    name: str
    plant: Plant
    twin: Any                  # ContinuousAction-wrapped Env
    twin_sample: Callable      # key -> params
    mismatch: dict
    violations: Callable       # full plant info -> dict of bool
    differentiable: bool
    gamma: float               # discount used by learners (the score is the undiscounted return)
    episode_steps: int         # time limit of one episode
    reward_scale: float = 1.0  # learners see reward * reward_scale; scores use the raw reward


_PAIRS: dict[str, Callable[..., Pair]] = {}


def register_pair(name: str, factory: Callable[..., Pair]) -> None:
    """Make a pair available to the learners under `name`."""
    _PAIRS[name] = factory


def make_pair(name: str, **kw) -> Pair:
    """The pair registered under `name`; options go to its factory."""
    if name not in _PAIRS:
        raise KeyError(f"no plant/twin pair for {name!r}; available: {sorted(_PAIRS)}")
    return _PAIRS[name](**kw)


def available() -> list[str]:
    """Names of all pairs."""
    return sorted(_PAIRS)


# ---- environments of the package ---------------------------------------------------------------
REWARD_SCALE = {"Pendulum-v1": 0.1, "adaptive-optics-v1": 0.1, "adaptive-optics-modal14-v1": 0.1}


def _registered_pair(name: str, obs_level: str | None = None, **kw) -> Pair:
    """Plant and twin of one task: spaces, reward and episode length are the same, the physics is not.

    obs_level: None, the default of the environment; "sensors"; or "belief", the readings plus the state that the
    estimator of the environment, built from the twin, reconstructs from them (options as in ``assim.make``)."""
    from ..envs import FULLY_OBSERVED, episode_steps, mismatch, training_twin, twin_name

    def build(which, **options):
        if obs_level in (None, "sensors", "sensors_ideal", "full"):
            return make(which, **options, **({} if obs_level is None else {"obs_level": obs_level}))
        from ..assim import make as with_estimator
        return with_estimator(which, obs=obs_level, **options)

    plant, twin = build(name, **kw), build(twin_name(name), **kw)
    smooth = build(twin_name(name), **{**kw, **training_twin(name)})     # model used for learning
    sealed = Plant(ContinuousAction(plant), plant.sample_params, allow_oracle=name in FULLY_OBSERVED)
    return Pair(name, sealed, ContinuousAction(smooth), twin.sample_params, mismatch(name),
                lambda info: info.get("violations", {}), bool(twin.differentiable),
                float(getattr(plant, "gamma", 0.99)), episode_steps(plant.default_params()),
                float(getattr(plant, "reward_scale", REWARD_SCALE.get(name, 1.0))))


def _register_environments() -> None:
    import functools

    from ..envs import FULLY_OBSERVED, PLANTS, RENAMED

    for name in (*PLANTS, *FULLY_OBSERVED):
        register_pair(name, functools.partial(_registered_pair, name))
    for old, name in RENAMED.items():
        register_pair(old, functools.partial(_registered_pair, name))


_register_environments()


# ---- linear-quadratic check problem ----------------------------------------------------------
def _lq_pair(mismatch: float = 0.0, sigma: float = 0.0) -> Pair:
    env = LQEnv()
    base = env.default_params()._replace(sigma=jnp.float32(sigma))
    twin_p = base._replace(A=base.A * (1.0 + mismatch))
    mm = {"A": {"plant": "nominal", "twin": f"nominal * (1 + {mismatch})", "kind": "parameter"}}
    return Pair("lq-v0", Plant(ContinuousAction(env), lambda key: base), ContinuousAction(LQEnv()),
                lambda key: twin_p, mm, lambda info: info["violations"], True, 0.99, 64, 0.1)


register_pair("lq-v0", _lq_pair)

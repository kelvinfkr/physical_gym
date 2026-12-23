# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Plant / twin pairs.

    pair = make_pair("toy-tank-v1")
    pair.plant         # Plant (sealed; per-episode instance drawn at reset)
    pair.twin          # mechanistic model, same observation and action spaces as the plant
    pair.twin_sample   # key -> twin params (prior; never the plant's numbers)
    pair.mismatch      # registered list of differences between plant and twin
    pair.violations    # referee: full info -> {name: bool}

Every environment has a pair, those added with `register_env` too; `register_pair` is for a task without an environment of that kind.
"""
from __future__ import annotations

import copy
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
    return pair_factory(name)(**kw)


def pair_factory(name: str) -> Callable[..., Pair]:
    """What `make_pair` calls."""
    if name not in _PAIRS:
        _register_environments()
    if name not in _PAIRS:
        raise KeyError(f"no plant/twin pair for {name!r}; available: {sorted(_PAIRS)}")
    return _PAIRS[name]


def available() -> list[str]:
    """Names of all pairs."""
    _register_environments()
    return sorted(_PAIRS)


# ---- environments of the package ---------------------------------------------------------------
REWARD_SCALE = {"Pendulum-v1": 0.1, "adaptive-optics-v1": 0.1, "adaptive-optics-modal14-v1": 0.1,
                "rocket-landing-v1": 0.1, "tokamak-v2": 0.01, "tokamak-lsn-v2": 0.01}


def _registered_pair(name: str, obs_level: str | None = None, **kw) -> Pair:
    """Plant and twin of one task: spaces, reward and episode length are the same, the physics is not.

    obs_level: None, the default of the environment; "sensors"; or "belief", the readings plus the state that the
    estimator of the environment, built from the twin, reconstructs from them (options as in ``assim.make``)."""
    from ..envs import FULLY_OBSERVED, episode_steps, mismatch, twin_name
    from ..envs.entry import check_precision

    if "role" in kw:
        raise ValueError("the pair sets the roles of plant and twin: leave out role")
    check_precision(name)

    def build(which, **options):
        if obs_level in (None, "sensors", "sensors_ideal", "full"):
            return make(which, **options, **({} if obs_level is None else {"obs_level": obs_level}))
        from ..assim.wrapper import build as with_estimator
        return with_estimator(which, obs=obs_level, **options)

    plant, twin = build(name, **kw), build(twin_name(name), **kw)
    sealed = Plant(ContinuousAction(plant), plant.sample_params, allow_oracle=name in FULLY_OBSERVED)
    return Pair(name, sealed, ContinuousAction(twin), twin.sample_params, mismatch(name),
                lambda info: info.get("violations", {}), bool(twin.differentiable),
                float(getattr(plant, "gamma", 0.99)), episode_steps(plant),
                float(getattr(plant, "reward_scale", REWARD_SCALE.get(name, 1.0))))


def _register_environments() -> None:
    """A pair for every environment that has none yet, those of `register_env` included."""
    import functools

    from ..envs import FULLY_OBSERVED, PLANTS, RENAMED

    for name, now in (*((n, n) for n in (*PLANTS, *FULLY_OBSERVED)), *RENAMED.items()):
        if name not in _PAIRS:
            register_pair(name, functools.partial(_registered_pair, now))



# ---- linear-quadratic check problem ----------------------------------------------------------
def _lq_pair(mismatch: float = 0.0, sigma: float = 0.0) -> Pair:
    env = LQEnv()
    base = env.default_params()._replace(sigma=jnp.float32(sigma))
    twin_p = base._replace(A=base.A * (1.0 + mismatch))
    mm = {"A": {"plant": "nominal", "twin": f"nominal * (1 + {mismatch})", "kind": "parameter"}}
    return Pair("lq-v0", Plant(ContinuousAction(env), lambda key: base), ContinuousAction(LQEnv()),
                lambda key: twin_p, mm, lambda info: info["violations"], True, 0.99, 64, 0.1)


register_pair("lq-v0", _lq_pair)


def smooth_costs(env, on: bool):
    """The same twin, wrappers included, with the smoothed indicator costs of its environment switched on or off (attribute ``smooth``);
    ``env`` itself where the environment has no such switch. On: only for methods that differentiate the twin. Every other method, and
    every score, uses the costs of the environment."""
    if "smooth" in env.__dict__:
        if env.smooth == on:
            return env
        out = copy.copy(env)
        out.smooth = on
        return out
    inner = env.__dict__.get("env")
    if inner is None or (new := smooth_costs(inner, on)) is inner:
        return env
    out = copy.copy(env)
    out.env = new
    return out


def costs_with_gradients(env):
    """The twin as `pg.learn` gives it to SHAC: `smooth_costs`, and a reward with a jump in the distance (`smooth_edge_km`) smoothed by the width that its
    environment names in `EDGE_FOR_GRADIENTS_KM`. The official runs of SHAC on the balloon had the jump: `reproduce` uses `smooth_costs` alone."""
    env = smooth_costs(env, True)
    layers = [env]
    while "env" in layers[-1].__dict__:
        layers.append(layers[-1].env)
    inner = layers.pop()
    if getattr(inner, "smooth_edge_km", None) != 0.0:
        return env
    out = copy.copy(inner)
    out.smooth_edge_km, out.changes_reward = inner.EDGE_FOR_GRADIENTS_KM, True
    for layer in reversed(layers):
        layer = copy.copy(layer)
        layer.env, out = out, layer
    return out

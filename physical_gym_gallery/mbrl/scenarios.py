"""Plant / twin pairs.

    pair = make_pair("toy-tank-v0")
    pair.plant         # Plant (sealed; per-episode instance drawn at reset)
    pair.twin          # mechanistic model, same observation and action spaces as the plant
    pair.twin_sample   # key -> twin params (prior; never the plant's numbers)
    pair.mismatch      # registered list of differences between plant and twin
    pair.violations    # referee: full info -> {name: bool}

Every environment of the gallery has a pair; `register_pair` adds your own.
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.registry import make
from .lq import LQEnv
from .plant import ContinuousAction, Plant


class Pair(NamedTuple):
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
    _PAIRS[name] = factory


def make_pair(name: str, **kw) -> Pair:
    if name not in _PAIRS:
        raise KeyError(f"no plant/twin pair for {name!r}; available: {sorted(_PAIRS)}")
    return _PAIRS[name](**kw)


def available() -> list[str]:
    return sorted(_PAIRS)


# ---- environments of the gallery ---------------------------------------------------------------
def _registered_pair(name: str, **kw) -> Pair:
    """Plant and twin of `<name>-v0`: spaces, reward and episode length are the same, the physics is not."""
    from ..envs import mismatch

    plant, twin = make(name, **kw), make(name.replace("-v0", "-twin-v0"), **kw)
    return Pair(name, Plant(ContinuousAction(plant), plant.sample_params), ContinuousAction(twin),
                twin.sample_params, mismatch(name), lambda info: info.get("violations", {}),
                bool(twin.differentiable), float(getattr(plant, "gamma", 0.99)), int(plant.default_params().horizon),
                float(getattr(plant, "reward_scale", 1.0)))


def _register_gallery() -> None:
    import functools

    from ..envs import PLANTS

    for name in PLANTS:
        register_pair(name, functools.partial(_registered_pair, name))


_register_gallery()


# ---- linear-quadratic check problem ----------------------------------------------------------
def _lq_pair(mismatch: float = 0.0, sigma: float = 0.0) -> Pair:
    env = LQEnv()
    base = env.default_params()._replace(sigma=jnp.float32(sigma))
    twin_p = base._replace(A=base.A * (1.0 + mismatch))
    mm = {"A": {"plant": "nominal", "twin": f"nominal * (1 + {mismatch})", "kind": "parameter"}}
    return Pair("lq-v0", Plant(ContinuousAction(env), lambda key: base), ContinuousAction(LQEnv()),
                lambda key: twin_p, mm, lambda info: info["violations"], True, 0.99, 64, 0.1)


register_pair("lq-v0", _lq_pair)

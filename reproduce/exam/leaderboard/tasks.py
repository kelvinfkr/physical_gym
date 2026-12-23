# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Construct the plant and twin for a benchmark row."""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

import physical_gym as pg

from physical_gym.core.env import Env
from physical_gym.core.rollout import Policy
from physical_gym.mbrl.plant import ContinuousAction, Plant
from physical_gym.mbrl.scenarios import Pair
from physical_gym.leaderboard.protocol import PROTOCOL
from .settings import SETTINGS

OBS = ("sensors", "belief", "full")
TRUE_STATE = ("oracle", "oracle_mpc")       # reference policies that read the true state: true-state references, never ranked


@dataclass
class Task:
    pair: Pair
    obs: str = "sensors"
    baselines: dict[str, Any] = field(default_factory=dict)      # finished policies
    baseline_info: dict[str, dict] = field(default_factory=dict)
    tunable: dict[str, tuple[Callable, list[dict]]] = field(default_factory=dict)
    """name -> (build(**candidate) -> Policy, candidates); tuned by the runner on the twin."""

    gamma: dict = None
    """{"default", "alternative", "source", "reason"}; the only discounts a learner is run with."""

    shown: Plant | None = None
    """The plant that a reference with the true state plays, instead of the environment's own; same instances."""

    def __post_init__(self):
        if self.gamma is None:
            self.gamma = derived_gamma(self.pair.episode_steps)
        self.pair = self.pair._replace(gamma=self.gamma["default"])

    @property
    def name(self):
        return self.pair.name

    @property
    def horizon(self):
        return int(self.pair.episode_steps)

    @property
    def raw_plant(self) -> Plant:
        """The plant with the environment's own action pytree (for the baselines). Same instances."""
        if self.shown is not None:
            return self.shown
        p = self.pair.plant
        return Plant(p._env.env, p._sample, allow_oracle=self.obs == "full")

    @property
    def raw_twin(self) -> Plant:
        return Plant(self.pair.twin.env, self.pair.twin_sample, allow_oracle=self.obs == "full")


def derived_gamma(horizon: int) -> dict:
    a, b = (1 - 1 / (f * int(horizon)) for f in PROTOCOL["gamma_horizon_factors"])
    return {"default": a, "alternative": b, "source": "derived",
            "reason": f"effective horizon 1 / (1 - gamma) of one and three episodes of {int(horizon)} steps"}


def declared_gamma(env: Env, horizon: int, name: str = "") -> dict:
    keys, source = ("gamma", "gamma_alternative", "gamma_reason"), "declared by the environment"
    g, alt, why = (getattr(env, k, SETTINGS.get(name, {}).get(k)) for k in keys)
    if g is None and name in SETTINGS:
        (g, alt, why), source = (SETTINGS[name][k] for k in keys), "set for this environment"
    if g is None:
        return derived_gamma(horizon)
    why = why or SETTINGS.get(name, {}).get("gamma_reason")
    if alt is None or not why:
        raise SystemExit(f"{env.name} declares gamma but not gamma_alternative and gamma_reason")
    return {"default": float(g), "alternative": float(alt), "source": source, "reason": str(why)}


def constant_policy(action, act_dim: int) -> Policy:
    u = np.broadcast_to(np.asarray(action, np.float32), (act_dim,))
    return Policy(lambda pp, c, obs, first, key: (jnp.broadcast_to(jnp.asarray(u), (first.shape[0], act_dim)), c), lambda n: ())


def uniform_policy(act_dim: int) -> Policy:
    """Uniform over the action set of the learners, ``[-1, 1]^d``."""
    return Policy(lambda pp, c, obs, first, key: (
        jax.random.uniform(key, (first.shape[0], act_dim), minval=-1.0, maxval=1.0), c), lambda n: ())


def horizon_of(env: Env) -> int:
    p = env.default_params()
    for obj in (p, env, getattr(env, "config", None)):
        for k in ("horizon", "episode_steps", "max_steps"):
            v = getattr(obj, k, None)
            if v is not None and not callable(v):
                return int(np.asarray(v))
    raise ValueError(f"{env.name}: cannot find the episode length (params.horizon or env.horizon)")


def load_task(name: str, obs: str = "sensors", *, shac=False) -> Task:
    if obs not in OBS:
        raise ValueError(f"obs must be one of {OBS}")
    special = SETTINGS[name]
    twin_name = special.get("twin_name", pg.envs.twin_name(name))
    plant = pg.make(name, obs=obs)[0].core
    twin = pg.make(twin_name, obs=obs)[0].core
    if name.startswith("tokamak-") and not shac:
        from ..runs import tokamak_solver
        twin.unwrapped._equilibrium = tokamak_solver.step
    raw = plant.unwrapped
    sample = lambda env: getattr(env.unwrapped, "sample_params", None) or (lambda key: env.default_params())
    scale = float(getattr(raw, "reward_scale", special.get("reward_scale", 1.0)))
    pair = Pair(name, Plant(ContinuousAction(plant), sample(plant), allow_oracle=obs == "full"),
                ContinuousAction(twin), sample(twin), pg.mismatch(name), lambda i: i["violations"],
                bool(getattr(raw, "differentiable", False)), 0.99, horizon_of(raw), scale)
    base = {}
    if obs == "sensors":
        base = pg.baselines(name)
        if more := special.get("controllers_in"):
            base |= importlib.import_module(more).baselines(raw)
    elif obs == "full":
        base = {k: v for k, v in raw.baselines().items() if k in TRUE_STATE}
    return Task(pair, obs, base, gamma=declared_gamma(raw, pair.episode_steps, name))

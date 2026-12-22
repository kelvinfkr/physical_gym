# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Toy tank: hold a level with an outlet valve, seeing only a slow, late, noisy gauge.

A tutorial problem that exercises the whole interface in seconds on a laptop. It is not validated
against anything and is not part of the leaderboard.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ...core.rollout import Policy, random_policy
from .plant import TankEnv, TankParams, TankState

MISMATCH = {
    "valve_characteristic": {"plant": "outflow fraction = opening ** 1.6", "twin": "linear in opening",
                             "kind": "structural"},
    "inflow_mean_m3_s": {"plant": "U(0.0035, 0.0055) per episode", "twin": "U(0.0030, 0.0050) per episode",
                         "kind": "parameter"},
    "max_outflow_m3_s": {"plant": "U(0.0085, 0.0110) per episode", "twin": "U(0.0090, 0.0110) per episode",
                         "kind": "parameter"},
    "leak_max_m2.5_s": {"plant": 0.003, "twin": 0.002, "kind": "parameter"},
    "gauge_noise_m": {"plant": 0.03, "twin": 0.02, "kind": "parameter"},
}
"""Illustrative numbers: this is a tutorial environment, they have no external source."""

_RANGES = {"plant": {"inflow_mean": (0.0035, 0.0055), "max_outflow": (0.0085, 0.0110)},
           "twin": {"inflow_mean": (0.0030, 0.0050), "max_outflow": (0.0090, 0.0110)}}
_FIXED = {"plant": {"leak_max": 0.003, "noise_std": 0.03}, "twin": {"leak_max": 0.002, "noise_std": 0.02}}
AREA_M2 = 3.0
WORST_TRACKING = 0.25   # largest possible tracking cost of one step


class TankTwin(TankEnv):
    """The model: a linear valve. An overflow is charged the largest tracking cost for every step that is
    left, so that ending an episode early never pays."""
    name = "toy-tank-twin-v1"
    role = "twin"
    differentiable = True
    gamma = 0.99
    early_end_cost = WORST_TRACKING

    def _set(self, u):
        """Parameters at relative position u (in [0, 1]^2) of the per-episode ranges."""
        r = {k: jnp.float32(lo + (hi - lo) * x) for (k, (lo, hi)), x in zip(_RANGES[self.role].items(), u)}
        f = {k: jnp.float32(v) for k, v in _FIXED[self.role].items()}
        return super().default_params()._replace(area=jnp.float32(AREA_M2), **r, **f)

    def default_params(self):
        return self._set((0.5, 0.5))

    def sample_params(self, key):
        return self._set(jax.random.uniform(key, (2,)))

    def step(self, state, action, key, params):
        ns, obs, reward, done, info = super().step(state, action, key, params)
        return ns, obs, reward, done, dict(info, violations={"overflow": info["overflow"]})


class TankPlant(TankTwin):
    """The reference: the valve passes opening ** 1.6 of its capacity."""
    name = "toy-tank-v1"
    role = "plant"
    valve_exponent = 1.6

    def step(self, state, action, key, params):
        opening = jnp.clip(jnp.asarray(action["valve"], jnp.float32), 0.0, 1.0)
        flow = jnp.maximum(opening, 1e-6) ** self.valve_exponent
        ns, obs, reward, done, info = super().step(state, dict(action, valve=flow), key, params)
        ns = ns._replace(valve_last=opening)
        if "valve_last" in obs:
            obs = dict(obs, valve_last=opening)
        return ns, obs, reward, done, info


def make_env(role: str = "plant", obs_level: str = "sensors", **kw):
    """The tank as plant or twin; options as in `TankEnv`."""
    return {"plant": TankPlant, "twin": TankTwin}[role](obs_level=obs_level, **kw)


def rule_policy(bias: float = 0.6, gain: float = 2.0) -> Policy:
    """Proportional level control on the last gauge reading; never pays for an extra reading.
    `bias` and `gain` were chosen by a grid search on the plant (scripts/tune_toy_rule.py)."""
    def apply(theta, carry, obs, done, key):
        level = jnp.where(obs["level_valid"] > 0.5, obs["level"], 1.0)
        valve = jnp.clip(bias + gain * (level - 1.0), 0.0, 1.0)
        return {"valve": valve, "measure": jnp.zeros(valve.shape, jnp.int32)}, carry
    return Policy(apply, lambda n: ())


def baselines() -> dict:
    """Controllers of the tank by name."""
    from ...planning import twin_mpc
    plant = make_env("plant")
    return {"random": random_policy(plant, plant.default_params()), "rule": rule_policy(),
            "twin_mpc": twin_mpc(make_env("twin"))}


__all__ = ["MISMATCH", "TankParams", "TankPlant", "TankState", "TankTwin", "baselines", "make_env", "rule_policy"]

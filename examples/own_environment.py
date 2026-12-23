# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""An environment of your own, in one file outside the package: keep a room at 21 degrees C with a heater, reading a noisy thermometer.

    python examples/own_environment.py          # registers it, checks it, trains PPO on it for 10,000 steps, prints a table

The plant has a radiator that warms up slowly; the twin leaves it out and has another heat loss. That is all a twin is: the same task, another model.
The numbers are made up for this example.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

import physical_gym as pg
from physical_gym import spaces

TARGET_C = 21.0
MISMATCH = {"radiator": {"plant": "first-order lag of 15 min", "twin": "none", "kind": "structural", "source": "chosen"},
            "loss_w_k": {"plant": "U(150, 210) per episode", "twin": "U(120, 180) per episode", "kind": "parameter", "source": "chosen"}}


class Params(NamedTuple):
    """One room and one day."""
    loss_w_k: jax.Array
    outside_c: jax.Array
    horizon: jax.Array


class State(NamedTuple):
    """What the simulator knows; a policy sees only the readings."""
    t: jax.Array
    room_c: jax.Array
    radiator_w: jax.Array


class RoomEnv(pg.Env):
    """Twelve hours in steps of 5 minutes."""
    dt_s, differentiable, gamma = 300.0, True, 0.99
    obs_levels = ("sensors",)
    obs_level = "sensors"

    def __init__(self, role):
        self.role, self.name = role, {"plant": "own-room-v0", "twin": "own-room-twin-v0"}[role]
        self.loss_range = {"plant": (150.0, 210.0), "twin": (120.0, 180.0)}[role]

    def _params(self, u):
        lo, hi = self.loss_range
        return Params(jnp.float32(lo + (hi - lo) * u[0]), jnp.float32(-5.0 + 15.0 * u[1]), jnp.int32(144))

    def default_params(self):
        return self._params((0.5, 0.5))

    def sample_params(self, key):
        return self._params(jax.random.uniform(key, (2,)))

    def action_space(self, params):
        return spaces.Dict({"heater": spaces.Box(0.0, 6000.0, (), unit="W")})

    def observation_space(self, params):
        return spaces.Dict({"thermometer": spaces.Box(-jnp.inf, jnp.inf, (), unit="degC"), "time": spaces.Box(0.0, 1.0, (), unit="1")})

    def observe(self, state, params, key):
        return {"thermometer": state.room_c + 0.2 * jax.random.normal(key), "time": state.t / params.horizon}

    def privileged(self, state, params):
        return {"room_c": state.room_c, "radiator_w": state.radiator_w}

    def reset(self, key, params):
        k_room, k_obs = jax.random.split(key)
        state = State(jnp.int32(0), 15.0 + 4.0 * jax.random.uniform(k_room), jnp.float32(0.0))
        return state, self.observe(state, params, k_obs)

    def step(self, state, action, key, params):
        heater = jnp.clip(jnp.float32(action["heater"]), 0.0, 6000.0)
        lag = jnp.exp(-self.dt_s / 900.0) if self.role == "plant" else 0.0
        radiator = lag * state.radiator_w + (1.0 - lag) * heater
        room = state.room_c + self.dt_s / 2e6 * (radiator - params.loss_w_k * (state.room_c - params.outside_c))       # heat capacity 2 MJ/K
        state = State(state.t + 1, room, radiator)
        costs = {"comfort": 0.1 * (room - TARGET_C) ** 2, "energy": 0.02 * heater / 6000.0}
        done = state.t >= params.horizon
        info = {"costs": costs, "violations": {"below_17_c": (room < 17.0) & (state.t > 36)}, "truncated": done, "converged": jnp.bool_(True)}
        return state, self.observe(state, params, key), -sum(costs.values()), done, info


def make_env(role="plant", obs_level="sensors"):
    """The two entries of the registry."""
    if obs_level != "sensors":
        raise ValueError("this example has the readings only")
    return RoomEnv(role)


def baselines():
    """Controllers to compare with; "random" and "rule" are expected."""
    def thermostat(theta, memory, obs, first, key):
        return {"heater": jnp.clip(3000.0 + 1500.0 * (TARGET_C - obs["thermometer"]), 0.0, 6000.0)}, memory
    plant = make_env()
    return {"random": pg.core.random_policy(plant, plant.default_params()), "rule": pg.Policy(thermostat, lambda n: ())}


pg.register_env("own-room-v0", __name__, "room heating, an example")

if __name__ == "__main__":
    for check, outcome in pg.check_env("own-room-v0").items():
        print(f"{check:28s}{outcome}")
    print(pg.table(pg.compare("own-room-v0", {"PPO": dict(algo="ppo", num_envs=16, num_steps=64, num_minibatches=4)}, steps=10_000, seeds=2, episodes=64)))

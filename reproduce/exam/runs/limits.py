# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
from physical_gym.core.env import Wrapper
from physical_gym.mbrl.plant import Plant


class Priced(Wrapper):
    """Subtracts ``price`` times the environment's own violation costs from the reward (its indicator where it has no cost)."""

    def __init__(self, env, price: float):
        super().__init__(env)
        self.price = float(price)
        self.act_dim = env.act_dim

    def step(self, state, action, key, params):
        s, obs, r, d, info = self.env.step(state, action, key, params)
        extra = sum(info["costs"].get(k, v) for k, v in info["violations"].items())
        return s, obs, r - self.price * extra, d, info


def priced(pair, price: float):
    return pair._replace(plant=Plant(Priced(pair.plant._env, price), pair.plant._sample, allow_oracle=True), twin=Priced(pair.twin, price))

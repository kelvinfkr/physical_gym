# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""A learning method of your own, in one file outside the package: the cross-entropy method over the weights of a linear policy.

    python examples/own_algorithm.py            # registers it, checks it, compares it with PPO at 10,000 steps

A method is a module with `Config`, `train` and `make_act`. What it gets is a `pair`: `pair.plant`, the sealed system whose steps are counted, and
`pair.twin`, the model, free to use in any way. This one uses the plant only.
"""
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

import physical_gym as pg
from physical_gym.mbrl import VecPlant
from physical_gym.train.spaces_util import ObsFlattener


@dataclass
class Config:
    """Settings; `pg.learn(env, "linear_cem", steps=..., elites=4)` sets them."""
    population: int = 16
    elites: int = 4
    init_std: float = 0.5
    start: Any = None                 # `log["state"]` of an earlier training: go on from there


def _act(weights, obs):
    return jnp.tanh(weights[:, :-1] @ jnp.tanh(obs) + weights[:, -1])


def train(pair, cfg, key, steps):
    """-> (policy, policy with a leading checkpoint axis, training curves, what was used). At most `steps` steps of the plant."""
    if not 1 <= cfg.elites <= cfg.population <= steps:
        raise ValueError(f"needs 1 <= elites <= population <= steps, got {cfg.elites}, {cfg.population}, {steps}")
    plant = VecPlant(pair.plant, cfg.population)                                     # one plant per candidate, reset at the end of an episode
    see = ObsFlattener(plant.observation_space())
    length = min(pair.episode_steps, steps // cfg.population)
    generations = steps // (length * cfg.population)
    shape = (pair.plant.act_dim, see.dim + 1)

    def score(candidates, key):
        k_reset, k_steps = jax.random.split(key)

        def body(carry, k):
            state, obs, alive = carry
            state, obs, reward, done, _ = plant.step(state, jax.vmap(_act)(candidates, jax.vmap(see)(obs)), k)
            return (state, obs, alive & ~done), reward * alive
        return jax.lax.scan(body, (*plant.reset(k_reset), jnp.ones(cfg.population, bool)), jax.random.split(k_steps, length))[1].sum(0)

    def generation(search, key):
        mean, std = search
        k_draw, k_score = jax.random.split(key)
        candidates = mean + std * jax.random.normal(k_draw, (cfg.population, *shape))
        returns = score(candidates, k_score)
        best = candidates[jnp.argsort(-returns)[:cfg.elites]]
        return (best.mean(0), best.std(0) + 0.02), returns.mean()
    start = cfg.start or (jnp.zeros(shape), jnp.full(shape, cfg.init_std))
    search, curve = jax.jit(lambda s, ks: jax.lax.scan(generation, s, ks))(start, jax.random.split(key, generations))
    policy = search[0]
    used = generations * length * cfg.population
    return policy, policy[None], {"mean_return": curve}, {
        "real_steps": used, "num_checkpoints": 1, "checkpoint_real_steps": [used], "state": search}


def make_act(pair, cfg):
    """-> (function of one observation, initial memory or None). Actions lie in [-1, 1]; the package maps them to the units of the plant."""
    return (lambda policy, obs, key: _act(policy, obs)), None


pg.register_algo("linear_cem", __name__, "cross-entropy method over a linear policy")

if __name__ == "__main__":
    for check, outcome in pg.check_algo("linear_cem").items():
        print(f"{check:28s}{outcome}")
    print(pg.table(pg.compare("toy-tank-v1", {"linear CEM": "linear_cem", "PPO": "ppo"}, steps=10_000, seeds=2, episodes=64)))

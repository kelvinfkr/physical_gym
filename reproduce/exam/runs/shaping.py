# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Potential-based shaping of the training reward: F = gamma Phi(s') - Phi(s), Phi = 0 after a real end of the episode. Phi is the environment's ``training_potential``, which
uses only quantities that the instruments give as well. Scores, violations and tuning scores use the original reward; the
learning curve of a shaped run shows the shaped one.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

from physical_gym.core.env import Wrapper
from ..leaderboard.learners import Learner
from physical_gym.mbrl.plant import Plant


class Shaped(Wrapper):
    def __init__(self, env, gamma: float):
        super().__init__(env)
        self.gamma, self.act_dim = float(gamma), env.act_dim
        inner = env
        while not any("training_potential" in vars(c) for c in type(inner).__mro__):       # wrappers pass attributes on, but their states differ
            if not hasattr(inner, "env"):
                raise SystemExit("the environment defines no training_potential")
            inner = inner.env
        kind, potential = type(jax.eval_shape(inner.reset, jax.random.PRNGKey(0), inner.default_params())[0]), inner.training_potential

        def of(state, params):
            while type(state) is not kind:              # layers of wrappers outside the one that defines the potential
                state = state.env_state
            return potential(state, params)
        self.potential = of

    def step(self, state, action, key, params):
        s, obs, r, d, info = self.env.step(state, action, key, params)
        end = jnp.logical_and(d, jnp.logical_not(info.get("truncated", False)))
        return s, obs, r + self.gamma * jnp.where(end, 0.0, self.potential(s, params)) - self.potential(state, params), d, info


def shaped_pair(pair, gamma: float):
    return pair._replace(plant=Plant(Shaped(pair.plant._env, gamma), pair.plant._sample, allow_oracle=True), twin=Shaped(pair.twin, gamma))


def shaped(learner: Learner) -> Learner:
    """The same learner on the shaped reward; the potential is discounted with the learner's own gamma."""
    def train(pair, configs, steps, seeds):
        out: list = [None] * len(seeds)
        groups: dict = {}
        for i, c in enumerate(configs):
            groups.setdefault(float(c.get("gamma", pair.gamma)), []).append(i)
        for g, idx in groups.items():
            inner = [{k: v for k, v in configs[i].items() if k != "shaping"} for i in idx]
            for i, r in zip(idx, learner.train(shaped_pair(pair, g), inner, steps, [seeds[i] for i in idx])):
                out[i] = r
        return out
    return dataclasses.replace(learner, train=train, defaults={**learner.defaults, "shaping": "potential"},
                               deviations=[*learner.deviations, "trained with potential-based shaping"])

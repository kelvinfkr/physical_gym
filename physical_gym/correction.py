# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Learning on top of a controller that already works (residual reinforcement learning; Johannink et al., arXiv:1812.03201;
Silver et al., arXiv:1812.06298).

    applied action = clip(controller(readings) + scale * learned action, -1, 1)

`wrap` puts the controller inside plant and twin, so every learning method works on it unchanged. The learner also sees what the
controller is about to do. `plain` turns the learned policy back into one that reads the plant's own observation and returns its
own action: it carries the memory of the controller, so it can be scored on the environment as it is, with its own reward.

`learn(env, algo, on="rule", scale=0.2)` does both. Differences to the papers: any learning method can be used, not only TD3; the
network sees the action of the controller; no phase that trains the critic alone, unless the method has a setting for it.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .core import spaces as S
from .core.env import Env
from .core.rollout import Policy, as_policy
from .mbrl.planners import encode_action
from .train.spaces_util import ObsFlattener


class Corrected(Env):
    """Plant or twin with `controller` inside. Action: the correction in [-1, 1]^d. Observation, one vector: the readings (and the
    reconstructed state, if asked for), the `stack - 1` frames before them, the action of the controller."""

    step_batch = log_likelihood = None

    def __init__(self, inner: Env, twin, controller: Policy | None, scale: float, stack: int, reward_shift: float, split_obs=None):
        self.inner, self.controller, self.scale, self.stack, self.reward_shift = inner, controller, float(scale), int(stack), float(reward_shift)
        self.name, self.dt_s, self.act_dim, self.obs_level = inner.name, inner.dt_s, twin.act_dim, getattr(inner, "obs_level", "sensors")
        self._encode, self._split = (lambda a: encode_action(twin, a)), split_obs
        space = inner.observation_space(inner.default_params())
        self.flat = ObsFlattener(space)
        self._readings = ObsFlattener(readings(space))
        self.frame_dim = jax.eval_shape(self.frame, space.sample(jax.random.PRNGKey(0))).shape[0]

    def default_params(self):
        return self.inner.default_params()

    def observation_space(self, params=None):
        return S.Box(-jnp.inf, jnp.inf, (self.flat.dim + (self.stack - 1) * self.frame_dim + (self.act_dim if self.controller else 0),))

    def action_space(self, params=None):
        return S.Box(-1.0, 1.0, (self.act_dim,))

    def frame(self, obs):
        """What is remembered of an earlier step: the readings; without the command before the last one, where the readings hold two."""
        y = readings(obs)
        return jnp.concatenate(self._split(y)[:2]) if self._split else self._readings(y)

    def start(self):
        return () if self.controller is None else self.controller.init_carry(1)

    def see(self, obs, frames, memory, first, key):
        """(observation of the learner, action of the controller, frames for the next step, memory of the controller)"""
        o, u = jnp.concatenate([self.flat(obs), frames.ravel()]), jnp.zeros(self.act_dim)
        frames = jnp.concatenate([self.frame(obs)[None], frames])[:self.stack - 1]
        if self.controller is None:
            return o, u, frames, memory
        a, memory = self.controller.apply(None, memory, jax.tree.map(lambda x: x[None], readings(obs)), jnp.full(1, first), key)
        u = self._encode(jax.tree.map(lambda x: x[0], a))
        return jnp.concatenate([o, u]), u, frames, memory

    def first_frames(self, obs):
        return jnp.tile(self.frame(obs), (self.stack - 1, 1))

    def reset(self, key, params=None):
        state, obs = self.inner.reset(key, params)                         # the same key gives the same episode with and without the controller
        o, u, frames, memory = self.see(obs, self.first_frames(obs), self.start(), True, jax.random.fold_in(key, 1))
        return (state, u, frames, memory), o

    def step(self, state, action, key, params=None):
        inner, u, frames, memory = state
        inner, obs, r, done, info = self.inner.step(inner, jnp.clip(u + self.scale * action, -1.0, 1.0), key, params)
        o, u, frames, memory = self.see(obs, frames, memory, False, jax.random.fold_in(key, 1))
        return (inner, u, frames, memory), o, r - self.reward_shift, done, info


def readings(obs):
    """The readings alone, where the observation (or its space) also holds the reconstructed state, whose names begin with "belief"."""
    parts = obs.spaces if isinstance(obs, S.Dict) else obs
    if not isinstance(parts, dict) or not any(k.startswith("belief") for k in parts):
        return obs
    kept = {k: v for k, v in parts.items() if not k.startswith("belief")}
    if set(kept) == {"sensors"}:
        return kept["sensors"]
    return S.Dict(kept) if isinstance(obs, S.Dict) else kept


def wrap(pair, controller: Policy | None, *, scale: float = 1.0, stack: int = 1, reward_shift: float = 0.0):
    """`pair` as the learner sees it. `reward_shift` is subtracted from the reward of every training step: where all episodes have
    the same length this changes no preference between policies and spares the critic a large constant."""
    if controller is None and scale == 1.0 and stack == 1 and reward_shift == 0.0:
        return pair
    if stack < 1:
        raise ValueError("stack counts the present frame, so it is at least 1")
    controller = None if controller is None else as_policy(controller)
    split = getattr(pair.twin.unwrapped, "split_obs", None)
    build = lambda env: Corrected(env, pair.twin, controller, scale, stack, reward_shift, split)
    return pair._replace(plant=build(pair.plant), twin=build(pair.twin))


def plain(env: Corrected, policy: Policy) -> Policy:
    """A policy learned on `env` as one that reads the observation of the plant and returns flat actions in [-1, 1]."""
    def see(obs, first, frames, memory, key):
        frames = jnp.where(first, env.first_frames(obs), frames)
        memory = jax.tree.map(lambda a, b: jnp.where(first, a, b), env.start(), memory)
        return env.see(obs, frames, memory, first, key)

    def apply(theta, carry, obs, first, key):
        frames, memory, inner = carry
        k1, k2 = jax.random.split(key)
        o, u, frames, memory = jax.vmap(see)(obs, first, frames, memory, jax.random.split(k1, len(first)))
        a, inner = policy.apply(theta, inner, o, first, k2)
        return jnp.clip(u + env.scale * a, -1.0, 1.0), (frames, memory, inner)

    def init_carry(n):
        memory = jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *jnp.shape(x))), env.start())
        return jnp.zeros((n, env.stack - 1, env.frame_dim)), memory, policy.init_carry(n)
    return Policy(apply, init_carry)

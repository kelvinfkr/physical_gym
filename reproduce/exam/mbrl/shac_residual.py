# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""SHAC on top of a controller that already works (tier T2: no plant steps).

    applied action = clip(base(observation) + scale * policy(observation, base action), -1, 1)

The base controller is the scenario's rule (``mbrl.residual.base_controller``; it reads instruments only and
must have been tuned without plant data for the run to count as zero plant steps). The correction is
trained by back-propagation through the twin exactly as in ``shac.py``: the twin is wrapped so that the
base controller runs inside it, the gradient flows through the correction and the twin dynamics, and
through the base controller as far as it is differentiable. The twin parameters are drawn anew for every
training episode from the twin's own prior (``pair.twin_sample``), which is the parameter randomisation.

``cost_weights`` multiplies named entries of ``info["costs"]`` in the TRAINING reward of the twin (for
example ``{"plating_margin": 3.0}``): a fixed penalty weight that buys margin against the twin being wrong
about a limit. It is a training device, declared in the configuration; scores always use the plain reward.
It is NOT a margin derived from the twin's uncertainty; that remains to be done.

References: residual policy learning, arXiv:1812.03201 and arXiv:1812.06298; SHAC, arXiv:2204.07137."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from physical_gym.core import spaces as S
from physical_gym.core.env import Env
from physical_gym.train.spaces_util import ObsFlattener
from . import shac
from physical_gym.mbrl.common import policy_act


@dataclass
class Config(shac.SHACConfig):
    base: str = "rule"
    rule: str = "rule"               # which version of the environment's rule, where it ships several
    base_options: Any = None
    scale: float = 0.3               # largest correction, in units of the [-1, 1] action range
    base_gradient: bool = True       # False: the base action is a constant for the gradient (rule not differentiable)
    correction_cost: float = 0.0     # training reward -= this * mean(correction^2): keeps the policy at the base unless the twin pays for leaving it
    traces: Any = ()                 # decay rates, e.g. (0.9, 0.99): the policy also sees running means of the readings and of their squares
    see_memory: bool = False         # the policy also sees the memory of the base controller (for LQG: its state estimate)
    cost_weights: Any = None         # dict: name in info["costs"] -> weight in the training reward (1 = unchanged)
    init_log_std: float = -2.0       # exploration around the rule starts small
    actor_lr: float = 3e-4


class ResidualTwinState(NamedTuple):
    twin: Any
    memory: Any        # of the base controller
    base: jax.Array    # base action for the current observation
    trace: jax.Array   # [decays, 2, readings] running means of the readings and of their squares


class Features:
    """What the correcting policy sees: readings, base action, and optionally the base controller's memory and
    running statistics of the readings. The statistics give a memoryless network what it needs to tell one
    episode's conditions from another's (noise level, strength and speed of a disturbance)."""

    def __init__(self, cfg: Config, obs_dim: int, act_dim: int, mem0):
        self.decays = jnp.asarray(tuple(cfg.traces or ()), jnp.float32).reshape(-1)
        self.see_memory, self.obs_dim = bool(cfg.see_memory), int(obs_dim)
        self.mem_dim = sum(int(jnp.size(x)) for x in jax.tree.leaves(mem0)) if self.see_memory else 0
        self.dim = self.obs_dim * (1 + 2 * self.decays.shape[0]) + act_dim + self.mem_dim

    def start(self):
        return jnp.zeros((self.decays.shape[0], 2, self.obs_dim), jnp.float32)

    def __call__(self, trace, flat_obs, memory, u, first):
        new = jnp.stack([flat_obs, jnp.square(flat_obs)])
        d = self.decays[:, None, None]
        trace = jnp.where(first, jnp.broadcast_to(new, trace.shape), d * trace + (1.0 - d) * new)
        mean, second = trace[:, 0], trace[:, 1]
        spread = jnp.sqrt(jnp.maximum(second - jnp.square(mean), 0.0) + 1e-12)
        parts = [flat_obs, mean.reshape(-1), spread.reshape(-1), u]
        if self.see_memory:
            # a memory may start at -inf ("no report yet"): cut as ``ObsFlattener`` cuts it in training, so that the scored policy reads the same number
            parts += [jnp.clip(jnp.ravel(x).astype(jnp.float32), -1e6, 1e6) for x in jax.tree.leaves(memory)]
        return trace, jnp.concatenate(parts)


class ResidualTwin(Env):
    """The twin with the base controller inside. Action: the correction in [-1, 1]^d. Observation: ``Features``.
    Differentiable wherever twin and base controller are."""

    differentiable = True

    def __init__(self, pair, cfg: Config):
        from .planners import carried_out
        from .residual import base_controller
        self._carried_out = carried_out
        self.env = pair.twin
        self.scale, self.weights = float(cfg.scale), dict(cfg.cost_weights or {})
        self.base_gradient = bool(cfg.base_gradient)
        self.correction_cost = float(cfg.correction_cost)
        self.name, self.dt_s = pair.name, getattr(pair.twin, "dt_s", None)
        self.flat = ObsFlattener(pair.twin.observation_space(pair.twin.default_params()))
        self.mem0, self.base = base_controller(pair, cfg)
        self.act_dim = pair.twin.act_dim
        self.features = Features(cfg, self.flat.dim, self.act_dim, self.mem0)

    def default_params(self):
        return self.env.default_params()

    def observation_space(self, params=None):
        return S.Box(-jnp.inf, jnp.inf, (self.features.dim,))

    def action_space(self, params=None):
        return S.Box(-1.0, 1.0, (self.act_dim,))

    def _view(self, twin_state, obs, memory, trace, first, key):
        u, memory = self.base(memory, obs, first, key)
        if not self.base_gradient:
            u, memory = jax.lax.stop_gradient((u, memory))
        trace, o = self.features(trace, self.flat(obs), memory, u, first)
        return ResidualTwinState(twin_state, memory, u, trace), o

    def reset(self, key, params):
        k1, k2 = jax.random.split(key)
        s, obs = self.env.reset(k1, params)
        return self._view(s, obs, self.mem0, self.features.start(), jnp.bool_(True), k2)

    def step(self, state, action, key, params):
        k1, k2 = jax.random.split(key)
        applied = jnp.clip(state.base + self.scale * action, -1.0, 1.0)
        s, obs, r, d, info = self.env.step(state.twin, applied, k1, params)
        r = r - self.correction_cost * jnp.mean(jnp.square(action))
        for name, w in self.weights.items():
            r = r - (w - 1.0) * info["costs"][name]
        ns, o = self._view(s, obs, self._carried_out(self.env, state.memory, applied), state.trace, jnp.bool_(False), k2)
        return ns, o, r, d, info


def residual_pair(pair, cfg: Config):
    """The same pair with the residual twin in place of the twin (the plant is untouched)."""
    return pair._replace(twin=ResidualTwin(pair, cfg))


def make_act(pair, cfg: Config):
    """Score a policy with memory using ``act(pp, memory, obs, first, key) -> (applied action, memory)``."""
    from .planners import carried_out
    from .residual import base_controller
    mem0, base = base_controller(pair, cfg)
    flat = ObsFlattener(pair.plant.observation_space())
    features = Features(cfg, flat.dim, pair.plant.act_dim, mem0)

    def act(pp, carry, obs, first, key):
        mem, trace = carry
        u, mem = base(mem, obs, first, key)
        trace, o = features(trace, flat(obs), mem, u, first)
        a = policy_act(pp, o, key, True)
        u = jnp.clip(u + cfg.scale * a, -1.0, 1.0)
        return u, (carried_out(pair.twin, mem, u), trace)

    return act, (mem0, features.start())

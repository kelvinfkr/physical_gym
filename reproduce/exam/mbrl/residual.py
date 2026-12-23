# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Residual reinforcement learning (tier T3): learn a correction on top of a controller that already works.

    applied action = clip(base(observation) + scale * policy(observation, base action), -1, 1)

When to use: a rule or a twin MPC exists and is decent, plant steps are expensive, and exploration has to
stay close to known-safe operation. When not to: the base controller is far from good (its errors have to
be unlearned within ``scale``), or no controller exists.

References: arXiv:1812.03201, Algorithm 1 (hand-written controller plus a policy
trained with TD3) and arXiv:1812.06298 (the policy starts at zero output; the critic is
trained alone for a while first). Differences: the learner also sees the base action, because the base
controller has memory; the length of the critic-only phase is fixed (``policy_start``), not chosen by the
critic's loss.

``base`` = "rule": the environment's own rule controller (``baselines()["rule"]``, or one registered with
``register_rule``). ``base`` = "mpc": the sampling MPC in the twin (``planners``; options in
``base_options``). Both read the instruments only."""
from __future__ import annotations

import dataclasses
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp

from physical_gym.core import spaces as S
from physical_gym.core.env import Env
from physical_gym.train.spaces_util import ObsFlattener
from ..train.td3 import TD3Config
from . import planners


@dataclasses.dataclass(frozen=True)
class Config(TD3Config):
    base: str = "rule"               # "rule" or "mpc"
    rule: str = "rule"               # which version of the environment's rule, where it ships several
    base_options: Any = None         # dict: fields of ``planners.Config`` for base = "mpc"
    scale: float = 0.3               # largest correction, in units of the [-1, 1] action range
    zero_init: bool = True
    policy_start: int | None = None  # None: twice the warm-up


_RULES: dict[str, Callable] = {}


_BASES: dict[tuple[str, str], Callable] = {}


def register_base(pair_name: str, base: str, factory: Callable) -> None:
    """A named base controller for one pair that the environment does not list in ``baselines()``: ``factory(pair) -> Policy``."""
    _BASES[(pair_name, base)] = factory


def _ao_lqg(pair):
    from physical_gym.envs.adaptive_optics.lqg import tuned
    return tuned(pair.twin.env)                          # LQG with the setting selected on the twin


for _n in ("adaptive-optics-v1", "adaptive-optics-modal14-v1"):
    register_base(_n, "lqg", _ao_lqg)


def register_rule(name: str, factory: Callable) -> None:
    """``factory(pair) -> core.Policy`` on the sensor observation, returning the environment's own actions."""
    _RULES[name] = factory


def base_controller(pair, cfg: Config):
    """-> (memory at the start, ``act(memory, obs, first, key) -> (flat action, memory)``), one environment."""
    if cfg.base == "mpc":
        pcfg = planners.Config(**(cfg.base_options or {}))
        pp = planners.train(pair, pcfg, jax.random.PRNGKey(0), 0)[0]
        act, mem0 = planners.make_act(pair, pcfg)
        return mem0, lambda mem, obs, first, key: act(pp, mem, obs, first, key)
    offered = getattr(getattr(pair.twin, "env", None), "baselines", None)
    if (pair.name, cfg.base) in _BASES:
        rule = _BASES[(pair.name, cfg.base)](pair)
    elif cfg.base != "rule":                             # any other controller the environment ships, e.g. "lqg"
        if offered is None or cfg.base not in offered():
            raise ValueError(f"base must be 'rule', 'mpc' or a controller of the environment, got {cfg.base!r}")
        rule = offered()[cfg.base]
    elif pair.name in _RULES:
        rule = _RULES[pair.name](pair)
    elif hasattr(getattr(pair.twin, "env", None), "baselines"):
        rule = pair.twin.env.baselines()[cfg.rule]
    else:
        raise ValueError(f"{pair.name} has no rule controller; use base='mpc' or register_rule")
    up = lambda t: jax.tree.map(lambda x: jnp.asarray(x)[None], t)

    def act(mem, obs, first, key):
        a, mem = rule.apply(None, up(mem), up(obs), jnp.asarray(first)[None], key)
        return planners.encode_action(pair.twin, jax.tree.map(lambda x: x[0], a)), jax.tree.map(lambda x: x[0], mem)

    return jax.tree.map(lambda x: x[0], rule.init_carry(1)), act


class ResidualState(NamedTuple):
    plant: Any          # sealed
    memory: Any         # of the base controller
    base: jax.Array     # base action for the current observation


class ResidualEnv(Env):
    """The plant with the base controller inside. Action: the correction in [-1, 1]^d. Observation: the flat
    instrument readings followed by the base action."""

    def __init__(self, pair, cfg: Config):
        self.plant, self.twin, self.scale = pair.plant, pair.twin, float(cfg.scale)
        self.name, self.dt_s, self.obs_level = pair.plant.name, pair.plant.dt_s, pair.plant.obs_level
        self.flat = ObsFlattener(pair.plant.observation_space())
        self.mem0, self.base = base_controller(pair, cfg)
        self.act_dim = pair.plant.act_dim

    def default_params(self):
        return ()

    def observation_space(self, params=None):
        return S.Box(-jnp.inf, jnp.inf, (self.flat.dim + self.act_dim,))

    def action_space(self, params=None):
        return S.Box(-1.0, 1.0, (self.act_dim,))

    def _view(self, plant_state, obs, memory, first, key):
        u, memory = self.base(memory, obs, first, key)
        return ResidualState(plant_state, memory, u), jnp.concatenate([self.flat(obs), u])

    def reset(self, key, params=None):
        k1, k2 = jax.random.split(key)
        s, obs = self.plant.reset(k1)
        return self._view(s, obs, self.mem0, jnp.bool_(True), k2)

    def step(self, state, action, key, params=None):
        k1, k2 = jax.random.split(key)
        u = jnp.clip(state.base + self.scale * action, -1.0, 1.0)
        s, obs, r, d, info = self.plant.step(state.plant, u, k1)
        ns, o = self._view(s, obs, planners.carried_out(self.twin, state.memory, u), jnp.bool_(False), k2)
        return ns, o, r, d, info


def ppo_on_rule_act(pair, cfg, scale: float, deterministic: bool = True, action_bound: str = "tanh"):
    """(act, memory) of a PPO policy that was trained in ``ResidualEnv`` with ``Config(scale=scale)``. ``cfg``: that of the PPO.
    ``action_bound``: the one the training used, "clip" if it saw ``ppo_recurrent.view`` of that environment with "clip"."""
    from types import SimpleNamespace

    from physical_gym.core.env import tree_where
    from ..train.ppo import build_agent_spec
    from .ppo_recurrent import view
    env = ResidualEnv(pair, Config(scale=scale))
    ac, _ = build_agent_spec(view(env, SimpleNamespace(action_bound=action_bound)), (), cfg)

    def act(pp, carry, obs, first, key):
        k1, k2 = jax.random.split(key)
        u, mem = env.base(tree_where(first, env.mem0, carry[0]), obs, first, k1)
        dp, h = ac.actor_step(pp.actor, pp.obs_rms, carry[1], jnp.concatenate([env.flat(obs), u]), first)
        a = ac.action_adapter.mode(dp) if deterministic else ac.action_adapter.sample(dp, k2)
        if action_bound == "clip":
            a = jnp.clip(a, -1.0, 1.0)
        u = jnp.clip(u + scale * a, -1.0, 1.0)
        return u, (planners.carried_out(env.twin, mem, u), h)

    return act, (env.mem0, jnp.zeros((cfg.hidden_dim,), jnp.float32) if cfg.recurrent else ())

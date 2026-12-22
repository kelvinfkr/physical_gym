# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Model-free on-policy baseline with memory (tier T0): PPO with a GRU in the policy and in the critic.

When to use: the instruments do not show the whole state (a delayed laboratory value, a missing
velocity, a machine whose parameters differ from episode to episode), so the policy has to remember.
When not to: the observation is already sufficient, or it is a belief observation; the feed-forward
PPO then learns the same thing with less computation. Like every on-policy method it needs many plant
steps.

This is ``physical_gym.train.ppo`` with ``recurrent=True``: gradients run through the whole rollout of
``num_steps`` steps, minibatches are made of whole sequences, the memory is reset at the first step of
an episode, and a time-limit cut is bootstrapped with the critic's memory at that step. The structure
follows Schulman et al., arXiv:1707.06347; the paper itself has no recurrent network."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from ..core import spaces as S
from ..core.env import Wrapper
from ..train.ppo import PPOConfig, build_agent_spec, make_ppo
from ..train.overrides import stack_overrides
from .ppo_plant import _fit
from ..device import full_precision

__all__ = ["Config", "TRACED", "train", "train_seeds", "make_act"]


TRACED = ("lr", "gamma", "gae_lambda", "ent_coef", "vf_coef", "clip_eps")


@dataclasses.dataclass
class Config(PPOConfig):
    """`PPOConfig` with memory and two other defaults."""
    recurrent: bool = True
    # The two fields below differ from the defaults of ``PPOConfig``: subtracting a negative mean
    # reward pays the policy for every step it survives, and value clipping depends on the reward scale.
    center_neg_reward: bool = False
    vf_clip_eps: float = 1e9
    action_bound: str = "clip"      # "clip": Gaussian, cut at the limits (as in the paper's code and in SB3); "tanh"


class _ClipAction(Wrapper):
    """Shows the learner an unbounded action, so that it uses a plain Gaussian, and cuts it at the limits."""

    def action_space(self, params):
        return S.Box(-jnp.inf, jnp.inf, self.env.action_space(params).shape)

    def step(self, state, action, key, params):
        return self.env.step(state, jnp.clip(action, -1.0, 1.0), key, params)


def view(env, cfg):
    """``env`` with the action distribution that ``cfg.action_bound`` asks for (discrete actions: unchanged)."""
    how = getattr(cfg, "action_bound", "tanh")
    if how not in ("clip", "tanh"):
        raise ValueError(f"action_bound must be 'clip' or 'tanh', got {how!r}")
    return _ClipAction(env) if how == "clip" and isinstance(env.action_space(()), S.Box) else env


@full_precision
def ppo_seeds(make_env, cfg, keys, overrides=None, traced=TRACED):
    """PPO on ``make_env(cfg)``, one run per key in one ``vmap``.
    -> (policies [runs, ...], steps of one run, curves)"""
    prog = make_ppo(view(make_env(cfg), cfg), (), cfg)

    def one(key, hyper):
        c = dataclasses.replace(cfg, **hyper)
        with jax.ensure_compile_time_eval():          # keeps the bounds of the spaces concrete
            train = make_ppo(view(make_env(c), c), (), c).train
        return train((), key)

    hyper = stack_overrides(cfg, traced, overrides, len(keys))
    params, m = jax.block_until_ready(jax.jit(jax.vmap(one))(keys, hyper))
    skipped = np.asarray(m.skipped_fraction).mean(-1)
    if (skipped > cfg.max_nonfinite_fraction).any():
        raise FloatingPointError(f"PPO: non-finite gradients, share of skipped updates per run {skipped.round(4).tolist()}")
    n = prog.num_updates * prog.steps_per_update
    curves = {"train_steps": [(i + 1) * prog.steps_per_update for i in range(prog.num_updates)],
              "mean_return": m.mean_return, "entropy": m.entropy, "approx_kl": m.approx_kl}
    return params, n, curves


@full_precision
def train_seeds(pair, cfg: Config, keys, budget: int, overrides=None):
    """One run per key, trained in one ``vmap``; ``overrides[i]`` may change the ``TRACED`` fields of run i.
    -> (policies with a leading run axis, usage)"""
    cfg = _fit(cfg, pair, budget)
    params, n, curves = ppo_seeds(lambda c: pair.plant, cfg, keys, overrides)
    return params, {"real_steps": n, "num_checkpoints": 1, "checkpoint_real_steps": [n], "config": cfg,
                    "curves": curves}


def first_run(params, usage):
    """The (policy, snaps, metrics, usage) tuple of the common learner interface, from a run axis of 1."""
    c = usage.pop("curves")
    usage["curves"] = {"train_steps": c.pop("train_steps")}
    return jax.tree.map(lambda x: x[0], params), params, {k: v[0] for k, v in c.items()}, usage


@full_precision
def train(pair, cfg: Config, key, budget: int):
    """One run of `budget` plant steps."""
    return first_run(*train_seeds(pair, cfg, key[None], budget))


def make_act(pair, cfg: Config, deterministic: bool = True):
    """Policy with memory; with ``recurrent=False`` the memory is empty and the policy feed-forward.
    Mean action; ``deterministic=False`` samples as in training."""
    env = view(pair.plant, cfg)
    ac, _ = build_agent_spec(env, (), cfg)
    cut = (lambda a: jnp.clip(a, -1.0, 1.0)) if env is not pair.plant else (lambda a: a)

    def act(pp, carry, obs, first, key):
        dp, carry = ac.actor_step(pp.actor, pp.obs_rms, carry, ac.obs_flattener(obs), first)
        return cut(ac.action_adapter.mode(dp) if deterministic else ac.action_adapter.sample(dp, key)), carry

    return act, (jnp.zeros((cfg.hidden_dim,), jnp.float32) if cfg.recurrent else ())

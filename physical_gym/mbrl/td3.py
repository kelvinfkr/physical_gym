# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Model-free off-policy baseline (tier T0): TD3 trained directly on the plant.

When to use: continuous actions, expensive plant steps, and a task where a deterministic policy is
enough; it has fewer moving parts than SAC (no temperature). When not to: if small independent action
noise cannot reach the reward (use SAC, or set ``noise_corr``), or if the observation hides part of
the state (use recurrent PPO or a belief observation).

The algorithm, its reference (arXiv:1802.09477) and the differences are in ``physical_gym.train.td3``."""
from __future__ import annotations

import dataclasses

import jax

from ..train.action_codec import BoxCodec
from ..train.networks import rms_normalize
from ..train.td3 import TD3Config as Config
from ..train.td3 import TRACED, actor_mean, train_td3
from ..device import full_precision

__all__ = ["Config", "train", "train_seeds", "make_act", "TRACED"]


@full_precision
def train_seeds(pair, cfg: Config, keys, budget: int, overrides=None):
    """One run per key, trained in one ``vmap``; ``overrides[i]`` may change the ``TRACED`` fields of run i.
    -> (policies with a leading run axis, usage)"""
    cfg = dataclasses.replace(cfg, total_steps=int(budget), gamma=pair.gamma)
    _, policies, log = train_td3(pair.plant, (), cfg, keys, overrides)
    usage = {"real_steps": log["env_steps"], "num_checkpoints": 1, "checkpoint_real_steps": [log["env_steps"]],
             "config": cfg, "plan": {"warmup_steps": log["start_steps"]}, "episodes": log["episodes"]}
    return policies, usage


@full_precision
def train(pair, cfg: Config, key, budget: int):
    """One run of ``budget`` plant steps. The budget replaces ``cfg.total_steps`` and the discount
    of the task replaces ``cfg.gamma``."""
    policies, usage = train_seeds(pair, cfg, key[None], budget)
    e = usage.pop("episodes")[0]
    usage["curves"] = {"train_episode_end_steps": e["env_step"], "train_episode_return": e["return"]}
    return jax.tree.map(lambda x: x[0], policies), policies, {}, usage


def make_act(pair, cfg: Config):
    """The deterministic policy, without memory."""
    codec = BoxCodec(pair.plant.action_space())
    out = codec.decode if codec.discrete else lambda a: a            # bins, as in training

    def act(pp, obs, key):
        return out(actor_mean(pp.actor, rms_normalize(pp.obs_rms, obs) if cfg.norm_obs else obs))

    return act, None

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Model-free off-policy reference (tier T0): soft actor-critic trained directly on the plant.

The algorithm, its equations (arXiv:1812.05905) and the differences to the paper are in
``physical_gym.train.sac``; this module gives it the common learner signature."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

from ..train.sac import SACConfig as Config
from ..train.sac import actor_dist, squashed_sample, train_sac
from ..train.action_codec import BoxCodec
from ..train.networks import rms_normalize
from ..device import full_precision

__all__ = ["Config", "train", "make_act"]


@full_precision
def train(pair, cfg: Config, key, budget: int):
    """One run of ``budget`` plant steps. ``cfg.total_steps`` is replaced by the budget and
    ``cfg.gamma`` by the discount of the task."""
    cfg = dataclasses.replace(cfg, total_steps=int(budget), gamma=pair.gamma)
    _, policy, log = train_sac(pair.plant, (), cfg, key[None])
    e = log["episodes"][0]
    usage = {"real_steps": log["env_steps"], "num_checkpoints": 1, "checkpoint_real_steps": [log["env_steps"]],
             "curves": {"train_episode_end_steps": e["env_step"], "train_episode_return": e["return"]}, "config": cfg,
             "plan": {"warmup_steps": log["start_steps"]}}
    return jax.tree.map(lambda x: x[0], policy), policy, {}, usage


def make_act(pair, cfg: Config, deterministic: bool = True):
    """Mean action; ``deterministic=False`` samples from the policy."""
    codec = BoxCodec(pair.plant.action_space())
    out = codec.decode if codec.discrete else lambda a: a            # bins, as in training

    def act(pp, obs, key):
        o = rms_normalize(pp.obs_rms, obs) if cfg.norm_obs else obs
        mean, log_std = actor_dist(pp.actor, o)
        return out(jnp.tanh(mean) if deterministic else squashed_sample(mean, log_std, jax.random.normal(key, mean.shape))[0])

    return act, None

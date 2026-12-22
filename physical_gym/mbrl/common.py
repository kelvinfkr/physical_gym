# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Shared pieces of the model-based learners: MLPs, the tanh-Gaussian policy, the vectorised twin,
checkpointed training loops. Networks and Adam are those of ``physical_gym.train.networks``."""
from __future__ import annotations

import math
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp

from ..core.env import tree_where
from ..core.fast import run_if
from ..core.wrappers import costly_reset
from ..train.networks import (RunningNormState, adam_init, adam_update, dense_apply, dense_init,
                              rms_init, rms_normalize, rms_update)
from ..train.spaces_util import ObsFlattener

__all__ = ["mlp_init", "mlp_apply", "PolicyParams", "policy_init", "policy_dist", "policy_act",
           "TwinVec", "TwinState", "scan_with_checkpoints", "adam_init", "adam_update", "rms_init",
           "rms_normalize", "rms_update", "ObsFlattener", "RunningNormState", "tree_norm"]

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


def mlp_init(key, sizes, out_scale: float = 1.0):
    """Weights of a multilayer perceptron with orthogonal initialisation; `out_scale` scales the last layer."""
    keys = jax.random.split(key, len(sizes) - 1)
    n = len(sizes) - 1
    return [dense_init(k, sizes[i], sizes[i + 1], scale=out_scale if i == n - 1 else math.sqrt(2.0))
            for i, k in enumerate(keys)]


def mlp_apply(params, x, act=jax.nn.elu):
    """Forward pass with activation `act` between the layers."""
    for p in params[:-1]:
        x = act(dense_apply(p, x))
    return dense_apply(params[-1], x)


class PolicyParams(NamedTuple):
    """Gaussian policy: network, log standard deviation and the statistics that standardise its input."""
    net: Any                 # MLP: obs -> pre-tanh mean
    log_std: jax.Array       # [act_dim], state independent
    obs_rms: RunningNormState


def policy_init(key, obs_dim, act_dim, hidden=(64, 64), init_log_std=-1.0) -> PolicyParams:
    """New policy with a small last layer, so that its mean action starts near zero."""
    return PolicyParams(mlp_init(key, (obs_dim, *hidden, act_dim), out_scale=0.01),
                        jnp.full((act_dim,), init_log_std, jnp.float32), rms_init(obs_dim))


def policy_dist(pp: PolicyParams, obs):
    """Mean and log standard deviation of the action before squashing."""
    mean = mlp_apply(pp.net, rms_normalize(pp.obs_rms, obs))
    return mean, jnp.clip(pp.log_std, LOG_STD_MIN, LOG_STD_MAX)


def policy_act(pp: PolicyParams, obs, key, deterministic: bool = False):
    """Flat action in [-1, 1]^d. Reparameterised, so it is differentiable w.r.t. ``pp`` and ``obs``."""
    mean, log_std = policy_dist(pp, obs)
    if deterministic:
        return jnp.tanh(mean)
    return jnp.tanh(mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape))


def tree_norm(tree):
    """Euclidean norm of all leaves together."""
    return jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(tree)))


# ---------------------------------------------------------------------------------------------
class TwinState(NamedTuple):
    """Twin state together with the parameters drawn for this episode."""
    env_state: Any
    params: Any


class TwinVec:
    """N auto-resetting copies of the twin, each episode under parameters drawn from the twin's
    prior. Observations are returned flat. Everything is differentiable w.r.t. state and action."""

    def __init__(self, twin, sample_params: Callable, flatten: ObsFlattener, num_envs: int):
        self.twin, self.sample, self.flatten, self.num_envs = twin, sample_params, flatten, int(num_envs)
        self._skip = costly_reset(twin)

    def _reset1(self, key):
        k1, k2 = jax.random.split(key)
        p = self.sample(k1)
        s, o = self.twin.reset(k2, p)
        return TwinState(s, p), self.flatten(o)

    def _step1(self, ts: TwinState, u, key):
        k1, k2 = jax.random.split(key)
        s1, o1, r, d, info = self.twin.step(ts.env_state, u, k1, ts.params)
        o1 = self.flatten(o1)
        ts0, o0 = run_if(d, lambda: self._reset1(k2)) if self._skip else self._reset1(k2)
        ts1 = TwinState(s1, ts.params)
        trunc = jnp.asarray(info["truncated"], jnp.bool_) & d
        return tree_where(d, ts0, ts1), jnp.where(d, o0, o1), r, d, trunc, o1

    def reset(self, key):
        return jax.vmap(self._reset1)(jax.random.split(key, self.num_envs))

    def step(self, ts, u, key):
        """-> (state, obs, reward, done, truncated, terminal_obs); ``obs`` is the first observation
        of the next episode where done, ``terminal_obs`` the last one of the finished episode."""
        return jax.vmap(self._step1)(ts, u, jax.random.split(key, self.num_envs))


def scan_with_checkpoints(update: Callable, state, num_updates: int, num_checkpoints: int,
                          snapshot: Callable):
    """Run ``state, metrics = update(state, i)`` ``num_updates`` times; save ``snapshot(state)``
    after each of ``num_checkpoints`` equal chunks. Returns (state, metrics[U'], snaps[C]) where
    U' = C * (num_updates // C)."""
    c = max(1, min(int(num_checkpoints), int(num_updates)))
    per = int(num_updates) // c

    def chunk(st, j):
        st, m = jax.lax.scan(update, st, j * per + jnp.arange(per))
        return st, (m, snapshot(st))

    state, (metrics, snaps) = jax.lax.scan(chunk, state, jnp.arange(c))
    metrics = jax.tree.map(lambda x: x.reshape((c * per,) + x.shape[2:]), metrics)
    return state, metrics, snaps


# ---- non-finite gradients ------------------------------------------------------------------------
class NonFiniteGradientError(FloatingPointError):
    """Too many updates had a NaN or infinite gradient and were skipped."""


def all_finite(tree) -> jax.Array:
    """True if every entry of every leaf is finite."""
    return jnp.all(jnp.asarray([jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(tree)]))


def keep_if(ok, new, old):
    """``new`` where ``ok``, else ``old`` (skips an update whose gradient was not finite)."""
    return jax.tree.map(lambda a, b: jnp.where(ok, a, b), new, old)


def check_nonfinite(what: str, skipped: int, total: int, max_fraction: float) -> dict:
    """Skipped updates are never silent: they are returned for the ledger, and more than
    ``max_fraction`` of them stops the run (set the fraction to 1 to only count)."""
    skipped, total = int(skipped), max(int(total), 1)
    if skipped / total > max_fraction:
        raise NonFiniteGradientError(
            f"{what}: {skipped} of {total} updates had a non-finite gradient and were skipped "
            f"({100.0 * skipped / total:.1f} % > {100.0 * max_fraction:.1f} % allowed). The usual cause is a "
            "model whose derivative is not finite somewhere (sqrt, log or a power at zero, overflow in 32 bit); "
            "find it with jax.grad on a single step. To train anyway, raise max_nonfinite_fraction.")
    return {"skipped": skipped, "total": total}

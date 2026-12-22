# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Planning with a model: open-loop simulation of an action sequence, and its gradient.

    model, mparams = make("Pendulum-v1", role="twin")
    state = model_state(model, obs, mparams)                   # fully observed tasks
    r = rollout(model, state, actions, mparams)                # actions: [H, action_dim]
    value, grad = rollout_value_and_grad(model, state, actions, mparams)

Evaluate many candidate sequences with `jax.vmap(lambda a: rollout_return(model, state, a, mparams))`.
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp

from ..core import spaces as S
from ..core.env import tree_where
from .functional import FunctionalEnv


class Rollout(NamedTuple):
    """Result of a rollout in the model, along the horizon."""
    obs: Any                # [H, ...] observation after each action
    state: Any              # [H, ...] model state after each action
    reward: jax.Array       # [H] zero after the episode ended
    terminated: jax.Array   # [H]
    truncated: jax.Array    # [H]
    active: jax.Array       # [H] True while the episode was still running when the action was applied
    total: jax.Array        # discounted sum of the rewards, plus the terminal value if one was given


def model_state(model: FunctionalEnv, obs, params=None, **kwargs):
    """Model state consistent with an observation. Only fully observed tasks can offer this; with
    instrument observations use a state estimator (`physical_gym.core.twin`)."""
    fn = getattr(model.core, "state_from_obs", None)
    if fn is None or model.unwrapped is not model:
        raise NotImplementedError(f"{model!r} cannot rebuild its state from one observation; "
                                  "estimate the state from the sensor record instead")
    return fn(obs, model._p(params), **kwargs)


def rollout(model: FunctionalEnv, state, actions, params=None, *, key=None, discount: float = 1.0,
            reward_fn: Callable | None = None, terminal_value: Callable | None = None,
            remat: bool = False) -> Rollout:
    """Apply `actions` [H, ...] one after the other from `state`.

    After the episode ends, state and observation are frozen and rewards are zero. `key` drives the model's process
    and sensor noise; the default is one fixed key, so candidate plans are compared under the same noise.
    `reward_fn(obs, action, reward) -> scalar` replaces the model's reward (`obs`: after the action).
    `terminal_value(obs) -> scalar` is added for the last observation unless the episode terminated
    (reaching a time limit is not a termination).
    `remat=True` recomputes steps in the backward pass: less memory for long horizons.
    """
    if model.num_envs is not None or model.autoreset_mode is not None:
        raise ValueError("rollout needs a single model without auto-reset; use jax.vmap for batches")
    params = model._p(params)
    horizon = jax.tree.leaves(actions)[0].shape[0]
    keys = jax.random.split(jax.random.PRNGKey(0) if key is None else key, horizon)

    def body(carry, x):
        s, obs, done = carry
        a, k = x
        o1, s1, r, term, trunc, _ = model.step(k, s, a, params)
        if reward_fn is not None:
            r = reward_fn(o1, a, r)
        s1, o1 = tree_where(done, s, s1), tree_where(done, obs, o1)
        r = jnp.where(done, jnp.zeros_like(r), r)
        return (s1, o1, done | term | trunc), (o1, s1, r, term & ~done, trunc & ~done, ~done)

    if remat:
        body = jax.checkpoint(body)
    first = jax.tree.map(lambda x: x[0], (actions, keys))
    shape = jax.eval_shape(lambda s, x: model.step(x[1], s, x[0], params)[0], state, first)
    obs0 = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shape)  # never read: the first step is active
    (_, last, _), (obs, states, r, term, trunc, active) = jax.lax.scan(
        body, (state, obs0, jnp.bool_(False)), (actions, keys))
    gamma = jnp.asarray(discount, r.dtype)
    total = jnp.sum(r * gamma ** jnp.arange(horizon))
    if terminal_value is not None:
        tail = gamma ** jnp.sum(active) * terminal_value(last)
        total = total + jnp.where(jnp.any(term), jnp.zeros_like(tail), tail)
    return Rollout(obs, states, r, term, trunc, active, total)


def rollout_return(model, state, actions, params=None, **kwargs) -> jax.Array:
    """`rollout(...).total`."""
    return rollout(model, state, actions, params, **kwargs).total


def rollout_value_and_grad(model: FunctionalEnv, state, actions, params=None, **kwargs):
    """(return, d return / d actions). Refuses models that are not differentiable."""
    if model.differentiable is False:
        raise TypeError(f"{model!r} declares differentiable=False")
    for leaf in jax.tree.leaves(actions):
        if not jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating):
            raise TypeError("gradients need continuous (floating point) actions"
                            + ("; this model has a Discrete action space"
                               if isinstance(model.single_action_space(params), S.Discrete) else ""))
    return jax.value_and_grad(lambda a: rollout_return(model, state, a, params, **kwargs))(actions)

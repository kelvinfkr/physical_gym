# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Run a policy that was trained on stacked observations (``core.wrappers.History``) on an
environment that returns single observations: the stack is kept in the policy's own carry."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from physical_gym.core.env import tree_where
from physical_gym.core.rollout import Policy


def stack_policy(policy: Policy, k: int, obs_example) -> Policy:
    """``obs_example``: one unbatched observation (shapes and dtypes only)."""
    if k <= 1:
        return policy

    def init_carry(n):
        h = jax.tree.map(lambda x: jnp.zeros((n, k) + jnp.shape(x), jnp.asarray(x).dtype), obs_example)
        return h, policy.init_carry(n)

    def apply(pp, carry, obs, first, key):
        h, inner = carry
        full = jax.tree.map(lambda x: jnp.repeat(x[:, None], k, axis=1), obs)
        pushed = jax.tree.map(lambda a, x: jnp.concatenate([a[:, 1:], x[:, None]], 1), h, obs)
        h = tree_where(first, full, pushed)
        action, inner = policy.apply(pp, inner, h, first, key)
        return action, (h, inner)

    return Policy(apply, init_carry)

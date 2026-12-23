# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""An action that is held for several steps of the plant (action repeat).

One decision covers ``k`` plant steps. Its reward is the discounted sum of theirs and the learner discounts with ``gamma ** k``,
so the objective is the original one, restricted to policies that decide every ``k`` steps. A long episode has ``k`` times fewer
decisions, which shortens the way of a cost at the end back to the start. If the episode ends inside a hold, the rest of the hold
does nothing but is still counted as plant steps.

Reading the training curves of a run with ``k > 1``: its returns are the discounted sums over holds, and ``info`` is that of the last step of
a hold, so violations in between are not counted there. Scores come from ``hold_policy`` in the environment itself and count every step.
Warm-up lengths of the learners are numbers of decisions. A time limit must not cut a hold: after ``m < k`` steps the last value would be
discounted with ``gamma ** k`` instead of ``gamma ** m``. ``check_hold`` refuses such a ``k``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from physical_gym.core.env import Wrapper, tree_where
from physical_gym.core.rollout import Policy


def check_hold(k: int, episode_steps: int) -> int:
    """``k``, if whole holds fill an episode; otherwise an error."""
    k, n = int(k), int(episode_steps)
    if k < 1 or n % k:
        fits = [j for j in range(1, min(n, 20) + 1) if n % j == 0]
        raise ValueError(f"an action held for {k} steps does not divide an episode of {n} steps: the time limit would cut the last hold and its "
                         f"value would be discounted by {k} steps. Lengths up to 20 that fit: {fits}")
    return k


class Held(Wrapper):
    def __init__(self, env, k: int, gamma: float):
        super().__init__(env)
        self.k, self.gamma = int(k), float(gamma)

    dt_s = property(lambda self: self.env.dt_s * self.k)

    def default_params(self):
        return self.env.default_params()

    def observation_space(self, params=None):
        return self.env.observation_space(params)

    def action_space(self, params=None):
        return self.env.action_space(params)

    def reset(self, key, params=None):
        return self.env.reset(key, params)

    def step(self, state, action, key, params=None):
        ks = jax.random.split(key, self.k)
        first = self.env.step(state, action, ks[0], params)

        def one(c, inp):
            (s, obs, total, d, info), (key, disc) = c, inp
            s2, obs2, r, d2, info2 = self.env.step(s, action, key, params)
            total = total + jnp.where(d, 0.0, disc * r)
            s, obs, info = tree_where(d, (s, obs, info), (s2, obs2, info2))
            return (s, obs, total, d | d2, info), None

        return jax.lax.scan(one, first, (ks[1:], self.gamma ** jnp.arange(1.0, self.k)))[0]


def hold_policy(policy: Policy, k: int, action_example) -> Policy:
    """The policy decides at the start of an episode and every ``k`` steps; in between it repeats its action and ignores the
    observations. ``action_example``: one unbatched action (shapes and dtypes only)."""
    if k <= 1:
        return policy

    def init_carry(n):
        a = jax.tree.map(lambda x: jnp.zeros((n,) + jnp.shape(x), jnp.asarray(x).dtype), action_example)
        return jnp.zeros(n, jnp.int32), a, policy.init_carry(n)

    def apply(pp, carry, obs, first, key):
        t, a, c = carry
        t = jnp.where(first, 0, t)
        a2, c2 = policy.apply(pp, c, obs, first, key)
        a, c = tree_where(t == 0, (a2, c2), (a, c))
        return a, ((t + 1) % k, a, c)

    return Policy(apply, init_carry)

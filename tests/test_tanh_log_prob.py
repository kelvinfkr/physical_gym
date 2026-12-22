# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Log probabilities of squashed Gaussian actions, for policies that sit next to a bound of the action."""
import math
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.core import spaces as S
from physical_gym.train.spaces_util import ActionAdapter, DistParams

KEY = jax.random.PRNGKey(0)
slow = pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="slow: set RUN_SLOW=1")


def analytic(u, mean, std, half):
    """log N(u; mean, std) - log |d action / d u| in double precision."""
    u, mean = np.asarray(u, np.float64), np.float64(mean)
    lp = -0.5 * ((u - mean) / std) ** 2 - math.log(std) - 0.5 * math.log(2 * math.pi)
    return (lp - 2 * (math.log(2) - u - np.logaddexp(0, -2 * u)) - math.log(half)).sum(-1)


@pytest.mark.parametrize("mean", [-12.0, -5.0, 0.0, 5.0, 12.0])
@pytest.mark.parametrize("std", [0.05, 1.0])
def test_log_prob_next_to_the_bounds(mean, std):
    ad = ActionAdapter(S.Box(-3.0, 7.0, (2,)))
    dp = DistParams(jnp.full((512, 2), mean), jnp.full(2, math.log(std)))
    u = ad.sample_latent(dp, KEY)
    lp = ad.latent_log_prob(dp, u)
    np.testing.assert_allclose(lp, analytic(u, mean, std, 5.0), rtol=1e-5, atol=2e-3)
    a, lp2 = ad.sample_and_log_prob(dp, KEY)
    np.testing.assert_array_equal(lp, lp2)
    np.testing.assert_array_equal(a, ad.sample(dp, KEY))                 # the draw itself has not changed
    g = jax.grad(lambda m: ad.latent_log_prob(DistParams(m, dp.log_std), u).sum())(dp.head)
    np.testing.assert_allclose(g, (np.asarray(u) - mean) / std**2, rtol=1e-4, atol=1e-3 / std)      # finite, and the right one


def test_inverting_the_action_is_what_fails():
    """Documents the reason: at a mean of 12 the action has no digits left and the old route is far off."""
    ad = ActionAdapter(S.Box(-1.0, 1.0, (1,)))
    dp = DistParams(jnp.full((64, 1), 12.0), jnp.zeros(1))
    u = ad.sample_latent(dp, KEY)
    assert float(jnp.max(jnp.abs(ad.log_prob(dp, ad.from_latent(u)) - ad.latent_log_prob(dp, u)))) > 1.0


def test_structured_spaces_agree_with_the_action_route():
    space = S.Dict({"a": S.Box(-1.0, 2.0, (2,)), "n": S.Discrete(3), "t": S.Tuple((S.Box(0.0, jnp.inf, (1,)), S.MultiDiscrete([2, 4])))})
    ad = ActionAdapter(space)
    dp = DistParams(jax.random.normal(KEY, (128, ad.head_dim)) * 0.5, jnp.full(ad.cont_dim, -0.5))
    a, lp = ad.sample_and_log_prob(dp, KEY)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(ad.sample(dp, KEY))):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_allclose(lp, ad.log_prob(dp, a), atol=2e-3)


@pytest.mark.parametrize("recurrent", [False, pytest.param(True, marks=slow)])
def test_ppo_updates_a_saturated_policy_correctly(recurrent):
    """A policy whose mean is 9 before squashing. Four epochs of small steps hardly move it, so the ratio of new to old
    probability has to stay near one; computed from the action instead of the sample, it does not."""
    from physical_gym.mbrl import make_pair
    from physical_gym.train import ppo as P
    env = make_pair("Pendulum-v1").plant
    cfg = P.PPOConfig(num_envs=8, num_steps=32, num_minibatches=1, num_epochs=4, total_timesteps=256, recurrent=recurrent, init_log_std=-2.0)
    init = P.ActorCritic.init

    def shifted(self, key):                                             # move the bias of the output layer
        p = init(self, key)
        return p._replace(actor=p.actor._replace(head=p.actor.head._replace(b=p.actor.head.b + 9.0)))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(P.ActorCritic, "init", shifted)
        prog = P.make_ppo(env, (), cfg)
        params, m = jax.jit(prog.train)((), KEY)
    assert abs(float(m.approx_kl[0])) < 0.02 and float(m.clip_frac[0]) < 0.1
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(params)) and float(m.skipped_fraction[0]) == 0.0

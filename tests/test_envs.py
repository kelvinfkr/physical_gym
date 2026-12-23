# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Contract checks applied to every physics environment (the practice tasks have their own tests)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym as pg
from physical_gym.check import _close, _rounding
from physical_gym.core import make, random_policy, rollout
from physical_gym.core.registry import registered
from physical_gym.envs import FULLY_OBSERVED, PLANTS, RENAMED, episode_steps, twin_name

NAMES = [n for p in PLANTS for n in (p, twin_name(p))]
K = jax.random.PRNGKey
# the reward is minus the sum of info["costs"], except where an environment also reports costs of rewards that can be chosen instead
REWARD_TERMS = {"adaptive": ("wavefront_rad2",)}
# the balloon is paid for its service, 1 per step at best, and `costs` holds what is missing
BEST_REWARD = {"loon": 1.0}


def _shapes(tree):
    return jax.tree.map(lambda x: (jnp.shape(x), jnp.asarray(x).dtype), tree)


def _run(env, seed, steps, n):
    p = env.default_params()
    return rollout(env, p, random_policy(env, p), K(seed), steps, n)


@pytest.mark.parametrize("name", PLANTS)
def test_twin_has_the_same_interface_and_different_physics(name):
    plant, twin = make(name), make(twin_name(name))
    pp, tp = plant.default_params(), twin.default_params()
    assert plant.observation_space(pp).to_dict() == twin.observation_space(tp).to_dict()
    assert plant.action_space(pp).to_dict() == twin.action_space(tp).to_dict()
    assert plant.dt_s == twin.dt_s and episode_steps(plant) == episode_steps(twin)
    assert pg.mismatch(name)
    a, b = _run(plant, 0, 20, 4)[0], _run(twin, 0, 20, 4)[0]
    assert _shapes(a) == _shapes(b)
    assert not np.allclose(a.reward, b.reward)


@pytest.mark.parametrize("name", NAMES)
def test_random_rollout_is_finite_and_inside_the_spaces(name):
    env = make(name)
    p = env.default_params()
    traj, _ = _run(env, 1, 50, 4)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves((traj.obs, traj.reward)))
    first = lambda tree: jax.tree.map(lambda x: x[7, 2], tree)
    assert bool(env.observation_space(p).contains(first(traj.obs)))
    assert bool(env.action_space(p).contains(first(traj.action)))
    terms = [v for k, v in traj.info["costs"].items() if k in REWARD_TERMS.get(name.split("-")[0], (k,))]
    np.testing.assert_allclose(traj.reward, BEST_REWARD.get(name.split("-")[0], 0.0) - sum(terms), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", NAMES)
def test_reproducible_and_batching_does_not_change_the_result(name):
    env = make(name)
    p = env.default_params()
    keys = jax.random.split(K(3), 3)
    act = env.action_space(p).sample(K(4))
    s, _ = jax.vmap(env.reset, in_axes=(0, None))(keys, p)
    batch = jax.vmap(env.step, in_axes=(0, None, 0, None))(s, act, keys, p)
    for i in range(3):
        s1, _ = env.reset(keys[i], p)
        one = env.step(s1, act, keys[i], p)
        step = jax.jit(env.step)
        _close(jax.tree.map(lambda x: x[i], batch), one, "alone and in a batch", slack=_rounding(step, s1, act, keys[i], p))


@pytest.mark.parametrize("name", [n for n in NAMES if getattr(make(n), "differentiable", False)])
def test_action_gradient_matches_finite_differences(name):
    """d(reward over 5 steps)/d(first continuous action), away from the bounds."""
    env = make(name)
    p = env.default_params()
    s0, _ = env.reset(K(5), p)
    base = jax.tree.map(lambda x: x, env.action_space(p).sample(K(6)))
    leaves, tree = jax.tree.flatten(base)
    i = next(j for j, x in enumerate(leaves) if jnp.issubdtype(x.dtype, jnp.floating))

    def f(u):
        a = jax.tree.unflatten(tree, [jnp.full_like(x, u) if j == i else x for j, x in enumerate(leaves)])
        s, total = s0, 0.0
        for t in range(5):
            s, _, r, _, _ = env.step(s, a, K(t), p)
            total = total + r
        return total

    h = 0.05
    fd = (f(0.5 + h) - f(0.5 - h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(f)(0.5), fd, rtol=0.05, atol=1e-4)


@pytest.mark.parametrize("name", sorted(registered()))
def test_an_environment_calls_itself_by_its_registered_name(name):
    now = {**RENAMED, **{twin_name(a): twin_name(b) for a, b in RENAMED.items()}}.get(name, name)      # an earlier name leads to the present one
    assert make(name).name == now
    env, _ = pg.make(name)
    assert env.id == now and make(env.id).name == now


@pytest.mark.parametrize("name", [*PLANTS, *FULLY_OBSERVED])
def test_learn_accepts_the_name_an_environment_reports(name):
    _, log = pg.learn(make(name).name, "ppo", steps=8, num_envs=2, num_steps=4, num_minibatches=1, num_epochs=1)
    assert log["env"] == name and log["plant_steps"] == 8

"""Contract checks applied to every registered environment."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym_gallery as pgg

NAMES = sorted(pgg.registered())
PLANTS = [n for n in NAMES if "-twin-" not in n]
K = jax.random.PRNGKey


def _shapes(tree):
    return jax.tree.map(lambda x: (jnp.shape(x), jnp.asarray(x).dtype), tree)


def _run(env, seed, steps, n):
    p = env.default_params()
    return pgg.rollout(env, p, pgg.random_policy(env, p), K(seed), steps, n)


@pytest.mark.parametrize("name", PLANTS)
def test_twin_has_the_same_interface_and_different_physics(name):
    plant, twin = pgg.make(name), pgg.make(name.replace("-v0", "-twin-v0"))
    pp, tp = plant.default_params(), twin.default_params()
    assert plant.observation_space(pp).to_dict() == twin.observation_space(tp).to_dict()
    assert plant.action_space(pp).to_dict() == twin.action_space(tp).to_dict()
    assert plant.dt_s == twin.dt_s and int(pp.horizon) == int(tp.horizon)
    assert pgg.mismatch(name)
    a, b = _run(plant, 0, 20, 4)[0], _run(twin, 0, 20, 4)[0]
    assert _shapes(a) == _shapes(b)
    assert not np.allclose(a.reward, b.reward)


@pytest.mark.parametrize("name", NAMES)
def test_random_rollout_is_finite_and_inside_the_spaces(name):
    env = pgg.make(name)
    p = env.default_params()
    traj, _ = _run(env, 1, 50, 4)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves((traj.obs, traj.reward)))
    first = lambda tree: jax.tree.map(lambda x: x[7, 2], tree)
    assert bool(env.observation_space(p).contains(first(traj.obs)))
    assert bool(env.action_space(p).contains(first(traj.action)))
    np.testing.assert_allclose(traj.reward, -sum(traj.info["costs"].values()), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", NAMES)
def test_reproducible_and_batching_does_not_change_the_result(name):
    env = pgg.make(name)
    p = env.default_params()
    keys = jax.random.split(K(3), 3)
    act = env.action_space(p).sample(K(4))
    s, _ = jax.vmap(env.reset, in_axes=(0, None))(keys, p)
    batch = jax.vmap(env.step, in_axes=(0, None, 0, None))(s, act, keys, p)
    for i in range(3):
        s1, _ = env.reset(keys[i], p)
        one = env.step(s1, act, keys[i], p)
        for x, y in zip(jax.tree.leaves(one), jax.tree.leaves(batch)):
            np.testing.assert_allclose(np.asarray(x, np.float64), np.asarray(y[i], np.float64), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", [n for n in NAMES if getattr(pgg.make(n), "differentiable", False)])
def test_action_gradient_matches_finite_differences(name):
    """d(reward over 5 steps)/d(first continuous action), away from the bounds."""
    env = pgg.make(name)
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

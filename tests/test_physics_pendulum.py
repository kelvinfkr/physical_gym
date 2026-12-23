# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""A network in both environment roles. All scores come from the original task."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym as pg
from examples import physics_pendulum as demo
from physical_gym.mbrl import make_pair
from physical_gym.mbrl.common import TwinState

KEY = jax.random.PRNGKey(401)


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    model, log = demo.fit(iterations=400, batch=64)
    assert log["plant_steps"] == log["twin_steps"] == 0
    assert np.isfinite(log["loss"]).all() and log["loss"][-1] < log["loss"][0]
    path = tmp_path_factory.mktemp("pendulum") / "model.npz"
    model.save(path)
    loaded = pg.Surrogate.load(path, like=demo.network())
    for a, b in zip(jax.tree.leaves(loaded.params), jax.tree.leaves(model.params)):
        np.testing.assert_array_equal(a, b)
    return loaded


@pytest.fixture
def fitted(loaded, temporary_registrations):
    loaded.register(demo.NAME)
    return loaded


def test_residual_matches_twin_and_detects_a_wrong_speed():
    def one(k):
        state, action = demo.points(k)
        s, p = state
        new = demo.TWIN.step(s, action, k, p)[0]
        wrong = new._replace(theta_dot=new.theta_dot + 1)
        return jnp.stack([demo.residual(state, action, TwinState(x, p)) for x in (new, wrong)])
    errors = jax.vmap(one)(jax.random.split(KEY, 64))
    np.testing.assert_allclose(errors[:, 0], 0, atol=2e-6)
    np.testing.assert_allclose(errors[:, 1], 1, atol=2e-6)


@pytest.mark.parametrize("role", ["plant", "twin"])
def test_loaded_network_supplies_the_transition(fitted, role, monkeypatch):
    env, p = pg.make(demo.NAME, role=role)
    obs, state = env.reset(KEY, p)
    s = pg.model_state(env, obs, p, t=199)
    u = jnp.array([1.5])
    weights = jax.tree.map(lambda x: x[0], fitted.params)
    expected, readings, reward, _ = demo.step(weights, s.inner, u, KEY)
    monkeypatch.setattr(type(demo.TWIN), "step", lambda *a: pytest.fail("analytic dynamics called"))
    o, new, r, term, trunc, info = jax.jit(env.step)(KEY, s, u, p)
    np.testing.assert_allclose(o, readings, atol=2e-5)
    np.testing.assert_allclose(new.inner.env_state.theta_dot, expected.env_state.theta_dot, atol=2e-5)
    np.testing.assert_allclose(r, reward, atol=2e-5)
    assert not term and trunc and new.t == 200 and state.t == 0
    assert info["converged"] and env.observation_space().contains(o)
    assert jnp.isfinite(jax.grad(lambda a: env.step(KEY, s, a, p)[0][-1])(u)).all()


def test_registered_pair_and_vector_reset(fitted):
    assert make_pair(demo.NAME).episode_steps == 200
    with pytest.raises(ValueError, match="unused"):
        fitted.register(demo.NAME)
    env, p = pg.make_vec(demo.NAME, 3, randomize=True)
    obs, state = env.reset(KEY, p)
    assert obs.shape == (3, 3)
    assert env.step(KEY, state, jnp.zeros((3, 1)), p)[0].shape == (3, 3)
    with pytest.raises(ValueError, match="plant"):
        pg.evaluate(demo.NAME, pg.baselines(demo.NAME)["random"])


@pytest.mark.parametrize("algo", ["ppo", "ppo_twin", "shac", "cem", "mppi"])
def test_train_here_score_on_original(fitted, algo):
    if algo in ("cem", "mppi"):
        cfg = dict(horizon=2, samples=8, iterations=1, elites=2, particles=1)
    elif algo == "shac":
        cfg = dict(steps=32, num_envs=4, horizon=4, hidden=(16,))
    else:
        cfg = dict(steps=32, num_envs=4, num_steps=8, num_minibatches=1, num_epochs=1)
    policy, log = pg.learn(demo.NAME, algo, seed=402, **cfg)
    assert log["plant_steps"] == log["twin_steps"] == 0
    assert log["fit_id"] == fitted.info["fit_id"]
    assert log["surrogate_steps"] == cfg.get("steps", 0)
    score = pg.evaluate(demo.SOURCE, policy, seed=9002, episodes=2)
    assert np.isfinite(score["returns"]).all() and score["length_mean"] == 200

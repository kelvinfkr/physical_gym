"""Isolation test (with estimators that cheat on purpose) and the scoring tool."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym_gallery import core as pg
from physical_gym_gallery import assim
from physical_gym_gallery.assim.toy_tank import tank_estimator, tank_truth
from physical_gym_gallery.assim.wrapper import BeliefEnv


@pytest.fixture(scope="module")
def tank():
    env = pg.make("toy-tank-v1")
    return env, env.default_params()


@pytest.mark.parametrize("method", ["enkf", "ekf", "variational"])
def test_tank_estimators_are_isolated(tank, method):
    env, p = tank
    assert all(assim.assert_isolated(env, p, tank_estimator(env, method=method)).values())


def test_a_reference_to_the_plant_is_found(tank):
    env, p = tank
    est = tank_estimator(env)
    est.hint = {"x": [lambda: env]}
    assert not assim.check_isolation(env, p, est)["no_plant_reference"]


def test_a_leak_of_the_hidden_state_is_found(tank, monkeypatch):
    """A wrapper that lets the true state reach the estimator must fail the bitwise test."""
    env, p = tank
    est = tank_estimator(env)
    real = BeliefEnv._after

    def leaky(self, state, s1, obs, action, key, info):
        level = jax.tree.leaves(getattr(s1, "hidden", s1))[1]
        return real(self, state, s1, dict(obs, level=obs["level"] + 1e-3 * jnp.asarray(level, jnp.float32)), action, key, info)
    monkeypatch.setattr(BeliefEnv, "_after", leaky)
    assert not assim.check_isolation(env, p, est)["hidden_state_ignored"]


def test_scores(tank):
    env, p = tank
    hold = lambda obs: jnp.stack([jnp.where(obs["level_valid"] > 0.5, obs["level"], jnp.nan), jnp.nan, jnp.nan, jnp.nan])
    r = assim.evaluate_reconstruction(env, p, tank_estimator(env), key=jax.random.PRNGKey(1), num_envs=64, num_steps=60, truth=tank_truth,
                                      hold=hold, bootstrap=50)
    assert r["hold_is_reading"].tolist() == [True, False, False, False]
    assert r["rmse"][0] < r["rmse_hold"][0]
    assert np.all((r["coverage90"] >= 0) & (r["coverage90"] <= 1)) and all(np.isfinite(r["rmse"]))
    assert "| level |" in r["table"]
    g = assim.evaluate_reconstruction(env, p, tank_estimator(env), key=jax.random.PRNGKey(1), num_envs=64, num_steps=60, truth=tank_truth,
                                      hold=hold, bootstrap=50, batch=32)
    np.testing.assert_allclose(g["rmse"], r["rmse"], rtol=0.4)
    with pytest.raises(ValueError):
        assim.evaluate_reconstruction(env, p, tank_estimator(env), num_envs=64, num_steps=5, truth=tank_truth, batch=50)

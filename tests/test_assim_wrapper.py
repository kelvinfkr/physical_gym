# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""obs="belief": same plant as obs="sensors", belief restarts with episodes, single = batch."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym import core
from physical_gym import assim
from physical_gym.core.rollout import random_policy, rollout
from physical_gym.core.wrappers import AutoReset, VecEnv


@pytest.fixture(scope="module")
def envs():
    s = core.make("toy-tank-v1")
    b = assim.make("toy-tank-v1", obs="belief", estimator_options={"members": 16}, outputs=("mean", "std", "ensemble"))
    return s, b, s.default_params()._replace(horizon=jnp.int32(12))


def test_same_plant_and_space(envs):
    s, b, p = envs
    ts, _ = rollout(s, p, random_policy(s, p), jax.random.PRNGKey(0), 30, 8)
    tb, _ = rollout(b, p, random_policy(b, p), jax.random.PRNGKey(0), 30, 8)
    assert np.array_equal(ts.reward, tb.reward)
    for k in ts.obs:
        assert np.array_equal(ts.obs[k], tb.obs[k]), k
    sp = b.observation_space(p)
    _, o = b.reset(jax.random.PRNGKey(1), p)
    assert bool(sp.contains(o)), {k: (v.shape, sp[k]) for k, v in o.items()}
    assert o["belief_mean"].shape == (2,) and o["belief_param_std"].shape == (2,)
    assert sp["belief_param_mean"].names == ["leak", "max_outflow"]


def test_reset_restarts_belief(envs):
    _, b, p = envs
    venv = VecEnv(AutoReset(b), 8)
    st, o = venv.reset(jax.random.PRNGKey(2), p)
    act = {"valve": jnp.full(8, 0.4), "measure": jnp.zeros(8, jnp.int32)}
    step = jax.jit(venv.step)
    for i in range(12):
        st, o, r, d, info = step(st, act, jax.random.PRNGKey(10 + i), p)
    d = np.asarray(d)                                  # overflow may have ended some episodes earlier
    assert d.any()
    assert np.array_equal(np.asarray(st.env_state.k) == 0, d)
    keys = jax.vmap(lambda k: jax.random.split(k)[1])(venv.keys(jax.random.PRNGKey(21)))
    st0, o0 = jax.vmap(b.reset, in_axes=(0, None))(keys, p)
    for k in o:
        np.testing.assert_allclose(np.asarray(o[k])[d], np.asarray(o0[k])[d], rtol=1e-6, atol=1e-7)
    assert float(jnp.abs(info["terminal_obs"]["belief_mean"] - o["belief_mean"])[d].max()) > 0


def test_single_equals_batch(envs):
    _, b, p = envs
    keys = jax.random.split(jax.random.PRNGKey(3), 5)
    acts = {"valve": jnp.linspace(0, 1, 5), "measure": jnp.zeros(5, jnp.int32)}
    st, _ = jax.vmap(b.reset, in_axes=(0, None))(keys, p)
    for i in range(4):
        kk = jax.vmap(lambda k: jax.random.fold_in(k, i))(keys)
        st_next, o, *_ = b.step_batch(st, acts, kk, p)
        for j in range(5):
            _, oj, *_ = b.step(jax.tree.map(lambda x: x[j], st), jax.tree.map(lambda x: x[j], acts), kk[j], p)
            for k in o:
                np.testing.assert_allclose(o[k][j], oj[k], rtol=2e-5, atol=1e-6)
        st = st_next


def test_policy_form_tracks_like_the_wrapper(envs):
    """The belief carried inside a policy gives the same quality of estimate as the wrapper."""
    s, b, p = envs
    p = p._replace(horizon=jnp.int32(40))
    seen = lambda key, obs: {"valve": jnp.clip(0.4 + 0.5 * (obs["belief_mean"][:, 0] - 1.0), 0, 1),
                             "measure": jnp.zeros(obs["level"].shape[0], jnp.int32)}
    pol = assim.belief_policy(b.est, seen, s, p)
    t1, last = rollout(s, p, pol, jax.random.PRNGKey(5), 100, 64)
    t2, _ = rollout(b, p, seen, jax.random.PRNGKey(5), 100, 64)
    assert abs(float(t1.reward.mean() - t2.reward.mean())) < 0.1 * abs(float(t2.reward.mean()))
    assert bool((last.carry.k < 40).all())            # the carried belief restarted with the episodes


def test_full_state_is_refused():
    e = core.make("toy-tank-v1", obs_level="full")
    with pytest.raises(ValueError):
        assim.BeliefEnv(e, assim.get_estimator(core.make("toy-tank-v1")))

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The JAX-native Gymnasium-style interface: make, reset, step, vectorisation, twins, rollouts."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.compat import (Autoreset, FlattenObservation, make, make_vec, model_state, rollout,
                                 rollout_return, rollout_value_and_grad)

KEY = jax.random.PRNGKey(0)
TWINS = ["CartPole-v1", "Pendulum-v1"]
IDS = TWINS + ["Acrobot-v1", "MountainCar-v0", "MountainCarContinuous-v0"]
CONTINUOUS = [("Pendulum-v1", {}), ("CartPole-v1", {"continuous": True}), ("MountainCarContinuous-v0", {})]


def tree_equal(a, b):
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    return len(la) == len(lb) and all(np.array_equal(x, y) for x, y in zip(la, lb))


@pytest.mark.parametrize("id", IDS + ["toy-tank-v1"])
def test_step_signature_and_spaces(id):
    env, params = make(id)
    obs, state = env.reset(KEY, params)
    assert bool(env.observation_space(params).contains(obs))
    out = jax.jit(env.step)(KEY, state, env.sample_action(KEY, params), params)
    obs, state, reward, terminated, truncated, info = out
    assert bool(env.observation_space(params).contains(obs))
    assert reward.shape == () and terminated.dtype == truncated.dtype == bool
    assert "truncated" not in info and "terminated" not in info
    again = env.step(KEY, env.reset(KEY)[1], env.sample_action(KEY))
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6), out, again)  # default params, pure


@pytest.mark.parametrize("id", TWINS)
def test_twin_has_same_spaces_and_other_dynamics(id):
    plant, p = make(id)
    twin, q = make(id, role="twin")
    assert plant.observation_space(p).to_dict() == twin.observation_space(q).to_dict()
    assert plant.action_space(p).to_dict() == twin.action_space(q).to_dict()
    assert twin.core.MISMATCH and plant.id != twin.id
    _, s = plant.reset(KEY, p)
    a = plant.sample_action(KEY, p)
    assert not np.allclose(plant.step(KEY, s, a, p)[0], twin.step(KEY, s, a, q)[0], atol=1e-5)
    draws = jax.vmap(twin.sample_params)(jax.random.split(KEY, 16))
    changed = {n for n in type(q)._fields if np.ptp(getattr(draws, n)) > 0}
    assert changed == set(twin.core.MISMATCH)


def test_unknown_twin_is_reported():
    with pytest.raises(KeyError, match="no twin model"):
        make("no-such-task-v0", role="twin")


@pytest.mark.parametrize("id", IDS)
def test_vector_env_equals_single_envs(id):
    """Batch of N equals N single runs (discrete parts exactly, floats to 32-bit rounding), across resets."""
    n, steps = 5, 60
    single = Autoreset(make(id, max_episode_steps=23)[0])
    venv, params = make_vec(id, n, max_episode_steps=23)
    keys = jax.random.split(KEY, n)
    acts = jax.vmap(lambda k: venv.sample_action(k, params))(jax.random.split(jax.random.PRNGKey(1), steps))

    def run(env, k0, acts):
        obs, s = env.reset(k0, params)

        def body(s, x):
            t, a = x
            k = jax.vmap(jax.random.fold_in, (0, None))(k0, t) if k0.ndim > 1 else jax.random.fold_in(k0, t)
            obs, s, r, term, trunc, info = env.step(k, s, a, params)
            return s, (obs, r, term, trunc, info["final_obs"])
        return obs, jax.lax.scan(body, s, (jnp.arange(steps), acts))[1]

    b0, batch = jax.jit(lambda: run(venv, keys, acts))()
    o0, ones = jax.jit(jax.vmap(lambda k, a: run(single, k, a), (0, 1)))(keys, acts)
    np.testing.assert_allclose(b0, o0, atol=1e-6)
    for x, y in zip(batch, ones):
        y = np.moveaxis(np.asarray(y), 0, 1)
        if y.dtype == bool:
            np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_allclose(x, y, atol=2e-5, rtol=1e-5)
    assert (np.asarray(batch[2]) | np.asarray(batch[3])).any()


def test_randomized_instances_change_at_every_reset():
    venv, params = make_vec("Pendulum-v1", 4, role="twin", randomize=True, max_episode_steps=3)
    _, s = venv.reset(KEY, params)
    m0 = s.env_state.env_state.params.mass
    assert len(np.unique(m0)) == 4
    for t in range(3):
        _, s, *_ = venv.step(jax.random.PRNGKey(t), s, jnp.zeros((4, 1)), params)
        m = s.env_state.env_state.params.mass
        assert np.array_equal(m, m0) == (t < 2)


def test_batched_params():
    venv, params = make_vec("Pendulum-v1", 3, batched_params=True)
    params = params._replace(mass=jnp.asarray([0.5, 1.0, 2.0]))
    _, s = venv.reset(KEY, params)
    s = jax.tree.map(lambda x: jnp.broadcast_to(x[:1], x.shape), s)
    obs = venv.step(KEY, s, jnp.ones((3, 1)), params)[0]
    assert len(np.unique(np.asarray(obs[:, 2]))) == 3


def test_state_from_observation():
    env, params = make("CartPole-v1")
    obs, state = env.reset(KEY, params)
    assert tree_equal(model_state(env, obs, params), state)
    for id in IDS:
        env, params = make(id)
        obs, state = env.reset(KEY, params)
        np.testing.assert_allclose(model_state(env, obs, params)[:-1], state[:-1], atol=1e-6)


# ---- rollout ------------------------------------------------------------------------------------
@pytest.mark.parametrize("id,kw", CONTINUOUS)
def test_rollout_equals_stepping(id, kw):
    env, params = make(id, **kw)
    _, s0 = env.reset(KEY, params)
    acts = jax.random.uniform(KEY, (12, 1), minval=-1, maxval=1)
    r = rollout(env, s0, acts, params)
    s, tot = s0, 0.0
    for t in range(12):
        obs, s, rew, *_ = env.step(KEY, s, acts[t], params)
        tot += float(rew)
        np.testing.assert_allclose(r.obs[t], obs, atol=1e-5)
    np.testing.assert_allclose(r.total, tot, rtol=1e-5)
    assert np.asarray(r.active).all()


def test_rollout_freezes_after_the_episode_ends():
    env, params = make("CartPole-v1", continuous=True)
    _, s0 = env.reset(KEY, params)
    r = rollout(env, s0, jnp.ones((60, 1)), params, terminal_value=lambda o: 1e6)
    n = int(np.argmax(r.terminated)) + 1
    assert n < 60 and float(r.total) == n and int(r.active.sum()) == n  # no terminal value either
    assert np.asarray(r.reward[n:] == 0).all() and np.asarray(r.obs[n:] == r.obs[n - 1]).all()
    short, p = make("Pendulum-v1", max_episode_steps=4)
    _, s0 = short.reset(KEY, p)
    r = rollout(short, s0, jnp.ones((9, 1)), p, discount=0.5, terminal_value=lambda o: 1000.0)
    want = np.sum(np.asarray(r.reward[:4]) * 0.5 ** np.arange(4)) + 1000.0 * 0.5 ** 4
    np.testing.assert_allclose(r.total, want, rtol=1e-6)  # a time limit keeps the terminal value


@pytest.mark.parametrize("id,kw", CONTINUOUS)
def test_gradient_matches_finite_differences(id, kw):
    """In float64: relative error of d return / d actions against central differences."""
    from physical_gym.envs.classic.parity import x64
    cost = lambda o, a, r: -(jnp.sum(jnp.square(o)) + 0.01 * jnp.sum(jnp.square(a)))
    fn = None if id.startswith("Pendulum") else cost
    with x64(True):
        env, params = make(id, dtype=jnp.float64, role="twin" if id in TWINS else "plant", **kw)
        _, s0 = env.reset(KEY, params)
        acts = jax.random.uniform(KEY, (10, 1), jnp.float64, -0.8, 0.8)
        v, g = rollout_value_and_grad(env, s0, acts, params, reward_fn=fn)
        _, gr = rollout_value_and_grad(env, s0, acts, params, reward_fn=fn, remat=True)
        h = 1e-6
        eye = jnp.eye(10, dtype=jnp.float64)[:, :, None] * h
        f = jax.jit(jax.vmap(lambda d: rollout_return(env, s0, acts + d, params, reward_fn=fn)))
        fd = (f(eye) - f(-eye)) / (2 * h)
        np.testing.assert_allclose(g[:, 0], fd, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(gr, g, rtol=1e-12)
        assert float(jnp.max(jnp.abs(g))) > 1e-3


def test_planning_improves_the_plan():
    """The advertised few-line gradient planner lowers the pendulum's cost on the twin and the plant."""
    model, mp = make("Pendulum-v1", role="twin")
    plant, p = make("Pendulum-v1")
    state = model_state(model, jnp.asarray([np.cos(0.6), np.sin(0.6), 0.0]), mp)
    acts = jnp.zeros((20, 1))
    before = rollout_return(plant, state, acts, p)
    grad = jax.jit(lambda a: rollout_value_and_grad(model, state, a, mp))
    for _ in range(100):
        v, g = grad(acts)
        acts = jnp.clip(acts + 0.05 * g, -2, 2)
    assert float(rollout_return(plant, state, acts, p)) > float(before) + 5.0


def test_rollout_refuses_unsuitable_input():
    env, params = make("CartPole-v1")
    _, s = env.reset(KEY, params)
    with pytest.raises(TypeError, match="continuous"):
        rollout_value_and_grad(env, s, jnp.ones(5, jnp.int32), params)
    venv, params = make_vec("Pendulum-v1", 2)
    with pytest.raises(ValueError, match="single model"):
        rollout(venv, venv.reset(KEY, params)[1], jnp.zeros((3, 2, 1)), params)


def test_flatten_dictionary_observation():
    env, params = make("toy-tank-v1")
    flat = FlattenObservation(env)
    obs, s = flat.reset(KEY, params)
    sp = flat.observation_space(params)
    assert obs.shape == sp.shape and len(sp.names) == sp.shape[0] and bool(sp.contains(obs))


def test_works_without_gymnasium():
    """The package must import and run when `gymnasium` is not installed."""
    import subprocess
    import sys
    code = ("import sys; sys.modules['gymnasium'] = None\n"
            "import physical_gym.compat as c, jax\n"
            "e, p = c.make('Pendulum-v1'); e.reset(jax.random.PRNGKey(0), p)\n")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


# ---- what the agent sees ----------------------------------------------------------------------------
def test_observation_choice():
    full, p = make("toy-tank-v1", obs="full")
    sens, q = make("toy-tank-v1", obs="sensors")
    assert "leak" in full.observation_space(p).spaces and "leak" not in sens.observation_space(q).spaces
    with pytest.raises(ValueError, match="fully observed"):
        make("Pendulum-v1", obs="sensors")
    with pytest.raises(ValueError, match="obs must be"):
        make("toy-tank-v1", obs="state")


def test_belief_observation():
    """The estimator's belief joins the readings; the plant underneath is unchanged; resets restart it."""
    pytest.importorskip("physical_gym.assim")
    n = 3
    venv, params = make_vec("toy-tank-v1", n, obs="belief", max_episode_steps=6)
    raw, _ = make_vec("toy-tank-v1", n, obs="sensors", max_episode_steps=6)
    acts = {"valve": jnp.full(n, 0.4), "measure": jnp.zeros(n, jnp.int32)}
    (o, s), (o_, s_) = venv.reset(KEY, params), raw.reset(KEY, params)
    step, step_ = jax.jit(venv.step), jax.jit(raw.step)
    sp = venv.single_observation_space(params)
    for t in range(14):
        assert set(o_) < set(o) and {"belief_mean", "belief_std"} <= set(o)
        for k in o_:
            np.testing.assert_allclose(o[k], o_[k], rtol=1e-6)
        assert bool(jax.vmap(sp.contains)(o).all())
        k = jax.random.PRNGKey(t)
        o, s, r, te, tr, info = step(k, s, acts, params)
        o_, s_, r_, te_, tr_, _ = step_(k, s_, acts, params)
        np.testing.assert_allclose(r, r_, rtol=1e-6)
        if bool(tr.all()):
            assert (np.asarray(s.env_state.env_state.k) == 0).all()  # belief restarted with the episode
            assert not np.allclose(info["final_obs"]["belief_mean"], o["belief_mean"])
    flat = FlattenObservation(venv)
    assert flat.reset(KEY, params)[0].shape == (n,) + flat.single_observation_space(params).shape

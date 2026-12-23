# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import Counter, CounterBatch, CounterParams

from physical_gym.core import (AutoReset, EpisodeStats, FreezeDone, History, VecEnv, WithPrivileged,
                               ensemble_step, index_tree, stack_trees, tile_params)

K = jax.random.PRNGKey


def _run(venv, params, n, key=0):
    s, o = venv.reset(K(key), params)
    step = jax.jit(venv.step)
    out = []
    for i in range(n):
        a = jnp.zeros(venv.num_envs)
        s, o, r, d, info = step(s, a, jax.random.fold_in(K(key + 1), i), params)
        out.append((o, r, d, info))
    return s, out


def test_autoreset_semantics(counter):
    p = counter.default_params()  # length 3
    env = AutoReset(counter)
    s, o = env.reset(K(0), p)
    step = jax.jit(env.step)
    rewards, dones = [], []
    for i in range(7):
        s, o, r, d, info = step(s, 0.5, K(10 + i), p)
        rewards.append(float(r))
        dones.append(bool(d))
        if d:
            # returned obs is the FIRST obs of the new episode; terminal obs is the old one
            assert int(o["t"]) == 0 and int(info["terminal_obs"]["t"]) == 3
            assert float(info["episode_return"]) == 6.0 and int(info["episode_length"]) == 3
            assert bool(info["truncated"])
        else:
            assert int(info["terminal_obs"]["t"]) == int(o["t"])
    assert rewards == [1, 2, 3, 1, 2, 3, 1]
    assert dones == [False, False, True, False, False, True, False]
    # the reset after done used the step's key: x restarts from a fresh uniform, not x + gain*a
    assert 0.0 <= float(s.env_state.x) - 0.5 <= 1.0


def test_freeze_done(counter):
    p = counter.default_params()
    env = FreezeDone(counter)
    s, o = env.reset(K(0), p)
    for i in range(5):
        s, o, r, d, info = env.step(s, 1.0, K(i), p)
    assert bool(d) and float(r) == 0.0 and int(o["t"]) == 3 and int(s.env_state.t) == 3
    assert bool(info["frozen"]) and bool(info["converged"])
    assert all(float(v) == 0.0 for v in jax.tree.leaves(info["costs"]))

    # Also verify on TankEnv that post-done measurement actions do not leak costs or event flags
    from physical_gym.envs.toy_tank.plant import TankEnv
    tank = FreezeDone(TankEnv("sensors"))
    tp = tank.default_params()._replace(horizon=jnp.int32(2))
    ts, _ = tank.reset(K(0), tp)
    a0 = {"valve": jnp.float32(0.4), "measure": jnp.int32(0)}
    a1 = {"valve": jnp.float32(0.4), "measure": jnp.int32(1)}
    ts, _, _, d1, _ = tank.step(ts, a0, K(1), tp)
    ts, _, _, d2, _ = tank.step(ts, a0, K(2), tp)
    assert not bool(d1) and bool(d2)
    ts, _, r3, d3, i3 = tank.step(ts, a1, K(3), tp)
    assert bool(d3) and float(r3) == 0.0 and bool(i3["frozen"]) and bool(i3["converged"])
    assert float(i3["costs"]["measurement"]) == 0.0 and not bool(i3["measured"])


def test_episode_stats_outside_autoreset(counter):
    p = CounterParams(jnp.int32(4), jnp.float32(1.0))
    venv = VecEnv(EpisodeStats(AutoReset(counter)), 3)
    s, out = _run(venv, p, 9)
    info = out[-1][3]
    assert np.all(np.asarray(info["num_episodes"]) == 2)
    assert np.all(np.asarray(info["returned_episode_return"]) == 10.0)
    assert np.all(np.asarray(info["returned_episode_length"]) == 4)


def test_vmap_equals_loop_and_reproducible(counter):
    p = counter.default_params()
    n = 5
    venv = VecEnv(AutoReset(counter), n)
    s, o = venv.reset(K(3), p)
    a = jnp.linspace(-1, 1, n)
    s1, o1, r1, d1, i1 = jax.jit(venv.step)(s, a, K(4), p)
    env = AutoReset(counter)
    keys0, keys1 = jax.random.split(K(3), n), jax.random.split(K(4), n)
    for i in range(n):
        si, oi = env.reset(keys0[i], p)
        si, oi, ri, di, _ = env.step(si, a[i], keys1[i], p)
        np.testing.assert_allclose(oi["x"], o1["x"][i])
        np.testing.assert_allclose(oi["u"], o1["u"][i])
        assert float(ri) == float(r1[i])
    s2, o2, *_ = jax.jit(venv.step)(*venv.reset(K(3), p)[:1], a, K(4), p)
    np.testing.assert_array_equal(o2["u"], o1["u"])           # same keys -> same result
    s3, o3, *_ = venv.step(s, a, K(5), p)
    assert not np.allclose(o3["u"], o1["u"])                   # different key -> different draws


def test_per_env_params(counter):
    n = 3
    params = CounterParams(jnp.array([2, 3, 4], jnp.int32), jnp.array([1.0, 2.0, 3.0]))
    venv = VecEnv(EpisodeStats(AutoReset(counter)), n, batched_params=True)
    s, o = venv.reset(K(0), params)
    step = jax.jit(venv.step)
    for i in range(12):
        s, o, r, d, info = step(s, jnp.ones(n), K(i + 1), params)
    assert np.asarray(info["returned_episode_length"]).tolist() == [2, 3, 4]
    assert np.asarray(info["num_episodes"]).tolist() == [6, 4, 3]
    assert venv.default_params().length.shape == (n,)
    tiled = tile_params(counter.default_params(), 4)
    assert tiled.gain.shape == (4,)


def test_step_batch_used_and_equal_to_vmap(counter_batch):
    p = counter_batch.default_params()
    n = 6
    CounterBatch.traced_batch = 0
    venv = VecEnv(EpisodeStats(AutoReset(counter_batch)), n)
    assert venv.uses_step_batch
    ref = VecEnv(EpisodeStats(AutoReset(Counter())), n)
    s, o = venv.reset(K(0), p)
    sr, orr = ref.reset(K(0), p)
    a = jnp.linspace(-1, 1, n) * 40.0
    for i in range(4):
        s, o, r, d, info = jax.jit(venv.step)(s, a, K(i), p)
        sr, orr, rr, dr, infor = jax.jit(ref.step)(sr, a, K(i), p)
        np.testing.assert_allclose(info["sqrt"], infor["sqrt"], rtol=1e-6)
        np.testing.assert_array_equal(o["u"], orr["u"])
        np.testing.assert_array_equal(d, dr)
    assert CounterBatch.traced_batch >= 1


def test_history_and_privileged(counter):
    p = counter.default_params()
    env = AutoReset(WithPrivileged(History(counter, 3), flatten=True))
    s, o = env.reset(K(0), p)
    assert o["x"].shape == (3,) and np.all(np.asarray(o["x"]) == float(o["x"][0]))
    s, o2, r, d, info = env.step(s, 1.0, K(1), p)
    assert float(o2["x"][-1]) == pytest.approx(float(o["x"][0]) + 1.0)
    assert float(o2["x"][1]) == float(o["x"][0])
    assert info["privileged"].shape == (2,)  # flattened CounterState (t, x)
    # privileged does not alter the obs
    plain = AutoReset(History(counter, 3))
    sp, op = plain.reset(K(0), p)
    _, op2, *_ = plain.step(sp, 1.0, K(1), p)
    for k in op2:
        np.testing.assert_array_equal(op2[k], o2[k])
    assert "privileged" not in plain.step(sp, 1.0, K(1), p)[4]
    assert env.observation_space(p)["x"].shape == (3,)


def test_ensemble_step_equals_loop(counter):
    p = counter.default_params()
    n = 4
    states = stack_trees([counter.reset(k, p)[0] for k in jax.random.split(K(0), n)])
    keys = jax.random.split(K(1), n)
    believed = CounterParams(jnp.full(n, 10, jnp.int32), jnp.array([0.5, 1.0, 1.5, 2.0]))
    out = ensemble_step(counter, states, jnp.float32(1.0), keys, believed, batched_params=True)
    for i in range(n):
        si, oi, ri, di, _ = counter.step(index_tree(states, i), 1.0, keys[i], index_tree(believed, i))
        np.testing.assert_allclose(out[0].x[i], si.x)
        np.testing.assert_allclose(out[1]["u"][i], oi["u"])
    # shared params path, with an env that has step_batch
    cb = CounterBatch()
    out2 = ensemble_step(cb, states, jnp.float32(1.0), keys, p)
    np.testing.assert_allclose(out2[0].x, states.x + 1.0)


def test_statistics_of_a_frozen_rollout_count_each_episode_once():
    """Without auto-reset `done` stays up after the end. Those steps are no episodes: the count, the last
    return and the last length stay those of the one episode, and the record marks one first observation."""
    from physical_gym.core.rollout import rollout
    env = Counter()
    params = CounterParams(jnp.int32(1), jnp.float32(1.0))              # every episode: one step that pays 1
    tr, _ = rollout(env, params, lambda key, obs: jnp.zeros(2), jax.random.PRNGKey(0), 3, 2,
                    auto_reset=False, episode_stats=True)
    assert np.asarray(tr.done).all()                                    # what FreezeDone promises its callers
    np.testing.assert_array_equal(tr.info["num_episodes"][:, 0], [1, 1, 1])
    np.testing.assert_array_equal(tr.info["returned_episode_return"][:, 0], [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(tr.info["returned_episode_length"][:, 0], [1, 1, 1])
    np.testing.assert_array_equal(tr.info["returned_episode"][:, 0], [True, False, False])
    np.testing.assert_array_equal(tr.first[:, 0], [True, False, False])

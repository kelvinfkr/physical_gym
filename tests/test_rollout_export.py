# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import Counter, CounterParams

from physical_gym.core import (EnsembleKalman, Policy, export_rollout, load_rollout,
                               random_policy, rollout)
from physical_gym.envs.toy_tank.plant import TankEnv

K = jax.random.PRNGKey


def test_rollout_shapes_random_policy():
    env = TankEnv()
    p = env.default_params()
    tr, last = rollout(env, p, random_policy(env, p), K(0), 30, 4)
    assert tr.reward.shape == (30, 4) and tr.done.shape == (30, 4)
    assert tr.obs["level"].shape == (30, 4) and tr.action["valve"].shape == (30, 4)
    assert tr.info["costs"]["tracking"].shape == (30, 4)
    assert bool(tr.first[0].all())
    # continue from the last state
    tr2, _ = rollout(env, p, random_policy(env, p), K(1), 10, 4, init=last)
    assert tr2.reward.shape == (10, 4)


def test_carry_reset_on_done_and_done_flag():
    env = Counter()
    p = CounterParams(jnp.int32(3), jnp.float32(1.0))

    def apply(pp, carry, obs, done, key):
        # carry counts steps since the episode start; it must arrive reset to 0 where done
        bad = jnp.where(done, carry, 0)  # rollout already reset it
        carry = carry + 1 + 1000 * bad
        return carry.astype(jnp.float32) * pp, carry

    pol = Policy(apply, lambda n: jnp.zeros(n, jnp.int32))
    tr, last = rollout(env, p, pol, K(0), 7, 2, policy_params=jnp.float32(1.0),
                       episode_stats=True)
    assert np.asarray(tr.action[:, 0]).tolist() == [1, 2, 3, 1, 2, 3, 1]
    assert np.asarray(tr.first[:, 1]).tolist() == [True, False, False, True, False, False, True]
    assert np.asarray(tr.done[:, 0]).tolist() == [False, False, True] * 2 + [False]
    assert np.all(np.asarray(tr.info["returned_episode_return"][-1]) == 6.0)


def test_rollout_reproducible_and_env_noise_independent_of_policy():
    env = TankEnv("full")
    p = env.default_params()
    pol_a = lambda key, obs: {"valve": jnp.full(obs["level"].shape, 0.3), "measure": jnp.zeros(obs["level"].shape, jnp.int32)}  # noqa: E731
    tr1, _ = rollout(env, p, pol_a, K(0), 20, 3)
    tr2, _ = rollout(env, p, pol_a, K(0), 20, 3)
    np.testing.assert_array_equal(tr1.obs["level"], tr2.obs["level"])
    tr3, _ = rollout(env, p, random_policy(env, p), K(0), 20, 3)
    np.testing.assert_array_equal(tr1.obs["inflow"][:5], tr3.obs["inflow"][:5])  # same exogenous noise


@pytest.mark.parametrize("layout", ["frame_major", "variable_major"])
@pytest.mark.parametrize(("steps", "frame_steps"), [
    (0, [0]),
    (2, [0, 2]),
    (11, [0, 3, 6, 9, 11]),
    (12, [0, 3, 6, 9, 12]),
])
def test_export_roundtrip(tmp_path, layout, steps, frame_steps):
    env = Counter()
    p = CounterParams(jnp.int32(100), jnp.float32(1.0))
    pol = lambda key, obs: jnp.full(obs["x"].shape, 0.5)  # noqa: E731
    meta = export_rollout(env, p, pol, K(0), jnp.int32(steps), 3, tmp_path,
                          policy_name="half", seed=0, layout=layout)
    m, fr, series, _ = load_rollout(tmp_path)
    assert m == json.loads(json.dumps(meta))
    n_frames = len(frame_steps)
    assert m["frames"]["count"] == n_frames and m["frames"]["step_index"] == frame_steps
    x0 = fr["x"][0, 0]
    np.testing.assert_allclose(fr["x"][:, 0], x0 + 0.5 * np.array(frame_steps), rtol=1e-6)
    np.testing.assert_allclose(fr["grid"], np.broadcast_to(fr["x"][:, :1, None], (n_frames, 2, 3)))
    assert (tmp_path / "frames.bin").stat().st_size == n_frames * 7 * 4
    assert series["reward"] == list(range(1, steps + 1)) and len(series.get("action", [])) == steps
    assert m["render"]["variables"]["x"]["unit"] == "1"


def test_export_short_rollout_without_jit(tmp_path, counter):
    def policy(key, obs):
        return jnp.ones_like(obs["x"])

    with jax.disable_jit():
        meta = export_rollout(counter, counter.default_params(), policy, K(0), 2, 3, tmp_path)
    assert meta["frames"]["step_index"] == [0, 2]


@pytest.mark.parametrize("steps", [4, 10])
def test_export_stops_at_done(tmp_path, steps):
    env = Counter()
    p = CounterParams(jnp.int32(4), jnp.float32(1.0))
    pol = lambda key, obs: jnp.ones(obs["x"].shape)  # noqa: E731
    export_rollout(env, p, pol, K(0), steps, 3, tmp_path)
    m, fr, series, events = load_rollout(tmp_path)
    assert m["steps"] == 4 and m["frames"]["step_index"] == [0, 3, 4]
    np.testing.assert_allclose(fr["x"][2, 0] - fr["x"][0, 0], 4.0, rtol=1e-6)
    assert series["done"] == [False, False, False, True]
    assert [e["type"] for e in events][-2:] == ["end", "truncated"]


def test_export_with_estimator(tmp_path):
    env = TankEnv("sensors", period=4, delay=2)
    p = env.default_params()
    est = EnsembleKalman(env, p, 32, env.twin_vec, env.twin_set, env.observation_operator, 2,
                         env.TWIN_NAMES, env.validate)
    pol = lambda key, obs: {"valve": jnp.full(obs["level"].shape, 0.4), "measure": jnp.zeros(obs["level"].shape, jnp.int32)}  # noqa: E731
    export_rollout(env, p, pol, K(0), 39, 5, tmp_path / "partial", estimator=est)
    m, fr, series, _ = load_rollout(tmp_path / "partial")
    assert m["frames"]["step_index"][-2:] == [35, 39]
    assert fr["est/mean"].shape == (fr["level"].shape[0], 3) and "obs/level" in fr
    assert m["twin"]["estimated_variables"] == ["level", "z", "leak"]
    assert len(series["twin/obs/value"]) == m["steps"] and "twin/stats/n_used" in series
    err = np.abs(fr["est/mean"][1:, 0] - fr["level"][1:, 0])
    assert np.all(err < 4 * fr["est/std"][1:, 0] + 0.05)
    # The dense reference uses the same split size and captures step 39 directly.
    export_rollout(env, p, pol, K(0), 40, 1, tmp_path / "dense", estimator=est)
    _, dense, _, _ = load_rollout(tmp_path / "dense")
    for name in fr:
        np.testing.assert_allclose(fr[name][-1], dense[name][39], rtol=1e-6, atol=1e-7,
                                   err_msg=name)


def test_rollout_jit_false_matches_jit_true():
    import importlib
    rollout_mod = importlib.import_module("physical_gym.core.rollout")
    env = Counter()
    p = CounterParams(jnp.int32(5), jnp.float32(1.0))
    traces = []

    def traced_policy(key, obs):
        traces.append(1)
        return jnp.ones(obs["x"].shape, jnp.float32)

    rollout_mod._compiled.cache_clear()
    tr_eager1, _ = rollout(env, p, traced_policy, K(0), 6, 2, jit=False)
    tr_eager2, _ = rollout(env, p, traced_policy, K(0), 6, 2, jit=False)
    assert rollout_mod._compiled.cache_info().currsize == 0
    assert len(traces) == 2  # lax.scan traced twice without outer jit cache

    tr_jit, _ = rollout(env, p, traced_policy, K(0), 6, 2, jit=True)
    assert rollout_mod._compiled.cache_info().currsize == 1
    np.testing.assert_allclose(tr_eager1.reward, tr_jit.reward)
    np.testing.assert_allclose(tr_eager1.reward, tr_eager2.reward)


def test_export_freezes_belief_and_reward_after_done(tmp_path):
    env = TankEnv("sensors", period=1, delay=0)
    p = env.default_params()._replace(horizon=jnp.int32(3))
    est = EnsembleKalman(env, p, 16, env.twin_vec, env.twin_set, env.observation_operator, 2,
                         env.TWIN_NAMES, env.validate)
    pol = lambda key, obs: {"valve": jnp.full(obs["level"].shape, 0.4), "measure": jnp.zeros(obs["level"].shape, jnp.int32)}  # noqa: E731
    export_rollout(env, p, pol, K(0), 8, 3, tmp_path / "full", stop_at_done=False, estimator=est)
    m, fr_full, series_full, _ = load_rollout(tmp_path / "full")
    assert m["steps"] == 8 and m["frames"]["step_index"] == [0, 3, 6, 8]
    # Rewards after step 3 (index >= 3) must be zero, and est/mean must stay frozen across frames 1..3
    assert all(r == 0.0 for r in series_full["reward"][3:])
    np.testing.assert_array_equal(fr_full["est/mean"][1], fr_full["est/mean"][2])
    np.testing.assert_array_equal(fr_full["est/mean"][1], fr_full["est/mean"][3])


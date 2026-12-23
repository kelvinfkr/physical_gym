# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Autoreset (terminal observations), time limits, episode statistics, normalisation, actions."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.compat import (Autoreset, ClipAction, NormalizeObservation, NormalizeReward,
                                 RecordEpisodeStatistics, RescaleAction, TimeLimit, make, make_vec)

KEY = jax.random.PRNGKey(0)
N = 6


def run(env, params, steps, action, key=KEY):
    """List of (state_before, step outputs) with a fixed action."""
    obs, s = env.reset(key, params)
    step, out = jax.jit(env.step), []
    for t in range(steps):
        new = step(jax.random.PRNGKey(100 + t), s, action, params)
        out.append((obs, s) + tuple(new))
        obs, s = new[0], new[1]
    return out


def test_same_step_autoreset_returns_both_observations():
    """At an episode end `obs` starts the new episode and info["final_obs"] is the true successor."""
    env, params = make_vec("CartPole-v1", N)
    raw, _ = make("CartPole-v1")
    ended = 0
    for obs, s, o1, s1, r, term, trunc, info in run(env, params, 40, jnp.ones(N, jnp.int32)):
        true_next = jax.vmap(raw.step, (None, 0, None, None))(KEY, s.env_state, 1, params)[0]
        np.testing.assert_allclose(info["final_obs"], true_next, atol=1e-6)
        done = np.asarray(term | trunc)
        np.testing.assert_array_equal(info["_final_obs"], done)
        np.testing.assert_array_equal(np.asarray(o1)[~done], np.asarray(info["final_obs"])[~done])
        assert (np.abs(np.asarray(o1)[done]) <= 0.05).all()                      # a fresh start state
        assert (np.abs(np.asarray(info["final_obs"])[done, 2]) > 0.2094).all()   # the fallen pole
        assert (np.asarray(s1.env_state.t)[done] == 0).all()
        assert (np.asarray(r) == 1.0).all()
        ended += done.sum()
    assert ended >= 2 * N


def test_next_step_autoreset_spends_one_step_on_the_reset():
    env, params = make_vec("CartPole-v1", N, autoreset_mode="next_step")
    prev_done, resets = np.zeros(N, bool), 0
    for obs, s, o1, s1, r, term, trunc, info in run(env, params, 40, jnp.ones(N, jnp.int32)):
        done = np.asarray(term | trunc)
        np.testing.assert_array_equal(s.needs_reset, prev_done)
        assert not done[prev_done].any() and (np.asarray(r)[prev_done] == 0).all()
        assert (np.asarray(r)[~prev_done] == 1).all()
        assert (np.abs(np.asarray(o1)[prev_done]) <= 0.05).all()
        assert (np.abs(np.asarray(o1)[done, 2]) > 0.2094).all()
        assert "final_obs" not in info
        resets, prev_done = resets + prev_done.sum(), done
    assert resets >= N


def test_truncation_bootstrap_target():
    """r + gamma V(final_obs) equals the target of an episode that was never cut; V(obs) does not."""
    env, params = make_vec("Pendulum-v1", N, max_episode_steps=5)
    free, _ = make("Pendulum-v1")
    value = lambda o: -o[..., 0] - 0.1 * jnp.square(o[..., 2])
    for obs, s, o1, s1, r, term, trunc, info in run(env, params, 10, jnp.ones((N, 1))):
        o_true = jax.vmap(free.step, (None, 0, None, None))(KEY, s.env_state.env_state, jnp.ones(1), params)[0]
        good = r + 0.99 * (1 - term) * value(info["final_obs"])
        np.testing.assert_allclose(good, r + 0.99 * value(o_true), rtol=1e-5)
        if bool(trunc.all()):
            assert float(jnp.max(jnp.abs(value(o1) - value(o_true)))) > 0.1
    assert not bool(term.any())


def test_time_limit_and_natural_limit():
    env, params = make("Pendulum-v1")
    s = env.reset(KEY, params)[1]._replace(t=jnp.int32(199))
    _, _, _, term, trunc, _ = env.step(KEY, s, jnp.zeros(1), params)
    assert bool(trunc) and not bool(term)
    env = TimeLimit(env, 3)
    flags = [bool(x[6]) for x in run(env, params, 4, jnp.zeros(1))]
    assert flags == [False, False, True, True]
    # terminated and truncated may both be true in the same step
    cart, p = make("CartPole-v1")
    s = cart.reset(KEY, p)[1]._replace(t=jnp.int32(499), theta=jnp.float32(0.3))
    _, _, _, term, trunc, _ = cart.step(KEY, s, 1, p)
    assert bool(term) and bool(trunc)


@pytest.mark.parametrize("mode", ["same_step", "next_step"])
@pytest.mark.parametrize("vector", [True, False])
def test_episode_statistics(mode, vector):
    env = make_vec("CartPole-v1", N, autoreset_mode=mode)[0] if vector else Autoreset(make("CartPole-v1")[0], mode)
    env, params = RecordEpisodeStatistics(env), env.default_params
    act = jnp.ones(env.batch_shape, jnp.int32)
    length, n = np.zeros(env.batch_shape, int), 0
    for obs, s, o1, s1, r, term, trunc, info in run(env, params, 45, act):
        length = length + (np.asarray(r) == 1)     # reset steps have reward 0
        done = np.asarray(term | trunc)
        np.testing.assert_array_equal(info["_episode"], done)
        np.testing.assert_array_equal(info["episode"]["l"], np.where(done, length, 0))
        np.testing.assert_array_equal(info["episode"]["r"], np.where(done, length, 0))
        length, n = np.where(done, 0, length), n + done.sum()
    assert n >= 3


def test_normalize_observation_statistics():
    venv, params = make_vec("Pendulum-v1", N, max_episode_steps=7)
    env = NormalizeObservation(venv)
    seen = [np.asarray(venv.reset(KEY, params)[0])]
    raw = run(venv, params, 20, jnp.ones((N, 1)))
    out = run(env, params, 20, jnp.ones((N, 1)))
    for a, b in zip(raw, out):
        seen.append(np.asarray(a[2]))
        allx = np.concatenate(seen).astype(np.float64)
        rms = b[3].rms
        np.testing.assert_allclose(rms.mean, allx.mean(0), rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(rms.var, allx.var(0), rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(b[2], (a[2] - rms.mean) / jnp.sqrt(rms.var + 1e-8), rtol=1e-3, atol=2e-3)
        np.testing.assert_allclose(b[7]["final_obs"], (a[7]["final_obs"] - rms.mean) / jnp.sqrt(rms.var + 1e-8),
                                   rtol=1e-3, atol=2e-3)
    # evaluation with frozen training statistics
    ev = NormalizeObservation(venv, update=False)
    obs, s = ev.reset(KEY, params, rms=rms)
    np.testing.assert_allclose(obs, (seen[0] - rms.mean) / jnp.sqrt(rms.var + 1e-8), rtol=1e-4, atol=1e-4)
    assert np.array_equal(ev.step(KEY, s, jnp.ones((N, 1)), params)[1].rms.mean, rms.mean)


def test_normalize_reward_follows_the_discounted_return():
    venv, params = make_vec("Pendulum-v1", N, max_episode_steps=7)
    raw = run(venv, params, 20, jnp.ones((N, 1)))
    out = run(NormalizeReward(venv, gamma=0.9), params, 20, jnp.ones((N, 1)))
    acc, seen = np.zeros(N), []
    for a, b in zip(raw, out):
        acc = acc * 0.9 + np.asarray(a[4], np.float64)
        seen.append(acc.copy())
        var = np.concatenate(seen).var()
        np.testing.assert_allclose(b[4], np.asarray(a[4]) / np.sqrt(var + 1e-8), rtol=2e-3)
        acc = np.where(np.asarray(a[6]), 0.0, acc)


def test_wrong_order_is_refused():
    env, _ = make("Pendulum-v1")
    for w in (RecordEpisodeStatistics, NormalizeObservation, NormalizeReward):
        with pytest.raises(ValueError, match="outside Autoreset"):
            Autoreset(w(env))
    with pytest.raises(ValueError, match="inside Autoreset"):
        TimeLimit(Autoreset(env), 5)


def test_action_wrappers():
    env, params = make("Pendulum-v1")
    _, s = env.reset(KEY, params)
    ref = env.step(KEY, s, jnp.asarray([1.0]), params)[0]
    np.testing.assert_allclose(RescaleAction(env).step(KEY, s, jnp.asarray([0.5]), params)[0], ref)
    np.testing.assert_allclose(ClipAction(env).step(KEY, s, jnp.asarray([9.0]), params)[0],
                               env.step(KEY, s, jnp.asarray([2.0]), params)[0])
    v = RescaleAction(make_vec("Pendulum-v1", 3)[0])
    a = v.sample_action(KEY, params)
    assert a.shape == (3, 1) and bool(v.action_space(params).contains(a))


class _Scripted:
    """Two parallel copies of a stream of unit rewards whose second step terminates the episode."""

    def __init__(self, mode):
        self.autoreset_mode, self.batch_shape, self.num_envs = mode, (2,), 2
        # next-step autoreset spends one step, with no reward, on the reset
        self.reward = (1.0, 1.0, 1.0) if mode == "same_step" else (1.0, 1.0, 0.0, 1.0)

    def reset(self, key, params=None):
        return jnp.zeros((2, 1)), jnp.int32(0)

    def step(self, key, state, action, params=None):
        r = jnp.full((2,), jnp.asarray(self.reward)[state], jnp.float32)
        end = jnp.full((2,), state == 1)
        return jnp.zeros((2, 1)), state + 1, r, end, jnp.zeros((2,), bool), {}


@pytest.mark.parametrize("mode", ["same_step", "next_step"])
def test_episodic_reward_normalisation_keeps_the_terminal_step_and_starts_each_episode_from_zero(mode):
    """Discount 0.5: the discounted sums seen are 1, 1.5 (the terminal step) and, in the new episode, 1."""
    env = NormalizeReward(_Scripted(mode), gamma=0.5, episodic=True)
    _, s = env.reset(KEY)
    seen, variances = [], []
    for _ in env.env.reward:
        s = env.step(KEY, s, jnp.zeros((2, 1)))[1]
        variances.append(float(s.rms.var))
        seen.append(float(s.rms.count))
    after_end = 1 if mode == "same_step" else 2
    np.testing.assert_allclose(variances[1], np.var([1.0, 1.5]), rtol=1e-3)
    np.testing.assert_allclose(variances[-1], np.var([1.0, 1.5, 1.0]), rtol=1e-3)
    np.testing.assert_allclose(seen[-1], 6.0, rtol=1e-3)            # two copies, three steps that pay
    assert float(s.accumulated_reward[0]) == 1.0 and after_end < len(seen)


@pytest.mark.parametrize("mode", ["same_step", "next_step"])
def test_default_reward_normalisation_is_gymnasiums_and_is_not_the_return_of_an_episode(mode):
    """The default copies Gymnasium: a termination drops the sum before the terminal reward is added."""
    env = NormalizeReward(_Scripted(mode), gamma=0.5)
    _, s = env.reset(KEY)
    for _ in range(2):
        s = env.step(KEY, s, jnp.zeros((2, 1)))[1]
    np.testing.assert_allclose(float(s.rms.var), 0.0, atol=1e-3)     # sums seen: 1 and 1, not 1 and 1.5

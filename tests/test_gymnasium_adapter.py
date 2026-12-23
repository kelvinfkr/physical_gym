# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Adapters: Gymnasium's own checker, its wrappers, and its vector semantics."""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from gymnasium.utils.env_checker import check_env  # noqa: E402
from gymnasium.vector import SyncVectorEnv  # noqa: E402
from gymnasium.wrappers import vector as gvec  # noqa: E402

from physical_gym import compat  # noqa: E402
from physical_gym.compat import GymnasiumEnv, GymnasiumVectorEnv, make, make_vec, register_gymnasium  # noqa: E402

IDS = ["CartPole-v1", "Pendulum-v1", "Acrobot-v1", "MountainCar-v0", "MountainCarContinuous-v0",
       "Pendulum-twin-v1", "toy-tank-v1"]
N = 4


@pytest.mark.parametrize("id", IDS)
def test_official_check_env(id):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # advice such as "normalise the action range"
        check_env(GymnasiumEnv(id))


def test_official_check_env_with_belief_observation():
    pytest.importorskip("physical_gym.assim")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(GymnasiumEnv("toy-tank-v1", obs="belief"))


def test_gymnasium_make_and_seeding(gym_registrations):
    register_gymnasium(["Pendulum-v1"])
    env = gym.make("physical_gym/Pendulum-v1")
    obs, info = env.reset(seed=7)
    f, params = make("Pendulum-v1")
    np.testing.assert_allclose(obs, f.reset(jax.random.PRNGKey(7), params)[0], atol=1e-6)
    for t in range(200):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
    assert trunc and not term and isinstance(r, float)
    a, b = env.reset()[0], env.reset()[0]
    assert not np.allclose(a, b)
    envs = gym.make_vec("physical_gym/Pendulum-v1", num_envs=3)
    assert isinstance(envs.unwrapped, GymnasiumVectorEnv) and envs.reset(seed=1)[0].shape == (3, 3)


@pytest.mark.parametrize("id", ["CartPole-v1", "Pendulum-v1"])
def test_against_the_original_through_the_public_interface(id):
    """Same start state, same actions: observations, rewards and flags of a whole episode agree."""
    ours, ref = GymnasiumEnv(id), gym.make(id)
    ref.action_space.seed(0)
    ours.reset(seed=3)
    ref.reset(seed=0)
    ref.unwrapped.state = np.asarray(jax.tree.leaves(ours.state)[:-1], np.float64)
    for t in range(60):
        a = ref.action_space.sample()
        x, y = ours.step(a), ref.step(a)
        np.testing.assert_allclose(x[0], y[0], atol=2e-3)
        np.testing.assert_allclose(x[1], y[1], atol=1e-2)
        assert x[2:4] == y[2:4]
        if x[2]:
            break


@pytest.mark.parametrize("mode", ["next_step", "same_step"])
def test_vector_env_matches_sync_vector_env(mode):
    """Against Gymnasium's SyncVectorEnv over the single adapter: identical up to the first automatic
    reset (random draws differ after it), identical timing of flags, rewards and info masks throughout."""
    kw = dict(max_episode_steps=5)
    ours = GymnasiumVectorEnv("Pendulum-v1", N, autoreset_mode=mode, **kw)
    ref = SyncVectorEnv([lambda: GymnasiumEnv("Pendulum-v1", **kw)] * N,
                        autoreset_mode=ours.metadata["autoreset_mode"])
    assert ours.observation_space == ref.observation_space and ours.action_space == ref.action_space
    np.testing.assert_allclose(ours.reset(seed=11)[0], ref.reset(seed=11)[0], atol=1e-6)
    ours.action_space.seed(0)
    for t in range(17):
        a = ours.action_space.sample()
        (o, r, te, tr, i), (o_, r_, te_, tr_, i_) = ours.step(a), ref.step(a)
        np.testing.assert_array_equal(te, te_)
        np.testing.assert_array_equal(tr, tr_)
        np.testing.assert_array_equal(r == 0, r_ == 0)
        assert r.dtype == r_.dtype and o.dtype == o_.dtype and o.shape == o_.shape
        if t < 4 or (t == 4 and mode == "next_step"):
            np.testing.assert_allclose(o, o_, atol=1e-5)
            np.testing.assert_allclose(r, r_, atol=1e-5)
        for k in ("final_obs", "final_info", "_final_obs", "_final_info"):
            assert (k in i) == (k in i_)
        if "final_obs" in i:
            np.testing.assert_array_equal(i["_final_obs"], i_["_final_obs"])
            assert set(i["final_info"]) == set(i_["final_info"])
            if t == 4:
                np.testing.assert_allclose(i["final_obs"], np.stack(i_["final_obs"]), atol=1e-5)


def _functional_stream(env, params, seed, acts):
    """Drive a functional vector env with the key stream of GymnasiumVectorEnv.reset(seed)."""
    keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(seed, seed + N, dtype=jnp.uint32))
    carry = jax.vmap(jax.random.fold_in, (0, None))(keys, 0)
    obs, s = env.reset(keys, params)
    out, step = [(obs,)], jax.jit(env.step)
    for a in acts:
        carry, k = compat.functional.split_key(carry)
        obs, s, *rest = step(k, s, jnp.asarray(a), params)
        out.append((obs, *rest))
    return out


@pytest.mark.parametrize("mode", ["next_step", "same_step"])
@pytest.mark.parametrize("id", ["CartPole-v1", "Pendulum-v1"])
def test_wrappers_equal_gymnasium_wrappers(id, mode):
    """Our functional wrappers against Gymnasium's own, on the same stream of transitions."""
    kw = dict(max_episode_steps=13, autoreset_mode=mode)
    base = GymnasiumVectorEnv(id, N, **kw)
    base.action_space.seed(0)
    acts = [base.action_space.sample() for _ in range(45)]

    def reference(wrapper, *args):
        env = wrapper(GymnasiumVectorEnv(id, N, **kw), *args)
        return [env.reset(seed=5)] + [env.step(a) for a in acts]

    fenv, params = make_vec(id, N, **kw)
    ref = reference(gvec.RecordEpisodeStatistics)
    out, n = _functional_stream(compat.RecordEpisodeStatistics(fenv), params, 5, acts), 0
    for x, y in zip(out[1:], ref[1:]):
        assert ("episode" in y[4]) == bool(x[4]["_episode"].any())
        if "episode" in y[4]:
            np.testing.assert_array_equal(x[4]["_episode"], y[4]["_episode"])
            np.testing.assert_array_equal(x[4]["episode"]["l"], y[4]["episode"]["l"])
            np.testing.assert_allclose(x[4]["episode"]["r"], y[4]["episode"]["r"], rtol=1e-5)
            n += 1
    assert n >= 3
    ref = reference(gvec.NormalizeReward, 0.95)
    for x, y in zip(_functional_stream(compat.NormalizeReward(fenv, 0.95), params, 5, acts)[1:], ref[1:]):
        np.testing.assert_allclose(x[1], y[1], rtol=2e-3, atol=1e-6)
    if mode == "same_step":
        with pytest.raises(ValueError):  # Gymnasium has no reference here
            reference(gvec.NormalizeObservation)
        return
    ref = reference(gvec.NormalizeObservation)
    for x, y in zip(_functional_stream(compat.NormalizeObservation(fenv), params, 5, acts), ref):
        np.testing.assert_allclose(x[0], y[0], rtol=2e-3, atol=2e-3)


def test_disabled_autoreset_with_reset_mask():
    env = GymnasiumVectorEnv("Pendulum-v1", N, autoreset_mode="disabled", max_episode_steps=3)
    env.reset(seed=0)
    for _ in range(3):
        obs, r, te, tr, i = env.step(np.zeros((N, 1), np.float32))
    assert tr.all()
    mask = np.array([True, False, True, False])
    new, _ = env.reset(options={"reset_mask": mask})
    np.testing.assert_array_equal(new[~mask], obs[~mask])
    assert not np.isclose(new[mask], obs[mask]).all(1).any()
    _, _, _, tr, _ = env.step(np.zeros((N, 1), np.float32))
    np.testing.assert_array_equal(tr, ~mask)


def test_device_output():
    env = GymnasiumVectorEnv("Pendulum-v1", N, autoreset_mode="same_step", output="jax")
    obs, _ = env.reset(seed=0)
    out = env.step(jnp.zeros((N, 1)))
    assert all(isinstance(x, jax.Array) for x in (obs, *out[:4], out[4]["final_obs"]))

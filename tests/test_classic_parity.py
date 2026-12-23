# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The classic tasks against Gymnasium's own implementation (skipped when it is not installed)."""
import pytest

pytest.importorskip("gymnasium")

from physical_gym.envs.classic import parity  # noqa: E402

IDS = list(parity.START)


# Acrobot's 0.2 s step amplifies rounding: Gymnasium's own result moves by a few 1e-12 (64 bit) and 1e-3
# (32 bit) when its input changes by one unit in the last place, see `ulp_sensitivity`.
# MountainCarContinuous stores its state in 32 bits: a difference in the last bit of a 64-bit cosine can flip that rounding (6e-8, seen with JAX 0.4.30).
TOL64, TOL32 = {"Acrobot-v1": 1e-11, "MountainCarContinuous-v0": 2e-7}, {"Acrobot-v1": 1e-2}
TOL_EPISODE = {"MountainCarContinuous-v0": 1e-4}


@pytest.mark.parametrize("id", IDS)
def test_one_step_float64(id):
    r = parity.one_step(id, n=1000)
    assert r["terminated_mismatches"] == 0
    assert r["state"] < TOL64.get(id, 1e-13) and r["reward"] < 1e-12


@pytest.mark.parametrize("id", IDS)
def test_one_step_float32(id):
    r = parity.one_step(id, n=1000, double=False)
    assert r["state"] < TOL32.get(id, 1e-5) and r["reward"] < 1e-4


@pytest.mark.parametrize("id", IDS)
def test_trajectories_float64(id):
    r = parity.trajectory(id, n=8)
    assert r["length_mismatches"] == 0
    # The pendulum near its upright position amplifies rounding: there the limit is what rounding does to Gymnasium's own
    # episodes. A wrong equation shows in one step, which `test_one_step_float64` holds to 1e-13.
    own = parity.rounding_sensitivity(id, n=8) if id == "Pendulum-v1" else dict.fromkeys(("state", "reward"), TOL_EPISODE.get(id, 1e-9))
    assert r["state"] < own["state"] and r["reward"] < own["reward"], (r, own)


@pytest.mark.parametrize("id", IDS)
def test_spaces_limits_and_reset_range(id):
    import gymnasium
    import jax
    import numpy as np

    from physical_gym.compat import make
    g = gymnasium.make(id)
    env, params = make(id)
    sp, asp = env.observation_space(params), env.action_space(params)
    np.testing.assert_allclose(np.broadcast_to(sp.high, sp.shape), g.observation_space.high, rtol=1e-6)
    np.testing.assert_allclose(np.broadcast_to(sp.low, sp.shape), g.observation_space.low, rtol=1e-6)
    if hasattr(asp, "n"):
        assert asp.n == g.action_space.n
    else:
        np.testing.assert_allclose(np.broadcast_to(asp.high, asp.shape), g.action_space.high)
    assert int(params.max_steps) == g.spec.max_episode_steps
    ours = np.asarray(jax.vmap(lambda k: env.reset(k, params)[0])(jax.random.split(jax.random.PRNGKey(0), 4000)))
    ref = np.stack([g.reset(seed=i)[0] for i in range(4000)])
    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        spread = np.ptp(ref, axis=0) + 1e-9
        assert (np.abs(np.quantile(ours, q, 0) - np.quantile(ref, q, 0)) < 0.05 * spread + 1e-9).all()

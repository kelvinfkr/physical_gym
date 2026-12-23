# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The adaptive optics environments compute what they computed when the controllers of the leaderboard were scored.

data/adaptive_optics_reference.json was recorded from the version used for the leaderboard: 8 episodes of 64 frames, so past the first fit of the atmosphere at
frame 50, for the telescope and its twin, with 60 electrodes and with 14 mirror modes. Another device or another version of JAX changes the last digits of a
32-bit result, and a loop closed on readings carries that on; hence the tolerances. They are far below any difference between two controllers.
"""
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from physical_gym import assim
from physical_gym import core
from physical_gym.core.rollout import Policy, rollout
from physical_gym.envs.adaptive_optics import lqg

REFERENCE = json.loads((Path(__file__).parent / "data" / "adaptive_optics_reference.json").read_text())


def play(env, law):
    r = REFERENCE["recorded"]
    return rollout(env, env.default_params(), law, jax.random.PRNGKey(r["seed"]), r["frames"], r["episodes"])


@pytest.mark.parametrize("name", sorted(REFERENCE["environments"]))
def test_controllers_reach_the_recorded_returns(name):
    env, want = core.make(name), REFERENCE["environments"][name]["return_by_episode"]
    laws = {**env.baselines(), **{law: lqg.tuned(env, law) for law in ("lqg", "wiener")}}
    assert set(laws) == set(want)
    for k, law in laws.items():
        np.testing.assert_allclose(np.asarray(play(env, law)[0].reward).sum(0), want[k], rtol=REFERENCE["tolerance"]["return"], err_msg=k)


@pytest.mark.parametrize("name", sorted(REFERENCE["environments"]))
def test_readings_and_belief_are_the_recorded_ones(name):
    """After the last frame, with the loop closed by `rule`: differences in units of the recorded standard deviation of the belief, or of the spread of the readings."""
    env, want = assim.make(name, obs="belief"), REFERENCE["environments"][name]["after_the_last_frame"]
    rule = env.env.baselines()["rule"]
    last = play(env, Policy(lambda pp, m, o, done, key: rule.apply(pp, m, o["sensors"], done, key), rule.init_carry))[1].obs
    got = {k: np.asarray(v)[:len(want[k])] for k, v in last.items()}
    assert set(got) == set(want)
    want = {k: np.array(v) for k, v in want.items()}
    tol = REFERENCE["tolerance"]
    assert np.abs(got["sensors"] - want["sensors"]).max() < tol["readings"] * want["sensors"].std()
    for q in ("belief", "belief_param"):
        std = want[q + "_std"]
        assert (np.abs(got[q + "_mean"] - want[q + "_mean"]) < tol["belief"] * std).all(), q
        np.testing.assert_allclose(got[q + "_std"], std, rtol=tol["belief"], err_msg=q)

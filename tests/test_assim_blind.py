# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Settings of an estimator are chosen without the hidden truth of the plant (physical_gym/assim/blind.py)."""
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.assim.blind import is_plant
from physical_gym import core
from physical_gym import assim
from physical_gym.core.rollout import random_policy, rollout

N, T = 16, 12


def _records(env):
    p = env.default_params()
    tr, last = rollout(env, p, random_policy(env, p), jax.random.PRNGKey(0), T, N, auto_reset=False)
    return p, tr, last


def by_readings():
    """Allowed: spread of the differences between successive readings."""
    _, tr, _ = _records(core.make("toy-tank-v1"))
    y = np.asarray(tr.obs["level"])
    return {"sig": float(np.std(np.diff(y, axis=0)))}


def by_state():
    env = core.make("toy-tank-v1")
    s, o = env.reset(jax.random.PRNGKey(0), env.default_params())
    return {"sig": float(jnp.abs(jnp.ravel(s.level)[0] - jnp.ravel(o["level"])[0]))}


def by_privileged():
    env = core.make("toy-tank-v1")
    p = env.default_params()
    s, o = env.reset(jax.random.PRNGKey(0), p)
    return {"sig": float(sum(jnp.sum(x) for x in jax.tree.leaves(env.privileged(s, p))))}


def by_full_level():
    env = core.make("toy-tank-v1", obs_level="full")
    return {"sig": float(jnp.sum(jnp.ravel(jax.tree.leaves(env.reset(jax.random.PRNGKey(0), env.default_params())[1])[0])))}


def by_return():
    """Not an error by itself, but the choice changes when the reward is withheld."""
    _, tr, _ = _records(core.make("toy-tank-v1"))
    return {"sig": float(tr.reward.sum())}


def test_readings_are_enough():
    assert assim.assert_blind_choice(by_readings)["sig"] > 0


@pytest.mark.parametrize("cheat", [by_state, by_privileged, by_full_level, by_return])
def test_truth_is_noticed(cheat):
    cheat()                       # works on the open plant
    with pytest.raises(AssertionError):
        assim.assert_blind_choice(cheat)


def test_same_readings_and_twin_untouched():
    p, a, _ = _records(core.make("toy-tank-v1"))
    with assim.no_plant_truth():
        env = core.make("toy-tank-v1")
        _, b, _ = _records(env)
        est = assim.get_estimator(env, members=8)
        twin = core.make("toy-tank-twin-v1") if "toy-tank-twin-v1" in core.registered() else None
    for k in a.obs:
        assert np.array_equal(a.obs[k], b.obs[k]), k
    r = np.asarray(b.reward)                 # 0 after the end of an episode, set by the rollout
    assert np.isnan(r[0]).all() and (np.isnan(r) | (r == 0)).all() and set(b.info) <= {"frozen"}      # "frozen": added by the rollout
    assert len(est.fields)
    assert twin is None or not isinstance(twin, assim.blind.BlindPlant)
    assert not isinstance(core.make("toy-tank-v1"), assim.blind.BlindPlant)          # the guard ends with the block


def test_script_runner(tmp_path):
    ok, bad = tmp_path / "ok.py", tmp_path / "bad.py"
    head = "import jax\nfrom physical_gym import core\nenv = core.make('toy-tank-v1'); p = env.default_params(); s, o = env.reset(jax.random.PRNGKey(0), p)\n"
    ok.write_text(head + "print(float(o['level'].sum()))\n")
    bad.write_text(head + "print(env.privileged(s, p))\n")
    run = lambda f: subprocess.run([sys.executable, "-m", "physical_gym.assim.blind", str(f)], capture_output=True, text=True)      # noqa: E731
    r = run(ok)
    assert r.returncode == 0, r.stderr[-800:]
    r = run(bad)
    assert r.returncode != 0 and "PlantTruthError" in r.stderr


def test_registered_plants_are_closed():
    """Every environment that ships an estimator: no route to the truth is left open. Twins and the networks in their place are models that a
    learner may open; ``test_never_scored_as_a_device`` shows that none of them can be scored as a plant."""
    seen = []
    for name in core.registered():
        if "twin" in name or not hasattr(core.make(name), "estimator") or not is_plant(core.make(name)):
            continue
        with assim.no_plant_truth():
            try:
                env = core.make(name)
            except (ImportError, FileNotFoundError):
                continue                                                           # optional data or packages
        for m in ("belief_truth", "truth", "privileged"):
            with pytest.raises(assim.PlantTruthError):
                getattr(env, m)
        assert env.unwrapped is env
        seen.append(name)
    assert seen


def test_short_view(temporary_registrations):
    env = assim.make("toy-tank-v1", obs="belief", fields=("level",), estimator_options={"members": 8})
    full = assim.make("toy-tank-v1", obs="belief", estimator_options={"members": 8})
    p, k = env.default_params(), jax.random.PRNGKey(3)
    (_, a), (_, b) = env.reset(k, p), full.reset(k, p)
    assert a["belief_mean"].shape == (1,) and "belief_param_mean" not in a
    assert np.array_equal(a["belief_mean"], b["belief_mean"][:1])
    assert bool(env.observation_space(p).contains(a))
    with pytest.raises(ValueError):
        assim.make("toy-tank-v1", obs="belief", fields=("no such field",))
    assim.register_view("toy-tank-v1", "belief_level", ("level",))
    assert assim.make("toy-tank-v1", obs="belief_level", estimator_options={"members": 8}).shown == ("level",)


def test_bounded_view():
    kw = dict(obs="belief", estimator_options={"members": 8})
    names = [f.name for f in assim.make("toy-tank-v1", **kw).est.fields]
    order, scale = (names[1], names[0]), (0.5, 2.0)                # given in another order than the estimator's
    env = assim.make("toy-tank-v1", fields=order, scale=scale, **kw)
    p, k = env.default_params(), jax.random.PRNGKey(3)
    (st, o) = env.reset(k, p)
    sm = env.est.summary(st.belief)
    c = np.array([2.0, 0.5])
    want = np.concatenate([np.tanh(np.asarray(sm[w])[:2] / c) for w in ("mean", "std")])
    assert np.allclose(o["belief_bounded"], want, atol=1e-6)
    assert not {"belief_mean", "belief_std", "belief_param_mean", "belief_param_std"} & set(o)
    assert bool(env.observation_space(p).contains(o))
    with pytest.raises(ValueError):
        assim.make("toy-tank-v1", fields=order, scale=0.0, **kw)

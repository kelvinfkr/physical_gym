# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""An estimate chosen with `assim.register_view` changes what the network of `pg.learn` reads, or `pg.learn` refuses it."""
import sys
from types import ModuleType

import jax
import numpy as np
import pytest

import physical_gym as pg
from physical_gym import assim
from physical_gym.correction import check_selection
from physical_gym.mbrl import sac
from physical_gym.train import ObsFlattener

KEY = jax.random.PRNGKey(0)
OWN_INPUT = ("rocket-landing-v1", "loon-balloon-v2")          # they define the input of the network themselves
CHOICES = {"kept": dict(scale=1.0), "kept, no scale": {}, "alone": dict(scale=1.0, keep_sensors=False), "alone, no scale": dict(keep_sensors=False)}


class Reached(Exception):
    """Training would begin now, with the pair in `args`."""


@pytest.fixture
def spy(temporary_registrations, monkeypatch):
    """A method that stops where training begins."""
    def train(pair, cfg, key, steps):
        raise Reached(pair)
    mod = ModuleType("spy")
    mod.Config, mod.train, mod.make_act = sac.Config, train, sac.make_act
    monkeypatch.setitem(sys.modules, "spy", mod)
    monkeypatch.setattr(assim.wrapper, "_VIEWS", {})
    pg.register_algo("spy", mod)


def _network_input(env, **kw):
    """(function from an observation of the environment to the vector that the learner reads, a random observation)"""
    with pytest.raises(Reached) as stop:
        pg.learn(env, "spy", steps=1, **kw)
    twin = stop.value.args[0].twin
    inner = getattr(twin, "inner", twin)
    space = inner.observation_space(inner.default_params())
    return getattr(twin, "flat", None) or ObsFlattener(space), space.sample(KEY)


def _read(see, obs, entry):
    """For every number of an entry, whether the vector changes with it."""
    before = np.asarray(see(obs))
    move = lambda i: obs[entry].at[i].set(np.where(np.abs(obs[entry][i]) < 0.5, 0.7, 0.3))                  # noqa: E731
    return [not np.array_equal(before, see({**obs, entry: move(i)}), equal_nan=True) for i in range(len(obs[entry]))]


@pytest.mark.parametrize("env", ["battery-fastcharge-v1", "adaptive-optics-v1", "tokamak-v2", *OWN_INPUT])
def test_a_chosen_estimate_reaches_the_network_or_is_refused(env, spy):
    fields = [f.name for f in assim.get_estimator(assim.make(env)).fields]
    for i, (view, options) in enumerate(CHOICES.items()):
        chosen = (fields[-1], fields[1]) if i % 3 else (fields[0],)
        assim.register_view(env, view, chosen, **options)
        if env in OWN_INPUT:
            with pytest.raises(ValueError, match="would not get them") as error:
                pg.learn(env, "spy", steps=1, obs=view)
            assert env in str(error.value) and all(f in str(error.value) for f in chosen)
            continue
        see, obs = _network_input(env, obs=view)
        entries = [k for k in obs if k.startswith("belief")]
        assert sum(len(obs[k]) for k in entries) == 2 * len(chosen)           # mean and standard deviation
        assert all(all(_read(see, obs, k)) for k in entries), view


def test_belief_gives_the_network_what_the_page_says(spy):
    see, obs = _network_input("rocket-landing-v1", obs="belief")
    assert _read(see, obs, "belief_mean") == [i < 10 for i in range(16)] and _read(see, obs, "belief_std") == [i < 6 for i in range(16)]
    see, obs = _network_input("loon-balloon-v2", obs="belief")
    assert not any(_read(see, obs, "vehicle") + _read(see, obs, "vehicle_std"))
    before = np.asarray(see(obs))
    leads = lambda k, by: [i for i in range(5) if not np.array_equal(before, see({**obs, k: obs[k].at[i].add(by)}))]          # noqa: E731
    assert leads("column_wind", 1.0) == [0, 2, 3] and leads("column_uncertainty", 0.1) == [0, 3] and leads("column_gradient", 1.0) == []


@pytest.mark.parametrize("extra", [dict(stack=2), dict(on="rule", scale=0.2)])
def test_refused_with_a_controller_and_with_frames(extra, spy):
    assim.register_view(OWN_INPUT[0], "propellant", ("propellant_t",), scale=5.0)
    with pytest.raises(ValueError, match="would not get them"):
        pg.learn(OWN_INPUT[0], "spy", steps=1, obs="propellant", **extra)


def test_an_input_of_your_own_is_tried_out():
    env = assim.make("toy-tank-v1", obs="belief")
    check_selection("tank", "both", env, ObsFlattener(env.observation_space(env.default_params())))
    with pytest.raises(ValueError, match=r"\['inflow'\]"):
        check_selection("tank", "level", assim.make("toy-tank-v1", obs="belief", fields=("level", "inflow")), lambda o: o["belief_mean"][:1])

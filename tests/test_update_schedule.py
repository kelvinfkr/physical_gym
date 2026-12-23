# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Random rounds and updates per round of SAC and TD3; the GRU of the classic PPO entry. Tests 1, 2 and 4 come from an outside review."""
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.mbrl import make_pair, ppo_plant
from physical_gym.train import sac, td3
from physical_gym.train.ppo import build_agent_spec
from physical_gym.train.schedule import UpdateSchedule, random_rounds

BOTH = [(sac.train_sac, sac.SACConfig), (td3.train_td3, td3.TD3Config)]


@pytest.mark.parametrize("fn,Config", BOTH)
def test_no_warm_up_means_no_random_action(fn, Config):
    cfg = Config(total_steps=4, num_envs=2, start_steps=0, hidden=8, batch_size=2)
    assert fn(make_pair("lq-v0").plant, (), cfg, [0])[2]["start_steps"] == 0


@pytest.mark.parametrize("mod,fn,Config", [(sac, *BOTH[0]), (td3, *BOTH[1])])
def test_a_ratio_that_is_no_whole_number_holds_over_the_run(monkeypatch, mod, fn, Config):
    real = mod.adam_update

    def counter(*args, **kw):                       # the last layer of the critic shows how often the optimiser was called
        p, opt, norm = real(*args, **kw)
        return jax.tree.map(lambda x: jnp.full_like(x, opt.step), p), opt, norm
    monkeypatch.setattr(mod, "adam_update", counter)
    cfg = Config(num_envs=3, total_steps=6, start_steps=3, hidden=4, batch_size=2, grad_steps=0.5)
    log = fn(make_pair("lq-v0").plant, (), cfg, [0])[2]
    assert np.all(np.asarray(jax.tree.leaves(log["nets"].q)[-1]) == 3)
    assert log["updates"] == 3


@pytest.mark.parametrize("n,g", [(1, 1), (4, 1), (8, 1 / 16), (3, 0.5), (16, 0.7), (64, 1 / 64), (5, 2), (7, 0.3)])
def test_schedule(n, g):
    s, rounds = UpdateSchedule(n, g), 5000
    each = np.asarray([s.after(t) for t in range(rounds)])
    assert each.min() >= 1 and each.max() == s.most and each.sum() == s.before(rounds) == s.total(1, rounds)
    if n * g > 1:
        assert abs(each.sum() - Fraction(n * g).limit_denominator(1000) * rounds) < 1
    else:
        assert (each == 1).all()                    # the documented minimum
    if s.whole:
        assert s.most == max(1, round(n * g))       # the rule before, so those runs are the same program
    t = jnp.int32(2_000_000_000 // s.rate.numerator)
    assert int(jax.jit(s.after)(t)) in (s.most, s.most - 1)


def test_random_rounds():
    assert [random_rounds(s, 32) for s in (0, 1, 32, 63, 64, 1000)] == [0, 1, 1, 1, 2, 31]


def test_the_classic_ppo_entry_plays_a_policy_with_memory():
    pair, cfg = make_pair("lq-v0"), ppo_plant.PPOConfig(recurrent=True)
    act, h = ppo_plant.make_act(pair, cfg)
    assert jnp.shape(h) == (cfg.hidden_dim,)
    pp = build_agent_spec(pair.plant, (), cfg)[0].init(jax.random.PRNGKey(1))
    a, h1 = act(pp, h, jnp.ones(2), jnp.array(True), jax.random.PRNGKey(2))
    a2, _ = act(pp, h1, jnp.ones(2), jnp.array(False), jax.random.PRNGKey(2))
    again, _ = act(pp, h1, jnp.ones(2), jnp.array(True), jax.random.PRNGKey(2))
    assert h1.shape == h.shape and not np.array_equal(a, a2) and np.array_equal(a, again)

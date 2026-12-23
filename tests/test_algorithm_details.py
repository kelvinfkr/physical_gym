# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Small numerical checks of the trainers, each on a case whose answer is known by hand."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.core import spaces as S
from physical_gym.mbrl.scenarios import make_pair
from physical_gym.train import networks as nw
from physical_gym.train import replay as rp
from physical_gym.train import sac, td3
from physical_gym.train.ppo import PPOConfig, train_ppo
from physical_gym.train.spaces_util import ActionAdapter, DistParams

KEY = jax.random.PRNGKey(0)


# ---- several rewards before the bootstrap: the entropy earned on the way ------------------------------
def _path(terminal, truncated=(False, False, False, False)):
    """One environment, four steps, observations 0, 1, 2, 3, 4."""
    b = rp.replay_init(jnp.zeros((1, 1)), jnp.zeros((1, 1)), 4)
    for t in range(4):
        b = rp.replay_add(b, jnp.zeros((1, 1)), jnp.zeros(1), jnp.array([float(terminal[t])]), jnp.array([truncated[t]]),
                          jnp.full((1, 1), t + 1.0), jnp.full((1, 1), t + 1.0))
    return b


def test_soft_return_counts_the_entropy_on_the_way():
    """Two rewards of zero, then a true end. The second action was drawn with log density 1: -alpha * gamma * 1."""
    mid, w = rp.replay_path(_path((0, 1, 0, 0)), jnp.array([0]), 3, 3, 0.9)
    np.testing.assert_allclose(w[0], [0.9, 0.0], rtol=1e-6)                       # nothing after the end of the episode
    np.testing.assert_allclose(mid[0, 0], [1.0])
    np.testing.assert_allclose(sac.path_entropy(w, jnp.ones((1, 2)), 0.2), [-0.18], rtol=1e-6)


@pytest.mark.parametrize("n_step, weights", [(1, [0, 0]), (2, [0.9, 0]), (3, [0.9, 0.81])])
def test_path_weights(n_step, weights):
    b = _path((0, 0, 0, 0))
    mid, w = rp.replay_path(b, jnp.array([0]), 3, n_step, 0.9)
    np.testing.assert_allclose(w[0], weights, rtol=1e-6)
    np.testing.assert_allclose(mid[0, :, 0], [1.0, 2.0])
    assert rp.replay_path(b, jnp.array([3]), 3, n_step, 0.9)[1].sum() == 0        # the newest transition has no successor yet


def test_path_stops_at_a_time_limit():
    w = rp.replay_path(_path((0, 0, 0, 0), (False, True, False, False)), jnp.array([0]), 4, 4, 0.9)[1]
    np.testing.assert_allclose(w[0], [0.9, 0, 0], rtol=1e-6)


def _short_sac(overrides, seeds=(3,), **kw):
    pair = make_pair("lq-v0")
    cfg = sac.SACConfig(total_steps=300, start_steps=100, hidden=16, batch_size=16, **kw)
    return sac.train_sac(pair.plant, (), cfg, list(seeds), overrides)[1]


def test_entropy_on_the_way_has_its_own_noise(monkeypatch):
    """The draws for the steps in between are not those of the policy loss or of the bootstrap."""
    seen, sample = {2: [], 3: []}, sac.squashed_sample

    def spy(mean, log_std, eps):
        if eps.shape[0] == 16:                                              # the updates, not the acting policy
            jax.debug.callback(lambda e, d=eps.ndim: seen[d].append(np.asarray(e).ravel()), eps)
        return sample(mean, log_std, eps)

    monkeypatch.setattr(sac, "squashed_sample", spy)
    _short_sac([{"n_step": 2}])
    jax.effects_barrier()
    way, others = (np.concatenate(seen[d]) for d in (3, 2))
    assert len(way) and len(others) and np.isin(way, others).mean() < 0.01


def test_longer_neighbours_do_not_change_a_run():
    """A run over 3 steps gives the same policy whether its neighbour in the call sums 3 or 20 rewards."""
    a, b = (_short_sac([{"n_step": 3}, {"n_step": n}], (3, 4), init_alpha=10.0, lr=3e-3) for n in (3, 20))
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_allclose(x[0], y[0], rtol=0, atol=1e-4)           # rounding: 2e-7; other draws: 6e-2


def test_one_step_targets_draw_what_they_always_drew(monkeypatch):
    """The first update of a run with one step: the keys of its two draws are pinned, and the noise for steps in between is never asked for."""
    seen, sample = [], sac.squashed_sample

    def spy(mean, log_std, eps):
        if eps.shape[0] == 16:
            jax.debug.callback(lambda e: seen.append(np.asarray(e)), eps)
        return sample(mean, log_std, eps)

    monkeypatch.setattr(sac, "squashed_sample", spy)
    monkeypatch.setattr(sac, "path_noise", lambda *a: pytest.fail("noise for steps that do not exist"), raising=False)
    _short_sac([{"n_step": 1}])
    jax.effects_barrier()
    k_update = jax.random.split(jax.random.split(jax.random.split(jax.random.split(jax.random.PRNGKey(3), 3)[2], 300)[99], 4)[3], 1)[0]
    for k in jax.random.split(jax.random.split(k_update)[1]):               # bootstrap, policy
        want = np.asarray(jax.random.normal(k, seen[0].shape))
        assert any(np.array_equal(want, e) for e in seen)


# ---- running mean of the observations ----------------------------------------------------------------
def test_running_mean_does_not_freeze():
    """At a mean of 4 after 100,000 readings one more reading of 4.01 moves the mean by less than half a float32 digit."""
    n = 100_000
    st = nw.rms_init(1)._replace(mean=jnp.array([4.0]), var=jnp.array([1e-4]), count=jnp.float32(n))
    st = jax.lax.scan(lambda s, _: (nw.rms_update(s, jnp.array([[4.01]])), None), st, None, n)[0]
    assert float(st.mean[0]) == pytest.approx(4.005, abs=2e-5)


# ---- PPO: entropy of the action, not of the Gaussian before squashing -----------------------------------
@pytest.mark.parametrize("mean", [0.0, 2.0, 8.0])
@pytest.mark.parametrize("std", [0.1, 1.0])
def test_entropy_is_the_one_of_the_bounded_action(mean, std):
    ad = ActionAdapter(S.Box(-1.0, 1.0, (1,)))
    z = jax.random.normal(KEY, (400_000, 1))

    def sampled(m):
        dp = DistParams(jnp.broadcast_to(m, z.shape), jnp.log(jnp.full(1, std)))
        return -ad.latent_log_prob(dp, m + std * z).mean()

    def reported(m):
        return ad.entropy(DistParams(jnp.broadcast_to(m, (1, 1)), jnp.log(jnp.full(1, std))))[0]

    m = jnp.array([mean])
    np.testing.assert_allclose(reported(m), sampled(m), atol=0.01)
    np.testing.assert_allclose(jax.grad(reported)(m), jax.grad(sampled)(m), atol=0.01)
    assert reported(m) <= np.log(2) + 1e-5                                         # the uniform density has the most


def test_entropy_without_bounds_is_the_gaussian_one():
    ad = ActionAdapter(S.Box(-jnp.inf, jnp.inf, (3,)))
    ls = jnp.array([-1.0, 0.0, 0.5])
    np.testing.assert_allclose(ad.entropy(DistParams(jnp.full((2, 3), 7.0), ls)), jnp.sum(ls + 0.5 * (1 + np.log(2 * np.pi))), rtol=1e-6)


# ---- TD3: the delay counts critic updates that took place -----------------------------------------------
def test_td3_policy_waits_for_the_delay():
    plant = make_pair("Pendulum-v1").plant
    cfg = td3.TD3Config(total_steps=3, num_envs=1, start_steps=3, policy_delay=2, policy_start=0, buffer_size=64, batch_size=4, hidden=8)
    nets = td3.train_td3(plant, (), cfg, [0])[2]["nets"]                 # exactly one critic update
    never = td3.train_td3(plant, (), dataclasses.replace(cfg, policy_start=10**6), [0])[2]["nets"]
    for a, b in zip(jax.tree.leaves((nets.actor, nets.q_target)), jax.tree.leaves((never.actor, never.q_target))):
        np.testing.assert_array_equal(a, b)
    two = td3.train_td3(plant, (), dataclasses.replace(cfg, total_steps=4), [0])[2]["nets"]        # the second one moves both
    assert not np.array_equal(two.q_target[0].w, two.q[0].w)
    assert any(not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(two.actor), jax.tree.leaves(never.actor)))


# ---- seeds, records, budgets -------------------------------------------------------------------------
def test_ppo_on_the_plant_uses_the_key_it_is_given():
    from physical_gym.mbrl import ppo_plant
    pair, cfg = make_pair("Pendulum-v1"), PPOConfig(num_envs=2, num_steps=8, num_epochs=1, num_minibatches=1, hidden_dim=4, seed=0)
    a, b, c = (ppo_plant.train(pair, cfg, jax.random.PRNGKey(s), 16)[0] for s in (7, 8, 0))
    flat = lambda p: jnp.concatenate([jnp.ravel(x) for x in jax.tree.leaves(p)])
    assert not jnp.array_equal(flat(a), flat(b))
    np.testing.assert_array_equal(flat(c), flat(train_ppo(pair.plant, (), ppo_plant._fit(cfg, pair, 16))[0]))       # seed 0 as before


def test_replay_reports_time_limits_lost_on_the_way():
    """Two rows but room for one last observation: the first time limit reads the wrong one until it is evicted."""
    b = rp.replay_init(jnp.zeros((1, 1)), jnp.zeros((1, 1)), 2, last_rows=1)
    for t, cut in enumerate((True, True, False, False)):
        b = rp.replay_add(b, jnp.zeros((1, 1)), jnp.zeros(1), jnp.zeros(1), jnp.array([cut]), jnp.full((1, 1), t + 1.0), jnp.zeros((1, 1)))
    assert int(rp.replay_lost(b)) == 1


@pytest.mark.parametrize("run", [
    lambda p: sac.train_sac(p, (), sac.SACConfig(total_steps=2, num_envs=4), [0]),
    lambda p: td3.train_td3(p, (), td3.TD3Config(total_steps=2, num_envs=4), [0]),
    lambda p: train_ppo(p, (), PPOConfig(total_timesteps=8, num_envs=4, num_steps=4)),
    ],
    ids=["sac", "td3", "ppo"])
def test_a_budget_below_one_iteration_is_refused(run):
    with pytest.raises(ValueError, match="budget"):
        run(make_pair("Pendulum-v1").plant)

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""PETS: likelihood fit, trajectory sampling, ledger, isolation (fast) and Pendulum (slow, opt-in)."""
import ast
import dataclasses
import os
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym.mbrl as mbrl
from physical_gym.mbrl import ReplayVecPlant, TapedVecPlant, VecPlant, make_pair
from physical_gym.mbrl.buffer import buffer_add, buffer_init
from physical_gym.mbrl.common import adam_init
from physical_gym.mbrl.evaluate import make_evaluator
from physical_gym.mbrl.lq import riccati
from physical_gym.mbrl.pets import (PETSConfig, Row, ensemble_fit, ensemble_forward, ensemble_init, fit_before, fit_steps,
                                    learned_objective, make_act, plan_schedule, train_pets)

TINY = dict(hidden=(16, 16), weight_decay=(0.0, 0.0, 0.0), ensemble=2, particles=4, horizon=4, samples=20,
            elites=5, iterations=2, epochs=1, num_checkpoints=2)


def _noisy_linear(n, key):
    """x' = 0.9 x + 0.3 a + noise of standard deviation 0.05 (a < 0) or 0.2 (a > 0); reward = x."""
    k1, k2, k3 = jax.random.split(key, 3)
    x = jax.random.uniform(k1, (n, 1), minval=-2.0, maxval=2.0)
    a = jax.random.uniform(k2, (n, 1), minval=-1.0, maxval=1.0)
    sd = jnp.where(a > 0, 0.2, 0.05)
    return Row(x, a, x[:, 0], 0.9 * x + 0.3 * a + sd * jax.random.normal(k3, (n, 1)), jnp.zeros(n)), sd


def test_ensemble_learns_mean_and_heteroscedastic_noise():
    cfg = PETSConfig(hidden=(64, 64), weight_decay=(0.0, 0.0, 0.0), epochs=40, ensemble=5)
    n = 4000
    rows, _ = _noisy_linear(n, jax.random.PRNGKey(0))
    ex = jax.tree.map(lambda v: v[0], rows)
    data = buffer_add(buffer_init(ex, n), rows)
    m = ensemble_init(jax.random.PRNGKey(1), 1, 1, cfg)
    m, _, _ = jax.jit(lambda m, o, d, k: ensemble_fit(m, o, d, n, k, cfg))(
        m, adam_init((m.w, m.b, m.max_logvar, m.min_logvar)), data, jax.random.PRNGKey(2))
    test, sd = _noisy_linear(1000, jax.random.PRNGKey(3))
    tile = lambda v: jnp.broadcast_to(v, (cfg.ensemble,) + v.shape)
    mean, logvar, _ = ensemble_forward(m, tile(test.obs), tile(test.act))
    pred = mean[..., 0] * m.out_std[0] + m.out_mean[0]
    err = np.asarray(pred - (-0.1 * test.obs + 0.3 * test.act)[None, :, 0])
    assert np.sqrt(np.mean(err**2)) < 0.03
    std = np.asarray(jnp.exp(0.5 * logvar[..., 0]) * m.out_std[0]).mean(0)
    hi = np.asarray(test.act[:, 0] > 0.1)
    lo = np.asarray(test.act[:, 0] < -0.1)
    assert abs(std[hi].mean() / 0.2 - 1) < 0.15 and abs(std[lo].mean() / 0.05 - 1) < 0.25


@pytest.mark.parametrize("prop", ["ts1", "tsinf"])
def test_trajectory_sampling_matches_a_hand_rollout(prop):
    """With noise removed and identical members, the score equals a plain rollout of one member."""
    cfg = PETSConfig(**{**TINY, "propagation": prop, "learn_termination": False})
    m = ensemble_init(jax.random.PRNGKey(0), 3, 2, cfg)
    m = m._replace(w=tuple(jnp.broadcast_to(w[:1], w.shape) for w in m.w), max_logvar=jnp.full((4,), -60.0),
                   min_logvar=jnp.full((4,), -80.0))
    acts = jax.random.uniform(jax.random.PRNGKey(1), (7, 5, 2), minval=-1.0, maxval=1.0)
    x0 = jnp.asarray([0.3, -0.2, 0.5])
    got = learned_objective(cfg)(m, x0, acts, jax.random.PRNGKey(2))
    for i in range(7):
        s, ret = x0, 0.0
        for t in range(5):
            mean, _, _ = ensemble_forward(m, jnp.broadcast_to(s, (2, 1, 3)), jnp.broadcast_to(acts[i, t], (2, 1, 2)))
            s, ret = s + mean[0, 0, :3], ret + float(mean[0, 0, 3])
        assert abs(float(got[i]) - ret) < 1e-3


def test_schedule_never_exceeds_budget():
    for budget in (50, 1000, 3000, 10_000):
        for n in (1, 4):
            s = plan_schedule(PETSConfig(num_envs=n), budget, 200)
            assert 0 < s["real_steps"] <= budget and s["trials"] % s["num_checkpoints"] == 0
    assert int(fit_steps(PETSConfig(), 200)) == 35


def test_ledger_seeds_and_single_run_agree():
    pair = make_pair("Pendulum-v1")
    cfg = PETSConfig(num_envs=2, trial_steps=10, **TINY)
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    m, snaps, met, use = train_pets(pair, cfg, keys, 80)
    assert use["real_steps"] == 80 and np.asarray(use["final_plant_state"].real_steps).tolist() == [80, 80]
    assert use["checkpoint_real_steps"] == [40, 80]
    m1, _, met1, _ = train_pets(pair, cfg, keys[1], 80)
    for a, b in zip(jax.tree.leaves(m), jax.tree.leaves(m1)):
        assert np.allclose(np.asarray(a)[1], np.asarray(b), rtol=2e-2, atol=2e-3)
    assert np.isfinite(np.asarray(met["trial_return"])).all()


def test_pets_uses_only_the_public_stream():
    """Training on the plant and on a replay of its public stream gives identical parameters."""
    pair = make_pair("toy-tank-v1")
    cfg = PETSConfig(num_envs=2, trial_steps=16, **TINY)
    key, budget = jax.random.PRNGKey(3), 128
    vp = VecPlant(pair.plant, 2)
    m1, _, _, use = train_pets(pair, cfg, key, budget, real=TapedVecPlant(vp, budget // 2))
    rec = TapedVecPlant.recording(use["final_plant_state"])
    m2, _, _, use2 = train_pets(pair, cfg, key, budget, real=ReplayVecPlant(rec, 2, vp))
    assert use["real_steps"] == use2["real_steps"] == budget
    for a, b in zip(jax.tree.leaves(m1), jax.tree.leaves(m2)):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_learner_sources_do_not_touch_privileged_names():
    from test_plant_isolation import FORBIDDEN
    pkg = pathlib.Path(mbrl.__file__).parent
    for fname in ("pets.py", "planners.py"):
        tree = ast.parse((pkg / fname).read_text())
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        used |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not (used & FORBIDDEN), (fname, used & FORBIDDEN)


def test_pets_controls_the_linear_quadratic_plant():
    """Closed loop on the LQ plant after 2048 plant steps, one seed. The plant is unstable and a long random
    trial drives it far away, so the trials are short. The cost function is given, as in the paper. Measured cost
    over the optimum: 1.53 with a learned cost, 1.47 with the given cost (both 200 samples x 6 iterations), 1.32
    with the given cost and the search used here. Unlike the planner tests there is no terminal value."""
    pair = make_pair("lq-v0")
    cfg = PETSConfig(num_envs=16, trial_steps=16, hidden=(64, 64), weight_decay=(0.0, 0.0, 0.0), ensemble=5, particles=5,
                     horizon=12, samples=500, elites=50, iterations=12, num_checkpoints=1, min_fit_steps=2000)
    p = pair.twin.default_params()
    u_max = pair.twin.unwrapped.u_max
    reward = lambda o, a, o2: -(jnp.sum(o @ p.Q * o, -1) + u_max**2 * jnp.sum(a @ p.R * a, -1))
    m, _, met, _ = train_pets(pair, cfg, jax.random.PRNGKey(0), 2048, reward_fn=reward)
    act, init = make_act(pair, cfg, reward)
    key = jax.random.PRNGKey(9)
    ret = np.asarray(make_evaluator(pair, act, 32, init_carry=init)(m, key)["return"]).mean()
    _, K = riccati(p.A, p.B, p.Q, p.R, 1.0)
    Kj = jnp.asarray(K, jnp.float32) / u_max
    lqr = make_evaluator(pair, lambda pp, o, k: -Kj @ o, 32)
    ref = np.asarray(lqr(None, key)["return"]).mean()
    print(f"PETS cost / Riccati cost = {ret / ref:.3f}, trials: {np.round(np.asarray(met['trial_return']), 1)}")
    assert 0.99 < ret / ref < 1.5


def test_action_repeat_counts_every_plant_step_and_sums_the_reward():
    """With a decision held for 4 steps the ledger still counts plant steps, and the referee form holds the action."""
    pair = make_pair("lq-v0")
    cfg = PETSConfig(num_envs=2, trial_steps=16, action_repeat=4, hidden=(16, 16), weight_decay=(0.0, 0.0, 0.0),
                     particles=5, horizon=3, samples=20, elites=4, iterations=2, num_checkpoints=1)
    _, _, met, use = train_pets(pair, cfg, jax.random.PRNGKey(0), 2 * 16 * 3)
    assert use["real_steps"] == 96 and use["final_plant_state"].real_steps == 96
    assert np.all(np.isfinite(np.asarray(met["trial_return"])))
    act, carry = make_act(pair, cfg)
    m = ensemble_init(jax.random.PRNGKey(1), 2, 1, cfg)
    acts = []
    for t in range(8):
        a, carry = act(m, carry, jnp.ones(2) * (t + 1.0), jnp.bool_(t == 0), jax.random.PRNGKey(t))
        acts.append(float(a[0]))
    assert len(set(acts[:4])) == 1 and len(set(acts[4:])) == 1 and acts[0] != acts[4]


def test_an_episode_begins_with_a_decision_of_its_own():
    """After an episode end inside a held action the plant waits: the old action does not reach into the new episode, and the
    steps not taken are not counted."""
    pair, k = make_pair("toy-tank-v1"), 7
    cfg = PETSConfig(**{**TINY, "num_envs": 2, "trial_steps": 140, "action_repeat": k, "num_checkpoints": 1})
    _, _, _, used = mbrl.pets.train_pets(pair, cfg, jax.random.PRNGKey(0), 1120, real=TapedVecPlant(VecPlant(pair.plant, 2), 560))
    rec = TapedVecPlant.recording(used["final_plant_state"])
    done, wait = (np.asarray(v).reshape(-1, k, 2) for v in (rec.done, rec.wait))      # [decision, held step, plant]
    ended = np.cumsum(done & ~wait, 1) - (done & ~wait) > 0                           # an earlier step of this hold ended the episode
    assert (wait == ended).all() and wait.any()
    assert int(used["final_plant_state"].real_steps) == int((~wait).sum()) == used["real_steps"] < used["plan"]["real_steps"] <= 1120


@pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="slow: set RUN_SLOW=1")
def test_pets_solves_pendulum():
    pair = make_pair("Pendulum-v1")
    cfg = PETSConfig(hidden=(200, 200, 200), num_checkpoints=1)
    _, _, met, use = train_pets(pair, cfg, jax.random.split(jax.random.PRNGKey(0), 3), 3000)
    last = np.asarray(met["trial_return"])[:, -5:].mean()
    assert last > -200.0, last


def test_refits_are_spaced_and_options_keep_the_score():
    """Fits: before every trial by default, else when the data have grown. Half precision and common noise change a plan's score little."""
    cfg = PETSConfig(hidden=(32, 32), weight_decay=(0.0,) * 3)
    assert fit_before(cfg, 5).tolist() == [False, True, True, True, True]
    f = fit_before(dataclasses.replace(cfg, refit_growth=0.5), 12)
    assert np.flatnonzero(f).tolist() == [1, 2, 3, 5, 8]
    k = jax.random.PRNGKey(0)
    m = ensemble_init(k, 3, 1, cfg)
    acts = jax.random.uniform(k, (64, 10, 1), minval=-1.0)
    score = lambda **o: np.asarray(learned_objective(dataclasses.replace(cfg, particles=200, **o))(m, jnp.ones(3), acts, k))
    a, b = score(common_noise=True), score(common_noise=True, plan_dtype="bfloat16")
    assert np.corrcoef(a, b)[0, 1] > 0.99

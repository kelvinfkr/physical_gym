# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Pieces of the recurrent world model: regression targets, returns against hand-written loops, replay layout, gradient
routing."""
import ast
import dataclasses
import math
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.mbrl import dreamer as D

from dreamer_tiny import KEY, TINY, same


def test_symlog_and_twohot():
    x = jnp.array([-1e5, -3.0, 0.0, 1e-3, 7.0, 4e6])
    assert np.allclose(D.symexp(D.symlog(x)), x, rtol=2e-5)
    bins = D.twohot_bins(255)
    assert np.array_equal(bins, -bins[::-1]) and np.isclose(float(bins[-1]), math.expm1(20.0), rtol=1e-6)
    t = D.twohot(x, bins)
    assert np.allclose(t.sum(-1), 1.0) and int((np.asarray(t) > 0).sum(-1).max()) <= 2
    assert np.allclose(jnp.sum(t * bins, -1), x, rtol=1e-4, atol=1e-6)
    assert np.allclose(D.twohot(jnp.array([1e30]), bins)[0, -1], 1.0)
    assert float(D.twohot_mean(jnp.zeros((255,)), bins)) == 0.0          # zero-initialised heads predict 0
    # cross entropy is minimal at the target distribution, where the read-out returns the target
    logits = jnp.log(D.twohot(jnp.array(2.5), bins) + 1e-12)
    assert np.isclose(float(D.twohot_mean(logits, bins)), 2.5, rtol=1e-3)
    g = jax.grad(lambda l: D.twohot_loss(l, bins, (jnp.array(2.5), 1.0)))(logits)
    assert float(jnp.abs(g).max()) < 1e-5
    # the loss that reads two entries equals the cross entropy with the full code (Eq. 11)
    l = jax.random.normal(KEY, (6, 255))
    ref = -jnp.sum(t * jax.nn.log_softmax(l, -1), -1)
    assert np.allclose(D.twohot_loss(l, bins, (x, 1.0), (x, 0.5)), 1.5 * ref, rtol=1e-5)
    for y in (np.asarray(bins), np.random.default_rng(0).normal(size=4000) * 10.0 ** np.random.default_rng(1).uniform(-6, 8, 4000)):
        y = jnp.asarray(y, jnp.float32)
        lo, w = D._bracket(y, bins)
        assert bool(((bins[lo] <= y) & (y <= bins[lo + 1]) & (w >= 0) & (w <= 1)).all())


def test_lambda_return_matches_a_loop():
    r = np.random.default_rng(0)
    b, t, gamma, lam = 3, 9, 0.97, 0.9
    rew, val, boot = (r.normal(size=(b, t)) for _ in range(3))
    last = (r.random((b, t)) < 0.2).astype(float)
    term = last * (r.random((b, t)) < 0.5)
    out = np.asarray(D.lambda_return(*(jnp.asarray(x, jnp.float32) for x in (last, term, rew, val)), gamma, lam,
                                     boot=jnp.asarray(boot, jnp.float32)))
    for i in range(b):
        nxt = boot[i, -1]
        for j in reversed(range(t - 1)):
            c = lam * (1 - last[i, j + 1])
            nxt = rew[i, j + 1] + gamma * (1 - term[i, j + 1]) * ((1 - c) * boot[i, j + 1] + c * nxt)
            assert np.isclose(out[i, j], nxt, rtol=1e-4, atol=1e-5)
    # Eq. 5 with lambda = 1 is the discounted sum plus the discounted last value
    z = jnp.zeros((1, 4))
    full = D.lambda_return(z, z, jnp.array([[9.0, 1.0, 2.0, 3.0]]), jnp.full((1, 4), 10.0), 0.5, 1.0)
    assert np.isclose(float(full[0, 0]), 1 + 0.5 * 2 + 0.25 * 3 + 0.125 * 10)


def test_unimix_kl_and_straight_through():
    p = {"w": jnp.zeros((1, 6)), "b": jnp.array([[50.0, 0, 0], [0, 0, 0]])}
    logp = D._logits(p, jnp.zeros((1,)))
    assert np.allclose(jnp.exp(logp).sum(-1), 1.0, atol=1e-5)
    assert np.isclose(float(jnp.exp(logp).min()), D.UNIMIX / 3, rtol=1e-3)       # never deterministic
    assert float(D.kl(logp, logp)) == 0.0
    q = jnp.log(jnp.full((2, 3), 1 / 3))
    pr = np.exp(np.asarray(logp))
    assert np.isclose(float(D.kl(logp, q)), (pr * np.log(pr * 3)).sum(), rtol=1e-3)
    s = D._draw(logp, KEY)
    assert np.allclose(np.sort(np.asarray(s), -1), [[0, 0, 1]] * 2, atol=1e-6)
    g = jax.grad(lambda l: jnp.sum(D._draw(jax.nn.log_softmax(l), KEY) * jnp.arange(3.0)))(jnp.zeros((2, 3)))
    ref = jax.grad(lambda l: jnp.sum(jax.nn.softmax(l) * jnp.arange(3.0)))(jnp.zeros((2, 3)))
    assert np.allclose(g, ref, atol=1e-6)


def test_replay_keeps_time_order_and_final_observations():
    cfg = TINY
    buf = D.replay_init(2, 6, 1, 1, cfg)
    add = lambda b, v, m: D.replay_add(b, {"obs": jnp.full((2, 1), float(v)), "last": jnp.array([True, True])}, m)
    for v in range(8):                                   # plant 0 gets every row, plant 1 every second one
        buf = add(buf, v, jnp.array([True, v % 2 == 0]))
    assert buf.size.tolist() == [6, 4] and buf.ptr.tolist() == [2, 4]
    e, idx = D.replay_indices(buf, KEY, 256, 3)
    win = np.asarray(buf.obs[e[:, None], idx, 0])
    step = np.where(np.asarray(e) == 0, 1, 2)
    assert np.array_equal(np.diff(win, axis=1), np.stack([step, step], 1))          # consecutive rows
    assert set(win[np.asarray(e) == 0][:, 0]) == {2, 3, 4, 5} and set(win[np.asarray(e) == 1][:, 0]) == {0, 2}


def _batch(cfg, obs_dim=3, act_dim=1, seed=0):
    r = np.random.default_rng(seed)
    b, t = cfg.batch_size, cfg.batch_length + 1
    f = lambda *s: jnp.asarray(r.normal(size=s), jnp.float32)
    first = jnp.zeros((b, t), bool).at[1, 4].set(True)
    last = jnp.zeros((b, t), bool).at[1, 3].set(True)
    return {"obs": f(b, t, obs_dim), "act": f(b, t, act_dim), "rew": f(b, t), "first": first, "last": last,
            "term": last, "deter0": jnp.zeros((b, cfg.deter)), "stoch0": jnp.zeros((b, cfg.stoch), jnp.uint8)}


def _loss(params, batch, cfg):
    return D.dreamer_loss(params, params["val"], batch, (jnp.float32(0), jnp.float32(0)), KEY, 0.99, cfg)


@jax.jit
def _grad(params, batch, scales):
    """Gradient for loss scales passed as arrays, so that all cases share one compilation."""
    return jax.grad(lambda p: _loss(p, batch, dataclasses.replace(TINY, **scales))[0])(params)


def test_gradient_routing_and_episode_reset():
    cfg = TINY
    params = D.params_init(KEY, 3, 1, cfg)
    # value and actor heads start (almost) at zero; perturb them so that a gradient could flow anywhere
    leaves, tree = jax.tree.flatten(params)
    params = tree.unflatten([x + 0.05 * jax.random.normal(jax.random.PRNGKey(i), x.shape) for i, x in enumerate(leaves)])
    batch = _batch(cfg)
    scales = {k: getattr(cfg, k) for k in ("beta_pred", "beta_dyn", "beta_rep", "beta_repval", "free_nats")}
    mag = lambda g, k: max(float(jnp.abs(x).max()) for x in jax.tree.leaves(g[k]))
    g = _grad(params, batch, scales)
    assert all(mag(g, k) > 0 for k in g)
    # without model losses and the replayed critic, only actor and critic learn: imagination is not differentiated
    g = _grad(params, batch, {**scales, "beta_pred": 0.0, "beta_dyn": 0.0, "beta_rep": 0.0, "beta_repval": 0.0})
    assert mag(g, "pol") > 0 and mag(g, "val") > 0
    assert all(mag(g, k) == 0 for k in ("enc", "dyn", "dec", "rew", "con"))
    # KL terms below the free nats give no gradient
    g = _grad(params, batch, {**scales, "beta_pred": 0.0, "beta_repval": 0.0, "free_nats": 1e6})
    assert mag(g, "enc") == 0 and mag(g, "dyn") == 0
    # the state after an episode start does not depend on the episode before it
    other = dict(batch, obs=batch["obs"].at[1, :4].add(5.0), act=batch["act"].at[1, :4].add(1.0))
    deter = jax.jit(lambda b: _loss(params, b, cfg)[1][2])
    d0, d1 = deter(batch), deter(other)
    assert np.array_equal(d0[1, 3:], d1[1, 3:]) and not np.array_equal(d0[1, :3], d1[1, :3])


def test_policy_memory_batch_and_reset():
    params = D.params_init(KEY, 3, 1, TINY)
    pol = D.DreamerPolicy(params["enc"], params["dyn"], params["pol"], jnp.zeros(3), jnp.ones(3), jnp.array([200.0, 1.0]))
    act, init = D.make_act(None, TINY)
    c0 = init(pol)
    o = jax.random.normal(KEY, (5, 3))
    keys = jax.random.split(KEY, 5)
    a, c = jax.vmap(act, in_axes=(None, None, 0, None, 0))(pol, c0, o, True, keys)
    for i in range(5):
        ai, ci = act(pol, c0, o[i], True, keys[i])
        assert np.allclose(a[i], ai, atol=1e-6) and np.allclose(c[0][i], ci[0], atol=1e-6)
    dirty = jax.tree.map(lambda x: x + 0.7, c0)
    assert same(act(pol, dirty, o[0], True, KEY), act(pol, c0, o[0], True, KEY))         # ``first`` clears it
    assert not same(act(pol, dirty, o[0], False, KEY), act(pol, c0, o[0], False, KEY))


def test_std_scale_shrinks_the_action_noise():
    p = D.params_init(KEY, 3, 2, TINY)["pol"]
    x = 50.0 * jax.random.normal(KEY, (500, TINY.deter + TINY.stoch * TINY.classes))
    p = jax.tree.map(lambda v: v + jax.random.normal(KEY, v.shape), p)
    (m0, s0), (m1, s1) = D.actor_dist(p, x), D.actor_dist(p, x, 0.1)
    assert np.array_equal(m0, m1) and np.allclose(s1, 0.1 * s0) and 0.1 <= float(s0.min()) < 0.3 and 0.8 < float(s0.max()) <= 1.0


def test_optimizer_skips_non_finite_and_clips():
    p = {"a": jnp.ones((4,)), "b": jnp.ones(())}
    st = D.opt_init(p)
    q, st1, _ = D.opt_update(p, {"a": jnp.array([1.0, jnp.nan, 0, 0]), "b": jnp.ones(())}, st, 0.1, 0.3)
    assert same(q, p) and int(st1.step) == 0
    q, st1, _ = D.opt_update(p, {"a": jnp.full((4,), 1e6), "b": jnp.zeros(())}, st, 0.1, 0.3)
    assert np.allclose(q["a"], 0.9, atol=1e-5) and float(q["b"]) == 1.0                  # first LaProp step = lr
    assert np.isclose(float(jnp.sqrt(jnp.sum(st1.nu["a"]) / 1e-3)), 0.3 * 2.0, rtol=1e-3)  # norm clipped to 0.3 |p|


# ---- schedule and training ------------------------------------------------------------------------
@pytest.mark.parametrize("budget", [700, 1000, 10_000, 100_000, 1_000_000])
def test_plan_stays_within_budget(budget):
    p = D.plan(D.Config(), budget, 200)
    assert p["warmup_iters"] * p["num_envs"] <= max(budget // 10, D.Config().batch_length + 1)
    assert 0.9 * budget < p["real_steps"] <= budget
    assert 1 <= p["num_checkpoints"] <= p["cycles"]
    assert np.isclose(p["train_ratio"], 256.0)
    q = D.plan(D.Config(train_ratio=32.0), budget)
    assert q["real_steps"] <= budget and np.isclose(q["train_ratio"], 32.0)


def test_source_does_not_touch_the_plant_interior():
    names = {n.attr if isinstance(n, ast.Attribute) else n.id for n in
             ast.walk(ast.parse(pathlib.Path(D.__file__).read_text())) if isinstance(n, (ast.Attribute, ast.Name))}
    assert not names & {"_open", "scored_step", "_scored", "privileged", "unwrapped", "_env", "_sample", "_venv", "twin"}

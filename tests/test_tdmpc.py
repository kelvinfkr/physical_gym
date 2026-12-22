# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""TD-MPC2: building blocks against hand-written references, the replay window rule, the planner on a
problem with a known answer, the plant-step ledger, public-stream isolation, belief observations."""
import ast
import dataclasses
import os
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.mbrl import ReplayVecPlant, TapedVecPlant, VecPlant, make_pair
from physical_gym.mbrl import tdmpc as T
from physical_gym.mbrl.evaluate import make_evaluator, summarize
from physical_gym.train.spaces_util import ObsFlattener

TINY = dict(samples=32, pi_samples=4, elites=8, iterations=2, enc_dim=16, mlp_dim=16, latent_dim=16, num_q=3,
            batch=16, num_checkpoints=2)
KEY = jax.random.PRNGKey(0)

slow = pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="whole training runs: set RUN_SLOW=1")


@pytest.fixture(autouse=True)
def _full_float32():
    """Some GPUs multiply float32 matrices with reduced precision by default."""
    with jax.default_matmul_precision("highest"):
        yield


def _same(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


# ---- building blocks -----------------------------------------------------------------------------
def test_simnorm_is_a_set_of_simplices():
    x = 5.0 * jax.random.normal(KEY, (7, 32))
    z = np.asarray(T.simnorm(x, 8)).reshape(7, 4, 8)
    g = np.asarray(x, np.float64).reshape(7, 4, 8)
    np.testing.assert_allclose(z, np.exp(g) / np.exp(g).sum(-1, keepdims=True), atol=1e-6)
    np.testing.assert_allclose(z.sum(-1), 1.0, atol=1e-6)


def test_two_hot_roundtrip():
    c = T.Config()
    x = jnp.asarray([-2000.0, -16.3, -1.0, -0.013, 0.0, 0.2, 7.7, 900.0, 2.0e4])
    p = np.asarray(T.two_hot(x, c))
    np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-6)
    assert (p >= 0).all() and ((p > 0).sum(-1) <= 2).all()
    np.testing.assert_allclose(T.two_hot_inv(jnp.log(p + 1e-30), c), x, rtol=1e-3, atol=1e-5)
    assert float(T.two_hot(jnp.float32(1e9), c)[-1]) == 1.0                          # clipped at the last bin
    np.testing.assert_allclose(T.two_hot_inv(jnp.zeros(c.num_bins), c), 0.0, atol=1e-5)   # untrained head


def test_paper_size_and_discount():
    """Parameter counts printed in Appendix H (S = 39, A = 6, task embedding of 96 on every input) give
    the single-task counts when the 96 task inputs of every component are removed."""
    meta = T.Meta(T.Config(), 39, 6, 0.99)
    p = jax.eval_shape(lambda k: T._policy_init(k, meta), KEY)
    size = lambda t: sum(int(np.prod(v.shape)) for v in jax.tree.leaves(t))
    assert size(p.nets.enc) == 167936 - 96 * 256
    assert size(p.nets.dyn) == 843264 - 96 * 512
    assert size(p.nets.rew) == 631397 - 96 * 512
    assert size(p.pi) == 582668 - 96 * 512
    assert size(p.nets.q) == 3156985 - 5 * 96 * 512
    assert T.paper_discount(500) == pytest.approx(0.99)             # the value the paper quotes
    assert T.paper_discount(50) == 0.95 and T.paper_discount(10**5) == 0.995


def test_history_stack():
    m = T.Meta(T.Config(history=3), 2, 1, 0.99)
    o = lambda i: jnp.asarray([10.0 * i, 10.0 * i + 1])
    x = T._stack_init(o(0), m)
    for i in (1, 2, 3):
        x = T._stack_push(x, jnp.asarray([float(i)]), o(i), m)
    np.testing.assert_array_equal(x, [30, 31, 20, 21, 10, 11, 3, 2])      # newest first, then actions
    assert x.shape[0] == T._stack_dim(m)


def test_replay_windows_never_cross_an_episode_end():
    H, n, steps = 3, 2, 40
    rng = np.random.default_rng(0)
    done = rng.random((steps, n)) < 0.2
    rp = T.replay_init(steps, n, 1, 1)
    add = jax.jit(lambda rp, t, tag, d: T.replay_add(rp, t, tag, tag, tag[:, 0], tag + 1, d.astype(jnp.float32), d, H))
    ep = np.zeros(n)
    for t in range(steps):
        rp = add(rp, t, jnp.asarray(100 * ep + t, jnp.float32)[:, None], jnp.asarray(done[t]))
        ep = ep + done[t]
    want = {(t, e) for t in range(steps - H + 1) for e in range(n) if not done[t:t + H - 1, e].any()}
    got = np.asarray(rp.starts.data)[:int(rp.starts.size)]
    assert {(g // n, g % n) for g in got} == want and len(got) == len(want)
    e = T.replay_sample(rp, KEY, 500, H, 0.25)
    last = np.isin(np.asarray(e.x0[:, 0]), np.asarray(rp.x[rp.ends.data[:int(rp.ends.size)], 0]))
    assert int(rp.ends.size) > 0 and last[:125].all() and not last.all()
    b = T.replay_sample(rp, KEY, 500, H)
    a = np.asarray(b.act)[..., 0]
    assert (np.diff(a, axis=0) == 1).all()                          # consecutive steps of one episode
    np.testing.assert_array_equal(np.asarray(b.x0)[:, 0], a[0])
    np.testing.assert_array_equal(np.asarray(b.x1)[..., 0], a + 1)
    assert (np.asarray(b.term)[:-1] == 0).all()                     # an end can only be the last step


# ---- losses and gradients --------------------------------------------------------------------------
def _learner(**kw):
    cfg = T.Config(**{**TINY, **kw})
    ln = T.learner_init(KEY, T.Meta(cfg, 3, 2, 0.97))
    k = jax.random.split(KEY, 5)
    B, H = cfg.batch, cfg.horizon
    b = T.Batch(jax.random.normal(k[0], (B, 3)), jax.random.uniform(k[1], (H, B, 2), minval=-1.0),
                -jax.random.uniform(k[2], (H, B)), jax.random.normal(k[3], (H, B, 3)),
                (jax.random.uniform(k[4], (H, B)) < 0.2).astype(jnp.float32))
    return ln, b


def test_model_gradient_matches_finite_differences():
    ln, b = _learner(dropout=0.0)
    move = lambda v: v + 0.05 * jax.random.normal(jax.random.PRNGKey(v.size), v.shape)   # off the zero heads
    pol = T.TDMPCPolicy(jax.tree.map(move, ln.policy.nets), ln.policy.pi, ln.policy.rms, ln.policy.hyper, ln.policy.meta)
    f = jax.jit(lambda nets: T.model_loss(nets, pol, ln.q_target, b, KEY)[0])
    g = jax.jit(jax.grad(f))(pol.nets)
    for seed in range(3):
        d = jax.tree.map(lambda v: jax.random.normal(jax.random.PRNGKey(seed + v.size), v.shape), g)
        exact = sum(float(jnp.sum(x * y)) for x, y in zip(jax.tree.leaves(g), jax.tree.leaves(d)))
        h = 1e-3
        at = lambda s: float(f(jax.tree.map(lambda v, w: v + s * h * w, pol.nets, d)))
        assert (at(1) - at(-1)) / (2 * h) == pytest.approx(exact, rel=3e-2, abs=2e-3)


def test_one_update():
    ln, b = _learner()
    ln2, m = jax.jit(T.update)(ln, b, KEY)
    assert all(np.isfinite(float(v)) for v in m.values())
    for t0, t1, q in zip(*(jax.tree.leaves(x) for x in (ln.q_target, ln2.q_target, ln2.policy.nets.q))):
        np.testing.assert_allclose(t1, 0.99 * t0 + 0.01 * q, atol=1e-6)
    g = jax.jit(jax.grad(lambda nets: T.model_loss(nets, ln.policy, ln.q_target, b, KEY)[0]))(ln.policy.nets)
    assert float(jnp.abs(g.enc[0]["w"]).sum()) > 0


def test_updates_fit_a_fixed_batch():
    ln, b = _learner(lr=3e-3, enc_dim=64, mlp_dim=64)
    _, m = jax.jit(lambda s: jax.lax.scan(lambda s, k: T.update(s, b, k), s, jax.random.split(KEY, 500)))(ln)
    p = T.two_hot(b.rew, ln.policy.meta.cfg)
    floor = float(jnp.mean(0.5 ** jnp.arange(3) * jnp.mean(-jnp.sum(jax.scipy.special.xlogy(p, p), -1), 1)))
    r = np.asarray(m["reward_loss"])
    assert r[-1] - floor < 0.2 * (r[0] - floor)                     # cross-entropy above its entropy floor
    end = np.asarray(m["termination_loss"])                         # jumps from one update to the next, so not its last value
    assert np.median(end[-100:]) < 0.3 * end[0]


# ---- planner ----------------------------------------------------------------------------------------
def test_planner_finds_the_known_optimum(monkeypatch):
    """Learned parts replaced by z' = z + 0.5 a with reward -100 (z' - 1)^2 and no terminal value: the
    best first action is the remaining distance over 0.5, clipped to [-1, 1]."""
    cfg = T.Config(episodic=False, normalize_obs=False, latent_dim=8)
    pol = T._policy_init(KEY, T.Meta(cfg, 1, 1, 0.99))
    monkeypatch.setattr(T, "_encode", lambda nets, rms, x, c: x)
    monkeypatch.setattr(T, "_next", lambda nets, z, a, c: z + 0.5 * a)
    monkeypatch.setattr(T, "_reward", lambda nets, z, a, c: -100.0 * (z + 0.5 * a - 1.0)[..., 0] ** 2)
    monkeypatch.setattr(T, "_pi", lambda pi, z, k, c: (jnp.zeros(z.shape[:-1] + (1,)), jnp.zeros(z.shape[:-1])))
    monkeypatch.setattr(T, "_q_two", lambda q, z, a, k, c, red, drop=0.0: jnp.zeros(z.shape[:-1]))
    for z0, want in ((0.0, 1.0), (0.8, 0.4), (1.3, -0.6)):
        a, mean = T._latent_plan(pol, jnp.asarray([z0]), jnp.zeros((3, 1)), KEY, False)
        assert float(a[0]) == pytest.approx(want, abs=0.12)
        assert float(mean[0, 0]) == pytest.approx(want, abs=0.08)


def test_batched_decisions_equal_single_ones():
    pol = T._policy_init(KEY, T.Meta(T.Config(**TINY), 3, 1, 0.97))
    c0 = T.init_carry(pol)
    obs, ks = jax.random.normal(KEY, (4, 3)), jax.random.split(KEY, 4)
    a, _ = jax.vmap(lambda o, k: T.act_fn(pol, c0, o, True, k))(obs, ks)
    for i in range(4):
        np.testing.assert_allclose(T.act_fn(pol, c0, obs[i], True, ks[i])[0], a[i], atol=2e-5)
    assert (np.abs(np.asarray(a)) <= 1).all()
    dirty = jax.tree.map(lambda v: v + 3.0, c0)                     # memory is ignored at an episode start
    np.testing.assert_array_equal(T.act_fn(pol, dirty, obs[0], True, ks[0])[0],
                                  T.act_fn(pol, c0, obs[0], True, ks[0])[0])


# ---- whole runs ----------------------------------------------------------------------------------------
@slow
def test_ledger_and_public_stream_only():
    """The run is repeated on a plant that only replays the public stream: identical parameters. The tape
    counts the plant calls independently of the ledger and shows that decisions are held as configured."""
    pair = make_pair("toy-tank-v1")
    cfg = T.Config(**TINY, num_envs=2, history=2, action_repeat=3, seed_steps=60)
    budget = 251
    vp = VecPlant(pair.plant, 2)
    pl = T.plan(cfg, budget, pair.episode_steps)
    p1, snaps, m, u = T.train(pair, cfg, KEY, budget, real=TapedVecPlant(vp, 130))
    rec = TapedVecPlant.recording(u["final_plant_state"])
    assert rec.reward.size == u["real_steps"] == pl["real_steps"] == u["checkpoint_real_steps"][-1] <= budget
    assert float(p1.gamma) == pytest.approx(pair.gamma**3)
    v = np.asarray(rec.info["terminal_obs"]["valve_last"]).reshape(-1, 3, 2)      # decision, held step, plant
    assert (v == v[:, :1]).all() and len(np.unique(v[:, 0])) > 20
    p2, _, _, u2 = T.train(pair, cfg, KEY, budget, real=ReplayVecPlant(rec, 2, vp))
    assert u2["real_steps"] == u["real_steps"] and _same(p1, p2)
    assert _same(p1, jax.tree.map(lambda v: v[-1], snaps))
    init = T.learner_init(jax.random.split(KEY, 3)[0], p1.meta).policy
    assert not _same(p1.nets.dyn, init.nets.dyn) and not _same(p1.pi, init.pi)


def test_scored_actions_are_held():
    # four action dimensions: an untrained planner often clips a single one to the same bound twice
    pol = T._policy_init(KEY, T.Meta(T.Config(**TINY, action_repeat=4), 3, 4, 0.97))
    c, seen, act = T.init_carry(pol), [], jax.jit(T.act_fn)
    for t in range(9):
        a, c = act(pol, c, jnp.ones(3) * t, t == 0, jax.random.PRNGKey(t))
        seen.append(np.asarray(a))
    same = [bool((seen[t] == seen[t - 1]).all()) for t in range(1, 9)]
    assert same == [True, True, True, False, True, True, True, False]


def test_shaping_sums_to_the_initial_potential():
    """On every complete episode the discounted sum of the shaping terms is -Phi(s0)."""
    pair = make_pair("toy-tank-v1")
    pair.twin.training_potential_obs = lambda obs: -3.0 - 2.0 * obs["valve_last"] - obs["level"]
    cfg = T.Config(**TINY, action_repeat=3, seed_steps=1500, reward_scale=1.0)
    runs = [T.make_train(pair, dataclasses.replace(cfg, shaping=s), 6000)[0] for s in (None, "potential")]
    (plain, _), (shaped, _) = (jax.jit(run.random_phase)(KEY) for run in runs)
    n = 500                                            # decisions in the random phase
    assert (plain.replay.act[:n] == shaped.replay.act[:n]).all()
    extra = np.asarray(shaped.replay.rew - plain.replay.rew, np.float64)[:n]
    x, term = np.asarray(plain.replay.x)[:n], np.asarray(plain.replay.term)[:n]
    x1 = np.asarray(plain.replay.x1)[:n]
    space = pair.plant.observation_space()
    flat, zero = ObsFlattener(space), {k: jnp.zeros(sp.shape) for k, sp in space.spaces.items()}
    column = {k: int(np.argmax(flat({**zero, k: jnp.ones_like(zero[k])}))) for k in ("valve_last", "level")}
    phi = lambda v: -3.0 - 2.0 * v[column["valve_last"]] - v[column["level"]]
    g = float(shaped.ln.policy.gamma)
    ends = np.flatnonzero((x[1:] != x1[:-1]).any(1) | (term[:-1] > 0))
    assert len(ends) >= 2
    start = 0
    for e in ends:
        w = g ** np.arange(e + 1 - start)
        left = 0.0 if term[e] else g ** (e + 1 - start) * phi(x1[e])       # a time limit keeps its potential
        assert np.sum(w * extra[start:e + 1]) == pytest.approx(left - phi(x[start]), abs=2e-3)
        start = e + 1


def test_learner_source_does_not_touch_privileged_names():
    tree = ast.parse(pathlib.Path(T.__file__).read_text())
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    used |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    used |= {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    used |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not used & {"_open", "scored_step", "_scored", "_payload_do_not_touch", "unwrap_state", "privileged",
                       "unwrapped", "_env", "_sample", "_venv", "scenarios", "evaluate"}


@slow
def test_belief_observations_train_several_seeds_and_score():
    """Readings plus the state reconstructed by the environment's estimator."""
    sensors, pair = make_pair("toy-tank-v1"), make_pair("toy-tank-v1", obs_level="belief")
    dim = lambda p: ObsFlattener(p.plant.observation_space()).dim
    cfg = T.Config(**TINY, seed_steps=20)
    pol, snaps, m, u = T.train_seeds(pair, cfg, jax.random.split(KEY, 2), 80)
    assert u["real_steps"] == 80 and np.isfinite(np.asarray(m["value_loss"])).all()
    assert pol.meta.obs_dim == dim(pair) > dim(sensors)
    one, two = (jax.tree.map(lambda v: v[i], pol) for i in (0, 1))
    assert not _same(one, two)
    act, carry = T.make_act(pair, cfg)
    e = summarize(make_evaluator(pair._replace(episode_steps=10), act, 4, init_carry=carry)(two, KEY))
    assert np.isfinite(e["eval_mean_return"]) and 1 <= e["eval_mean_length"] <= 10


def test_small_max_std_keeps_every_training_action_small():
    """Random phase and planner: with ``max_std`` 0.05 no action of a short run comes near the bounds."""
    pair = make_pair("toy-tank-v1")
    cfg = T.Config(**TINY, seed_steps=20)
    run, pl = T.make_train(pair, cfg, 60)
    hyper = T._hyper(cfg, 0.97)
    std = lambda top: np.asarray(jax.jit(run.random_phase)(KEY, hyper._replace(min_std=jnp.float32(0.01), max_std=jnp.float32(top)))[0].replay.act)[:pl["warmup_iters"]].std()
    assert 0.02 < std(0.05) < 0.09 and 0.4 < std(2.0) < 0.8
    pol = T.learner_init(KEY, T.Meta(cfg, ObsFlattener(pair.plant.observation_space()).dim, pair.plant.act_dim, 0.97), hyper._replace(min_std=jnp.float32(0.01), max_std=jnp.float32(0.05))).policy
    x = jnp.zeros(T._stack_dim(pol.meta))
    draws = jax.vmap(lambda k: T._latent_plan(pol, x, jnp.zeros((cfg.horizon, pair.plant.act_dim)), k, True)[0])(jax.random.split(KEY, 64))
    assert np.abs(draws).max() < 0.7


@slow
def test_command_line_entry():
    from physical_gym.mbrl.train import run
    out = run("lq-v0", "tdmpc2", 80, 0, eval_episodes=4, num_checkpoints=2,
              overrides={**TINY, "seed_steps": 20})
    assert out["ledger"]["real_steps"] == 80 and len(out["curves"]["eval_mean_return"]) == 2

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""adaptive-optics-*: contract, isolation of hidden quantities, gradients, latency, twin statistics (fast; no download)."""
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym import core
from physical_gym.core.rollout import rollout
from physical_gym.core.wrappers import VecEnv

KEY = jax.random.PRNGKey(7)
KW = dict(episode_frames=30)
SLOW = pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="set RUN_SLOW=1")


@pytest.fixture(scope="module")
def envs():
    return {n: core.make(n, **KW) for n in ("adaptive-optics-v1", "adaptive-optics-twin-v1", "adaptive-optics-modal14-v1", "adaptive-optics-modal14-twin-v1")}


def trace(env, p, acts, key=KEY):
    def f(s, x):
        a, k = x
        s, o, r, d, i = env.step(s, a, k, p)
        return s, (o, r, d, i)
    s, o = env.reset(key, p)
    return o, jax.lax.scan(f, s, (acts, jax.random.split(jax.random.fold_in(key, 1), len(acts))))


@pytest.mark.parametrize("name", ["adaptive-optics", "adaptive-optics-modal14"])
def test_plant_and_twin_share_every_public_field(envs, name):
    a, b = envs[name + "-v1"], envs[name + "-twin-v1"]
    pa, pb = a.default_params(), b.default_params()
    assert a.observation_space(pa).to_dict() == b.observation_space(pb).to_dict()
    assert a.action_space(pa).to_dict() == b.action_space(pb).to_dict()
    out = []
    for e, p in ((a, pa), (b, pb)):
        s, o = jax.eval_shape(e.reset, KEY, p)
        _, o1, r, d, i = jax.eval_shape(e.step, s, jnp.zeros(e.act_dim), KEY, p)
        out.append(jax.tree.map(lambda x: (x.shape, str(x.dtype)), (o, o1, r, d, i)))
    assert out[0] == out[1]


@pytest.mark.parametrize("name", ["adaptive-optics-v1", "adaptive-optics-modal14-twin-v1"])
def test_pure_reproducible_and_batch_equals_single(envs, name):
    env, n = envs[name], 3
    p = jax.vmap(env.sample_params)(jax.random.split(KEY, n))
    v = VecEnv(env, n, batched_params=True)
    k1, k2 = jax.random.split(KEY)
    act = 0.3 * jax.random.uniform(k2, (n, env.act_dim), minval=-1.0)
    s, o = v.reset(k1, p)
    step = jax.jit(v.step)
    _, o1, r1, _, _ = step(s, act, k2, p)
    assert (np.asarray(step(s, act, k2, p)[1]) == np.asarray(o1)).all()
    for i in range(n):
        pi = jax.tree.map(lambda x: x[i], p)
        si, oi = env.reset(jax.random.split(k1, n)[i], pi)
        _, oj, rj, _, _ = env.step(si, act[i], jax.random.split(k2, n)[i], pi)
        np.testing.assert_allclose(oi, o[i], atol=2e-5)
        np.testing.assert_allclose(oj, o1[i], atol=2e-5)
        np.testing.assert_allclose(rj, r1[i], rtol=2e-4)
    assert env.observation_space(None).contains(o1[0]) and np.isfinite(np.asarray(o1)).all()


def test_every_reset_meets_a_new_atmosphere_unless_the_instance_is_fixed(envs):
    env = envs["adaptive-optics-v1"]
    keys = jax.random.split(KEY, 4)
    assert len(np.unique(np.asarray(jax.vmap(env.reset, (0, None))(keys, env.default_params())[0].instance.r0))) == 4
    assert len(np.unique(np.asarray(jax.vmap(env.reset, (0, None))(keys, env.sample_params(KEY))[0].instance.r0))) == 1


@pytest.mark.parametrize("name", ["adaptive-optics-v1", "adaptive-optics-twin-v1", "adaptive-optics-modal14-v1"])
def test_observation_holds_only_slopes_and_issued_commands(envs, name):
    """Replace every hidden quantity by rubbish: the observation must not move."""
    env = envs[name]
    p = env.default_params()
    s, _ = env.reset(KEY, p)
    s = env.step(s, 0.5 * jnp.ones(env.act_dim), KEY, p)[0]
    bad = lambda t: jax.tree.map(lambda x: jnp.full_like(x, 77), t)      # noqa: E731
    fake = s._replace(instance=bad(s.instance)._replace(noise=s.instance.noise), turb=bad(s.turb), var_um2=jnp.nan, strehl=jnp.nan)
    o = env.observe(s, p, KEY)
    assert (np.asarray(o) == np.asarray(env.observe(fake, bad(p), KEY))).all()
    _, c, c1 = env.split_obs(o)
    np.testing.assert_allclose(c, env.cmd_map @ np.asarray(s.cmd), atol=1e-5)
    np.testing.assert_allclose(c1, env.cmd_map @ np.asarray(s.cmd_prev), atol=1e-5)


@pytest.mark.parametrize("obs", ["sensors", "belief"])
@pytest.mark.parametrize("name", ["adaptive-optics-v1", "adaptive-optics-modal14-v1", "adaptive-optics-twin-v1", "adaptive-optics-modal14-twin-v1"])
def test_same_readings_from_another_telescope_give_the_same_observation(name, obs):
    """The whole reset and step with another atmosphere, wavefront, mirror error, delay and noise level underneath, while the wavefront sensor returns the same slopes:
    every channel of the observation stays bit-identical.  Runs past frame 50, where the belief refits the atmosphere."""
    from physical_gym import assim
    env = assim.make(name, obs=obs)
    raw, frames = env.unwrapped, 55
    p = [env.default_params()._replace(resample=False, instance=raw.draw_instance(jax.random.PRNGKey(k))) for k in (1, 2)]
    for u, v in zip(jax.tree.leaves(p[0].instance), jax.tree.leaves(p[1].instance)):
        assert (np.asarray(u) != np.asarray(v)).any()                                                # every hidden number of the telescope differs
    sensor = type(raw)._slopes

    def with_slopes(run, slopes):
        """run() with the wavefront sensor returning `slopes`."""
        raw._slopes = lambda state, key: slopes
        try:
            return run()
        finally:
            del raw._slopes

    reset = jax.jit(lambda y, k, q: with_slopes(lambda: env.reset(k, q), y))
    step = jax.jit(lambda y, s, a, k, q: with_slopes(lambda: env.step(s, a, k, q), y))
    read = jax.jit(lambda s, k: sensor(raw, s, k))
    core = lambda s: s.env_state if hasattr(s, "env_state") else s                                   # noqa: E731
    same = lambda a, b: all((np.asarray(u) == np.asarray(v)).all() for u, v in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))      # noqa: E731
    z = jnp.zeros(136, jnp.float32)
    y = read(core(reset(z, KEY, p[0])[0]), KEY)                                                      # what the sensor of the first telescope reads
    (s, o), (t, q) = reset(y, KEY, p[0]), reset(y, KEY, p[1])
    assert same(o, q), "reset"
    assert not same(raw.truth(core(s)), raw.truth(core(t)))
    rewards = []
    for i in range(frames):
        k = jax.random.fold_in(KEY, i)
        a = 0.3 * jax.random.normal(k, (raw.act_dim,))
        y = read(core(step(y, s, a, k, p[0])[0]), k)
        (s, o, r, _, _), (t, q, r1, _, _) = step(y, s, a, k, p[0]), step(y, t, a, k, p[1])
        assert same(o, q), f"step {i}"
        rewards.append((float(r), float(r1)))
    assert np.isfinite(np.concatenate([np.ravel(x) for x in jax.tree.leaves(o)])).all()
    assert all(u != v for u, v in rewards) and not same(raw.truth(core(s)), raw.truth(core(t)))       # the two telescopes really were different
    free = [jax.jit(env.reset)(KEY, x) for x in p]                                                   # reverse check: with the sensor free again the exchange does show,
    free1 = [jax.jit(env.step)(x[0], a, k, y)[1] for x, y in zip(free, p, strict=True)]              # after the reset and after a step
    for u, v in ((free[0][1], free[1][1]), free1):
        assert set(u) == set(v) if isinstance(u, dict) else u.shape == v.shape
        u, v = ((x["sensors"] if isinstance(x, dict) else x) for x in (u, v))
        assert (np.asarray(raw.split_obs(u)[0]) != np.asarray(raw.split_obs(v)[0])).all()


def test_the_reading_swap_would_catch_a_leak():
    """The same swap on obs_level "full", which does show the truth, must be noticed."""
    env = core.make("adaptive-optics-modal14-v1", obs_level="full")
    p = [env.default_params()._replace(resample=False, instance=env.draw_instance(jax.random.PRNGKey(k))) for k in (1, 2)]
    env._slopes = lambda state, key: jnp.zeros(136, jnp.float32)
    a, b = (np.asarray(env.reset(KEY, q)[1]) for q in p)
    n = core.make("adaptive-optics-modal14-v1").observation_space(None).shape[0]
    assert (a[:n] == b[:n]).all() and (a[n:] != b[n:]).any()


def test_reward_is_a_physical_quantity():
    a = 0.2 * jnp.ones((3, 14))
    out = {}
    for kind in ("wavefront", "strehl"):
        env = core.make("adaptive-optics-modal14-v1", reward=kind, **KW)
        out[kind] = trace(env, env.default_params(), a)[1][1]
    c = out["wavefront"][3]["costs"]
    np.testing.assert_allclose(out["wavefront"][1], -c["wavefront_rad2"])
    np.testing.assert_allclose(out["strehl"][1], 1 - c["strehl_loss"], rtol=1e-5)
    env = core.make("adaptive-optics-v1", reward="slopes", **KW)
    o, r, _, _ = trace(env, env.default_params(), jnp.zeros((3, 60)))[1][1]
    np.testing.assert_allclose(r, -(o[:, :136] ** 2).mean(1), rtol=1e-5)               # computable from the instrument alone


@pytest.mark.parametrize("name", ["adaptive-optics-v1", "adaptive-optics-modal14-twin-v1"])
@pytest.mark.parametrize("kind", ["wavefront", "strehl"])
def test_action_gradient_matches_finite_differences(name, kind):
    env = core.make(name, reward=kind, obs_level="sensors_ideal", **KW)
    p = env.sample_params(KEY)
    k = jax.random.split(KEY, 3)
    a = (0.05 if env.n_modes is None else 0.2) * jax.random.normal(k[0], (4, env.act_dim))
    f = jax.jit(lambda x: trace(env, p, x)[1][1][1].sum())
    g = jax.grad(f)(a)
    d = jax.random.normal(k[1], a.shape) + 3 * g / jnp.linalg.norm(g) * a.size ** 0.5 / 3      # along the gradient plus noise: no cancellation
    an = float((g * d).sum())
    fd = [(float(f(a + h * d)) - float(f(a - h * d))) / (2 * h) for h in (0.01, 0.0025)]
    assert abs(fd[1] - an) < 0.01 * abs(an), (fd, an)
    if kind == "strehl":                                                                # truncation error falls with h^2 (the wavefront cost is quadratic: none)
        assert abs(fd[1] - an) < 0.2 * abs(fd[0] - an) + 2e-3 * abs(an), (fd, an)


def test_latency_and_stroke():
    env = core.make("adaptive-optics-v1", obs_level="sensors_ideal", mismatch="registered", **KW)
    p = env.nominal_params()
    calm = p.instance._replace(r0=jnp.float32(1e6))
    a = jnp.zeros((4, 60)).at[0, 20].set(1.0)
    seen = {}
    for lat in (0.0, 1.0):
        o, _, _, i = trace(env, p._replace(instance=calm._replace(latency=jnp.float32(lat))), a)[1][1]
        seen[lat] = np.abs(np.asarray(o[:, :136])).max(1)
        assert not i["violations"]["stroke"].any()
    assert seen[0.0][0] > 0.05 and seen[1.0][0] < 1e-4 and abs(seen[1.0][1] - seen[0.0][0]) < 1e-5
    i = trace(env, p, jnp.ones((10, 60)))[1][1][3]
    assert i["violations"]["stroke"][-1] and not i["violations"]["stroke"][0]


def test_mirror_shift_moves_the_wavefront():
    from physical_gym.envs.adaptive_optics import env as A, optsim as O
    n = O.NG + 2 * A.PAD
    x = jnp.arange(n) - A.PAD
    w = A._shift_axis(jnp.broadcast_to(jnp.sin(0.15 * x)[:, None], (n, 4)), jnp.float32(0.7))
    np.testing.assert_allclose(w[:, 0], jnp.sin(0.15 * (jnp.arange(O.NG) - 0.7)), atol=1e-3)


def test_twin_atmosphere_keeps_its_variance(envs):
    env = envs["adaptive-optics-modal14-twin-v1"]
    s, _ = env.reset(KEY, env.nominal_params())
    x = jax.lax.scan(lambda t, k: (env._twin_advance(s.instance, t, k), None), s.turb, jax.random.split(KEY, 500))[0][0]
    assert abs(float(x[:, 0].var()) - 1) < 0.07 and abs(float(x[:, 1].var()) - 1) < 0.07 and abs(float((x[:, 0] * x[:, 1]).mean())) < 0.05


def test_episode_ends_by_time_and_rules_correct_the_wavefront(envs):
    from physical_gym.envs.adaptive_optics import policies
    for name in ("adaptive-optics-v1", "adaptive-optics-modal14-v1"):
        env = envs[name]
        p = env.default_params()
        zero = rollout(env, p, lambda k, o: jnp.zeros((o.shape[0], env.act_dim)), KEY, 30, 8)[0]
        for pol in (policies.rules(env)["polc" if name == "adaptive-optics-v1" else "integrator"],):
            rule = rollout(env, p, pol, KEY, 30, 8)[0]
            assert bool(rule.done[-1].all()) and not bool(rule.done[:-1].any()) and bool(rule.info["truncated"][-1].all())
            assert float(rule.info["costs"]["wavefront_rad2"][15:].mean()) < 0.5 * float(zero.info["costs"]["wavefront_rad2"][15:].mean())
            assert float(rule.info["metrics"]["strehl"][15:].mean()) > 3 * float(zero.info["metrics"]["strehl"][15:].mean())


# ---------------------------------------------------------------- state reconstruction
@pytest.mark.parametrize("name", ["adaptive-optics-modal14-v1", pytest.param("adaptive-optics-v1", marks=SLOW)])
def test_belief_depends_on_the_records_only_and_batch_equals_single(name):
    """Scramble everything hidden in the plant but keep the observation: the belief must stay bit-identical."""
    from physical_gym.assim import BeliefEnv
    env = core.make(name, episode_frames=12)
    benv = BeliefEnv(env, env.estimator(fits=(4, 8)))
    p = env.default_params()
    n = 2
    keys = jax.random.split(KEY, n)
    s, o = jax.vmap(benv.reset, (0, None))(keys, p)
    est = benv.est
    obs, acts = [o["sensors"]], []
    step = jax.jit(jax.vmap(benv.step, (0, 0, 0, None)))
    for i in range(10):
        a = 0.3 * jax.random.normal(jax.random.fold_in(KEY, i), (n, env.act_dim))
        s, o, _, _, info = step(s, a, jax.random.split(jax.random.fold_in(KEY, 50 + i), n), p)
        obs.append(o["sensors"]), acts.append(a)
    assert benv.observation_space(p).contains(jax.tree.map(lambda x: x[0], o))
    adv = jax.jit(jax.vmap(lambda b, a, x, k: est.advance(b, a, x, 1, k)[0]))
    b = jax.vmap(lambda k, x: est.start(k, x)[0])(keys, obs[0])                        # no plant anywhere in this loop
    for a, x in zip(acts, obs[1:]):
        b = adv(b, a, x, keys)
    m = jax.vmap(est.summary)(b)
    w = jax.vmap(est.summary)(s.belief)
    np.testing.assert_allclose(m["mean"], w["mean"], rtol=1e-4, atol=1e-4)
    # the same with a scrambled plant state next to an unchanged record
    bad = s._replace(env_state=jax.tree.map(lambda q: jnp.full_like(q, 3), s.env_state))
    k = jax.random.split(KEY, n)
    x = jax.vmap(lambda st, ob, kk: benv._after(st, st.env_state, ob, jnp.zeros(env.act_dim), kk, {})[0].belief)
    for u, v in zip(jax.tree.leaves(x(s, obs[-1], k)), jax.tree.leaves(x(bad, obs[-1], k))):
        assert (np.asarray(u) == np.asarray(v)).all()
    one = est.start(keys[1], obs[0][1])[0]
    for a, x1 in zip(acts, obs[1:]):
        one = jax.jit(lambda b, a, x: est.advance(b, a, x, 1, KEY)[0])(one, a[1], x1[1])
    np.testing.assert_allclose(est.summary(one)["mean"], m["mean"][1], rtol=2e-2, atol=5e-3)


def test_truth_matches_the_fields_and_the_mirror_modes():
    """With the mirror at minus the true modes the wavefront left over is what the mirror cannot make."""
    env = core.make("adaptive-optics-v1", obs_level="sensors_ideal", mismatch="registered", **KW)
    p = env.nominal_params()
    s, _ = env.reset(KEY, p)
    est = env.estimator()
    tr = env.truth(s)
    assert tr.shape == (len(est.fields),)
    cmd = jnp.asarray(-env.V[:, :57], jnp.float32) @ tr[:57]
    _, var, _ = env._measure(s.instance, (), jnp.float32(0.0), cmd)
    assert float(var) < 0.12 * float(s.var_um2)                                         # fitting error of 57 modes: about 0.2 um of 0.7 um rms
    best = float(var)
    for i in (0, 20, 50):                                                               # and no mode can be improved by a further correction
        for d in (0.05, -0.05):
            assert float(env._measure(s.instance, (), jnp.float32(0.0), cmd + d * jnp.asarray(env.V[:, i], jnp.float32))[1]) > best


def test_full_observation_appends_the_truth():
    env = core.make("adaptive-optics-modal14-v1", obs_level="full", **KW)
    p = env.default_params()
    s, o = env.reset(KEY, p)
    assert env.observation_space(p).contains(o)
    np.testing.assert_allclose(o[3 * 14:], env.truth(s))


def test_twin_states_drawn_from_the_belief_agree_with_it():
    """On the twin itself the draws must centre on the reconstruction, spread like its error, and reproduce the recorded slopes."""
    env = core.make("adaptive-optics-modal14-twin-v1", **KW)
    est, p = env.estimator(), env.nominal_params()
    s, o = env.reset(KEY, p)
    b = est.start(KEY, o)[0]

    def step(c, k):
        s, b = c
        a = 0.2 * jax.random.normal(k, (14,))
        s, o, _, _, _ = env.step(s, a, k, p)
        return (s, est.advance(b, a, o, 1, k)[0]), None
    (s, b), _ = jax.lax.scan(step, (s, b), jax.random.split(KEY, 20))
    x = est.ensemble(b, KEY, 64)
    assert jax.tree.structure(x) == jax.tree.structure(s) and jax.tree.map(lambda u: u.shape[1:], x) == jax.tree.map(jnp.shape, s)
    np.testing.assert_allclose(x.cmd[0], s.cmd, atol=2e-3)
    m = jax.vmap(env.truth)(x)[:, :14]
    sm = est.summary(b)
    z = (np.asarray(m).mean(0) - np.asarray(sm["mean"][:14])) / np.asarray(sm["std"][:14])
    ratio = np.asarray(m).std(0) / np.asarray(sm["std"][:14])
    assert np.abs(z).max() < 1.0 and 0.6 < np.median(ratio) < 1.7, (z.round(2), ratio.round(2))
    raw = np.asarray(jax.vmap(env._measure, (0, 0, None, 0))(x.instance, x.turb, None, x.cmd)[0]) @ env.slope_map.T
    assert np.abs(raw.mean(0) - np.asarray(env.split_obs(env.observe(s, p, KEY))[0])).max() < 0.1      # [um], read noise and slow error included


@pytest.mark.parametrize("name", ["adaptive-optics-modal14-twin-v1", pytest.param("adaptive-optics-twin-v1", marks=SLOW)])
def test_twin_states_at_the_start_ignore_frames_that_do_not_exist(name):
    """The history is padded before the memory of 14 frames is full.  The padding is not a reading: whatever stands there, the draws stay the same."""
    env = core.make(name, **KW)
    est, p = env.estimator(), env.nominal_params()
    s, o = env.reset(KEY, p)
    b = est.start(KEY, o)[0]

    def draws(b):
        return jax.tree.leaves(est.ensemble(b, KEY, 4)._replace(t=0))

    def other_padding(b, frames):
        return dict(b, y0=b["y0"].at[frames:].set(3.0), dd=b["dd"].at[frames:].set(1.0))
    for frame in range(1, 17):
        if frame in (1, 5, 14):
            for x, y in zip(draws(b), draws(other_padding(b, frame))):
                np.testing.assert_array_equal(x, y, err_msg=f"after {frame} frames")
        if frame == 1:                                                                    # and the frame that exists does count
            assert any(np.abs(np.asarray(x) - np.asarray(y)).max() > 1e-3 for x, y in zip(draws(b), draws(other_padding(b, 0))))
        s, o, _, _, _ = env.step(s, jnp.zeros(env.act_dim), KEY, p)
        b = est.advance(b, jnp.zeros(env.act_dim), o, frame, KEY)[0]


def test_gradients_through_the_belief_stay_finite_across_a_refit():
    """In about one episode in ten the fit at frame 50 puts the read noise at exactly zero, where its square root has no derivative.  The fit is a constant for gradients;
    the estimated delay, and through it the wavefront ahead, keeps its own."""
    env = core.make("adaptive-optics-twin-v1")
    est, p, m = env.estimator(), env.default_params(), env.estimator().model.k
    roots = jax.vmap(jax.random.PRNGKey)(jnp.arange(4))                                   # the fits of 0 and 3 end at zero

    def start(key):
        s, o = env.reset(key, p)
        return s, est.start(key, o)[0]

    def walk(c, a, first):
        def frame(c, x):
            def one(s, b, a, key):
                k = jax.random.fold_in(key, x[1])
                s, o, r, _, _ = env.step(s, a, k, p)
                b = est.advance(b, a, o, 0, k)[0]
                return (s, b), (r, est.summary(b))
            return jax.vmap(one)(*c, x[0], roots)
        return jax.lax.scan(frame, c, (a, first + jnp.arange(len(a))))
    c = jax.jit(lambda: walk(jax.vmap(start)(roots), jnp.zeros((44, 4, 60)), 0)[0])()

    def loss(a, part):
        (_, b), (r, q) = walk(c, a, 44)
        return (r.sum() + q["mean"].sum() + q["std"].sum(), q["mean"][-1, :, m:2 * m].sum())[part], (b["fit"]["w"][:, -2], q["mean"])
    push = 0.1 * jax.random.normal(KEY, (8, 4, 60))
    g, (noise, mean) = jax.jit(jax.grad(loss, has_aux=True), static_argnums=1)(push, 0)
    assert (np.asarray(noise) == 0).any() and np.isfinite(np.asarray(mean)).all()          # the case is there, and the estimate is fine
    assert np.isfinite(np.asarray(g)).all()
    ahead = np.asarray(jax.jit(jax.grad(loss, has_aux=True), static_argnums=1)(push, 1)[0])
    assert np.isfinite(ahead).all() and np.abs(ahead).max() > 0


def test_tables_of_the_page_use_the_registered_rule_and_no_reported_episode_for_a_choice():
    """The estimator is scored with the loop closed by baselines()["rule"], against what it says before its first fit; the oracle's weight is the best on the tuning episodes."""
    folder = Path(__file__).resolve().parents[1] / "docs/envs/adaptive_optics"
    scores, table = (json.loads((folder / f"env_{n}.json").read_text()) for n in ("estimator", "baselines"))
    for case, name in (("plant_full", "adaptive-optics-v1"), ("plant_modal14", "adaptive-optics-modal14-v1")):
        est = core.make(name).estimator()
        start = dict(zip((f.name for f in est.fields[-6:]), np.asarray(est.model.physical(est.model.w0, 0.0))))
        assert scores[case]["rule"] == "baselines()['rule']"
        for q, v in scores[case]["prior_centre"].items():
            short = next(n for n in start if q.startswith(n))
            assert v == pytest.approx(float(start[short]), rel=1e-5, abs=1e-6), q
    for tag in ("full", "modal14"):
        o = table[tag]["oracle"]
        assert "oracle_mu_" + o["effort_weight"] == max(o["return_by_weight_tuning_episodes"], key=o["return_by_weight_tuning_episodes"].get)


def test_horizon_and_discount_are_declared():
    env = core.make("adaptive-optics-modal14-v1", episode_frames=7)
    p = env.default_params()
    assert int(p.horizon) == 7 and (env.gamma, env.gamma_alternative) == (0.99, 0.97)
    s, _ = env.reset(KEY, p)
    for i in range(7):
        assert int(s.t) == i
        s, _, _, d, info = env.step(s, jnp.zeros(14), KEY, p)
        assert bool(d) == (i == 6) == bool(info["truncated"])


def test_predictive_law_respects_the_electrode_limits_and_is_optimal():
    from physical_gym.envs.adaptive_optics import policies as P
    env = core.make("adaptive-optics-v1", **KW)
    k = jax.random.split(KEY)
    y = jax.random.normal(k[0], (32, 57)) * jnp.asarray(env.mode_sd[:57], jnp.float32)
    c = 0.5 * jnp.tanh(jax.random.normal(k[1], (32, 60)))
    a = P.law_arrays(env, 1e-4, 3e-3)
    lo, hi = jnp.maximum(-1.0, 0.99 * c - 0.2), jnp.minimum(1.0, 0.99 * c + 0.2)
    A = np.linalg.inv(np.asarray(a["R"], np.float64)) - float(a["sig"]) * np.eye(60)
    q = np.asarray(y) @ np.asarray(a["P"]) - float(a["r"]) * np.asarray(c)
    cost = lambda u: 0.5 * ((u @ A) * u).sum(-1) + (q * u).sum(-1)      # noqa: E731
    u, best = np.asarray(P.solve_law(env, a, y, c)), np.asarray(P.solve_law(env, a, y, c, 2000))
    clipped = np.asarray(jnp.clip(P.solve_law(env, a, y, c, 0), lo, hi))
    assert (u >= np.asarray(lo) - 1e-6).all() and (u <= np.asarray(hi) + 1e-6).all()
    gap, gap0 = cost(u) - cost(best), cost(clipped) - cost(best)
    assert gap.mean() < 0.02 * gap0.mean() and gap.min() > -1e-3 * abs(cost(best)).max()


# Released versions must keep their trajectories.  One line per version; `python tests/test_adaptive_optics.py ID` prints one.
# Numbers over 40 frames of a fixed key: mean square of the observation, return, mean Strehl ratio, last wavefront variance, squared norm of the last command.
RELEASED = {
    "adaptive-optics-v1": [0.0598899, -318.065, 0.0104036, 1.70006, 0.650985],
    "adaptive-optics-twin-v1": [0.0763646, -352.853, 0.00899758, 2.2107, 0.650985],
    "adaptive-optics-modal14-v1": [0.0144795, -219.011, 0.0330288, 0.701851, 0.0287354],
    "adaptive-optics-modal14-twin-v1": [0.0172033, -272.663, 0.0128542, 1.0086, 0.0287354],
}


# The part of a version that lives in env.estimator() and in the predictive controller built on it: 60 frames closed by `twin_mpc`, two episodes, past the
# first fit of the atmosphere at frame 50.  Numbers: return, squared norm of the last command, mean square of the belief's wavefront modes, sums of the
# absolute parameter estimates, of the wavefront variances and of the parameter standard deviations.
# At full matrix precision (see _belief_trace).
RELEASED_BELIEF = {
    "adaptive-optics-v1": [-38.7529, 9.81665, 0.00533665, 41.3192, 0.0364434, 18.6879],
    "adaptive-optics-twin-v1": [-47.8278, 11.2477, 0.00971352, 51.0085, 0.0519113, 18.6888],
    "adaptive-optics-modal14-v1": [-85.4863, 0.400922, 0.0202908, 23.6473, 0.0258891, 22.0648],
    "adaptive-optics-modal14-twin-v1": [-117.955, 0.460277, 0.0355994, 23.194, 0.0256646, 22.0748],
}


def _belief_trace(name):
    """At full matrix precision, so that every device gives the same numbers: in a batch on a GPU the covariances inside the estimator's `gain` otherwise use
    JAX's faster 32-bit product, and the sum of the wavefront variances came out up to 1.3 % too small (returns moved by less than 0.01 %)."""
    with jax.default_matmul_precision("highest"):
        return _trace_of_belief(name)


def _trace_of_belief(name):
    env = core.make(name)
    from physical_gym.envs.adaptive_optics import policies as P
    p, k = env.default_params(), jax.random.split(jax.random.PRNGKey(11), 3)
    pol, est = P.baselines(env)["twin_mpc"], env.estimator()
    s, o = jax.vmap(env.reset, (0, None))(jax.random.split(k[0], 2), p)
    b = jax.tree.map(lambda x: jnp.broadcast_to(x, (2,) + jnp.shape(x)), est.init(None, None))

    def step(c, q):
        s, o, m, b = c
        b, _ = jax.vmap(lambda x, y: est.update(x, y, None, None))(b, o)
        a, m = pol.apply(None, m, o, jnp.zeros(2, bool), q)
        s, o, r, _, _ = jax.vmap(env.step, (0, 0, 0, None))(s, a, jax.random.split(q, 2), p)
        return (s, o, m, b), r
    (s, o, m, b), r = jax.lax.scan(step, (s, o, pol.init_carry(2), b), jax.random.split(k[1], 60))
    z, n = jax.vmap(est.summary)(b), 2 * est.model.k
    return [float(x) for x in (r.sum(), (s.cmd ** 2).sum(), (z["mean"][:, :n] ** 2).mean(), jnp.abs(z["mean"][:, n:]).sum(), (z["std"][:, :n] ** 2).sum(), z["std"][:, n:].sum())]


@pytest.mark.parametrize("name", sorted(RELEASED_BELIEF))
def test_released_version_keeps_its_belief(name):
    np.testing.assert_allclose(_belief_trace(name), RELEASED_BELIEF[name], rtol=5e-3)


def test_belief_fields_carry_their_warnings():
    for name in ("adaptive-optics-v1", "adaptive-optics-modal14-v1"):
        d = {f.name: f.description for f in core.make(name).estimator().fields}
        assert all(d.values()) and "UNRELIABLE" in d["read_noise"]
        assert all(("NOT ESTIMATED" in d[q]) == ("modal14" in name) for q in ("r0", "wind_x", "wind_y", "wind_speed", "read_noise"))


def _trace(name):
    env = core.make(name)
    p, k = env.default_params(), jax.random.split(jax.random.PRNGKey(7), 3)
    s, o0 = env.reset(k[0], p)

    def step(s, q):
        s, o, r, _, i = env.step(s, 0.1 * jax.random.normal(q[0], (env.act_dim,)), q[1], p)
        return s, ((o ** 2).mean(), r, i["metrics"]["strehl"])
    s, (o, r, st) = jax.lax.scan(step, s, (jax.random.split(k[1], 40), jax.random.split(k[2], 40)))
    return [float(x) for x in (jnp.append(o, (o0 ** 2).mean()).mean(), r.sum(), st.mean(), s.var_um2, (s.cmd ** 2).sum())]


@pytest.mark.parametrize("name", sorted(RELEASED))
def test_released_version_keeps_its_trajectory(name):
    import inspect

    spec, env = core.registered()[name], core.make(name)
    options = {q for q in inspect.signature(type(env).__init__).parameters if q not in ("self", "screens")}
    assert options <= set(spec.kwargs), f"written-out arguments missing: {options - set(spec.kwargs)}"
    np.testing.assert_allclose(_trace(name), RELEASED[name], rtol=1e-3)


if __name__ == "__main__":
    import sys
    for n in sys.argv[1:]:
        for t in (_trace, _belief_trace):
            print(t.__name__, f'"{n}": {[float("%.6g" % x) for x in t(n)]},', flush=True)

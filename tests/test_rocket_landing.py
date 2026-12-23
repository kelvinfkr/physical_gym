# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""rocket-landing-v1 and its twin: contract, physics, isolation of hidden quantities, gradients, released numbers.  RUN_SLOW=1 adds the long compilations."""
import math
import os

import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym import assim, core
from physical_gym.core.env import check_finite
from physical_gym.envs.rocket_landing import atmosphere, estimator, learner_action, learner_view, mpc, policies
from physical_gym.envs.rocket_landing import jax_core as jc
from physical_gym.envs.rocket_landing.params import default_params
from physical_gym.mbrl.plant import ContinuousAction

PLANT, TWIN = "rocket-landing-v1", "rocket-landing-twin-v2"
KEY = jax.random.PRNGKey(3)
_x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
SLOW = pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="set RUN_SLOW=1")


@pytest.fixture(scope="module")
def envs():
    return {"plant": core.make(PLANT), "twin": core.make(TWIN)}


def _steps(env, prm, state, acts, key):
    def body(s, x):
        a, k = x
        s, o, r, d, i = env.step(s, a, k, prm)
        return s, (o, r, d, i)
    return jax.lax.scan(body, state, (acts, jax.random.split(key, acts.shape[0])))


def _fly(env, policy, seeds, steps):
    """Whole episodes under a policy: return, landed, length and final position."""
    prm, n = env.default_params(), len(seeds)
    ks = jax.vmap(jax.random.split)(jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds)))

    def go():
        s, o = jax.vmap(env.reset, (0, None))(ks[:, 0], prm)

        def body(c, t):
            s, o, m, dn, tot, ok, length = c
            a, m = policy.apply(None, m, o, dn, jax.random.fold_in(jax.random.PRNGKey(5), t))
            s1, o1, r, d, i = jax.vmap(env.step, (0, 0, 0, None))(s, a, jax.vmap(lambda k: jax.random.fold_in(k, t))(ks[:, 1]), prm)
            s1, o1 = jax.tree.map(lambda x, y: jnp.where(dn.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), (s, o), (s1, o1))
            return (s1, o1, m, dn | d, tot + jnp.where(dn, 0.0, r), ok | (i["success"] & ~dn), length + ~dn), None
        (s, _, _, dn, tot, ok, length), _ = jax.lax.scan(body, (s, o, policy.init_carry(n), jnp.zeros(n, bool), jnp.zeros(n), jnp.zeros(n, bool), jnp.zeros(n, jnp.int32)), jnp.arange(steps))
        return dn, tot, ok, length, s.y[:, :3]
    return [np.asarray(x) for x in jax.jit(go)()]


def _case(i):
    """A state, controls, wind and hidden multipliers without symmetry; engine off for even i, on for odd i."""
    s = np.sin(np.arange(1, 60) * (1.7 + i))
    y = np.zeros(30)
    y[:3], y[3:6] = [300 * s[0], 300 * s[1], (30000.0, 6000.0, 800.0)[i]], [60 * s[2], 60 * s[3], -(1000.0, 500.0, 120.0)[i]]
    q = np.array([1.0, *(0.15 * s[4:7])])
    y[6:10], y[10:13] = q / np.linalg.norm(q), 0.05 * s[7:10]
    y[13:15], y[15:23] = (7000 + 2000 * s[10], 3000 + 800 * s[11]), 0.2 * s[12:20]
    y[23], y[24:26], y[26:30] = (i % 2) * 0.7, 0.03 * s[20:22], 0.1 * s[22:26]
    ctrl = jc.Ctrl(*[jnp.asarray(v, float) for v in ((i % 2) * 0.7, 0.1 * s[26:28], 0.3 * s[28:32], (1.0, 0.0, -1.0), 0.5)])
    hid = jc.Hidden(*[jnp.asarray(float(v)) for v in (1 + 0.05 * s[32], 1 + 0.05 * s[33], 1 + 0.01 * s[34], 0.03 * s[35])])
    return y, ctrl, jnp.asarray(10 * s[36:38]), hid


# change of 30 states over 0.02 s, computed by a second implementation of the same equations (NumPy, by the same author)
SECOND_IMPLEMENTATION = [
    [-1.109281382353, 0.5940388048257, -20.00041454901, 0.1694935162466, 0.1103172119617, -0.04142050420251, -6.894762851217e-05, 0.0004675582662837,
     0.0002389375901053, -0.0004077152798177, -0.005098230880808, 0.004801331747236, -0.0005896467483156, 0, 0, -0.0002824185769409,
     0.001850221350355, -0.1716021470854, -0.1666718381019, 0.002117417778384, 0.001175456248659, -0.09764763735502, -0.09422028678251, 0,
     0.006981317007977, -0.006981317007977, -0.02094395102393, 0.02094395102393, 0.02094395102393, -0.02094395102393],
    [1.162469768723, -1.156000184823, -9.984437058524, -0.1396265735793, 2.100886631377, 1.552909009118, -8.157925405761e-06, -0.0002204561973723,
     -0.0004264504562602, 0.000560972218478, -0.07385206400986, 0.003213016790475, 0.02751942539242, -2.946903349467, -1.248687859943, 0.0007443502266492,
     -0.02815600846214, -0.05963293879564, -2.514818943909, 0.001876737320961, -0.01554058703363, -0.1553441758802, -1.322126299221, 0,
     -0.006981317007977, 0.003246744666777, 0.02094395102393, -0.02094395102393, 0.02094395102393, -0.02094395102393],
    [-1.189586676229, 0.9425468960376, -2.400859662202, 0.386674420715, -0.3349176008373, -0.08607183238476, 2.767103338341e-05, -0.0004588917150332,
     0.0004653867706684, -0.00035583090987, 0.01354771767643, 0.01053325024761, 0.0006645729018982, 0, 0, -0.006645359912897,
     0.006103062021277, -0.3168642805379, 0.4208748752168, 0.002036087823239, -0.001650154810764, -0.1666615962293, 0.2287672033216, 0,
     -0.006981317007977, 0.004416128075719, 0.02094395102393, -0.02094395102393, 0.02094395102393, -0.02094395102393],
]

# whole flights of the released version, seeds 700000 to 700003: return, landed, length
RELEASED = {
    "rule": {"return": [-18.181, -6.7293, -18.3012, -6.8258], "landed": [False, True, False, True], "length": [644, 676, 639, 677]},
    "rule_over_cap": {"return": [-7.1939, -16.9227, -8.0861, -6.7216], "landed": [True, False, True, True], "length": [653, 693, 647, 684]},
}


# ---- physics
@pytest.mark.parametrize("i", [0, 1, 2])
def test_one_step_agrees_with_a_second_implementation(i):
    with _x64(True):
        y, u, w, h = _case(i)
        got = np.asarray(jax.jit(lambda y: jc.rk4_step(jc.PLANT, default_params().veh, h, y, u, w, 0.02))(jnp.asarray(y)))
    np.testing.assert_allclose(got, y + np.array(SECOND_IMPLEMENTATION[i]), rtol=1e-12, atol=1e-10)


def test_free_fall_in_a_vacuum_keeps_energy_and_momentum():
    """Air density multiplied by zero: nothing acts but gravity."""
    with _x64(True):
        p, r = default_params(), atmosphere.R_EARTH
        y0 = np.zeros(30)
        y0[2], y0[3:6], y0[6], y0[13], y0[14] = 40000.0, (30.0, -20.0, -50.0), 1.0, 9000.0, 3800.0
        u, hid = jc.zero_ctrl(jnp.float64), jc.Hidden(*[jnp.asarray(x) for x in (1.0, 1.0, 1.0, -1.0)])
        step = lambda y, _: (jc.rk4_step(jc.PLANT, p.veh, hid, y, u, jnp.zeros(2), 0.02), None)
        y = np.asarray(jax.jit(lambda y: jax.lax.scan(step, y, None, 500)[0])(jnp.asarray(y0)))
    energy = lambda y: 0.5 * y[3:6] @ y[3:6] + jc.G0 * r * y[2] / (r + y[2])
    assert energy(y) == pytest.approx(energy(y0), rel=1e-12)
    np.testing.assert_allclose(y[[0, 1, 3, 4]], [300.0, -200.0, 30.0, -20.0], rtol=1e-12)
    np.testing.assert_allclose(y[6:15], y0[6:15], atol=1e-12)


def test_atmosphere_is_the_standard_one():
    """Tabulated values of the U.S. Standard Atmosphere 1976 at geometric altitude."""
    for z, t, p, rho in ((0.0, 288.15, 101325.0, 1.2250), (11000.0, 216.774, 22699.9, 0.364801), (20000.0, 216.65, 5529.3, 0.0889097), (30000.0, 226.509, 1197.0, 0.0184101)):
        got = [float(v) for v in atmosphere.isa(z)[:3]]
        np.testing.assert_allclose(got, [t, p, rho], rtol=1e-3)


def test_deck_roll_follows_the_slope_of_the_wave_around_the_deck():
    plat = default_params().plat
    w = jnp.array([0.02])                                   # long wave: the barge follows it, no lag, positive width factor
    sea = jc.sea_from_components(plat, w, jnp.array([1.0]), jnp.array([math.pi / 2]))
    k, far = float(w[0]) ** 2 / jc.G0, plat.length          # x beyond the deck: open sea
    m = jc.barge_motion(sea, 0.0)
    up, dn = (float(jc.surface(plat, sea, m, far, y, 0.0)[0]) for y in (2000.0, -2000.0))
    assert abs(up - dn) > 1e-3 * k and np.sign(up - dn) == np.sign(float(m[2]))


def test_smooth_ignition_is_continuous_at_the_edge_of_a_substep():
    p = default_params()
    y = np.zeros(30)
    y[2], y[5], y[6], y[13], y[14] = 5000.0, -300.0, 1.0, 4000.0, 1700.0
    u = jc.zero_ctrl(jnp.float32)._replace(throttle=jnp.float32(0.78))
    hid = jc.Hidden(*[jnp.float32(x) for x in (1.0, 1.0, 1.0, 0.0)])

    def fly(t_on):
        return jc.fly_interval_smooth(jc.TWIN, p.veh, p.plat, hid, jnp.float32(5.0), lambda h: jnp.zeros(2), None, jnp.asarray(y, jnp.float32),
                                      jnp.zeros(2), jnp.float32(0.0), u, 0.1, jnp.zeros((1, 2)), jnp.float32(t_on))[0]
    never, edge, half, full = (np.asarray(fly(t)) for t in (0.1, 0.1 - 1e-5, 0.05, 0.0))
    fuel = lambda a: float(y[13] + y[14] - a[13] - a[14])
    assert abs(fuel(never)) < 1e-2 and abs(fuel(edge)) < 1e-2 and 0.0 < fuel(half) < fuel(full)


def test_single_ignition_below_the_arming_altitude():
    env = core.make(PLANT)
    prm = env.default_params()
    s, _ = jax.jit(env.reset)(KEY, prm)
    step = jax.jit(env.step)
    on = jnp.array([0.0, 0.0, 0.7, 1.0])
    s, o, *_ = step(s, on, KEY, prm)
    assert float(o["engine"]) == 0.0                                          # 40 km: refused
    low = s._replace(y=s.y.at[2].set(5000.0), av=s.av._replace(pos=s.av.pos.at[2].set(5000.0)))
    s1, o, _, _, info = step(low, on, KEY, prm)
    assert float(o["engine"]) == 1.0 and int(info["metrics"]["ignitions"]) == 1
    s2, o, _, _, info = step(s1, on.at[3].set(-1.0), KEY, prm)
    assert float(o["engine"]) == 1.0 and int(info["metrics"]["ignitions"]) == 1   # latched
    direct = jax.jit(core.make(PLANT, action_mode="actuators").step)
    act = jnp.zeros(11).at[0].set(1.0).at[1].set(0.2)
    s1, _, _, _, i1 = direct(low, act, KEY, prm)
    s2, _, _, _, i2 = direct(s1, act.at[0].set(-1.0), KEY, prm)
    s3, o3, _, _, i3 = direct(s2, act, KEY, prm)
    assert bool(i1["violations"]["throttle_limit"]) and float(o3["engine"]) == 0.0 and bool(i3["violations"]["ignition_limit"])


def test_latency_of_the_vehicle(envs):
    """Commands act through lags: full throttle is not reached within one decision, and the propellant falls by what the chamber burnt."""
    env = envs["plant"]
    prm, veh = env.default_params(), env.p.veh
    s, _ = jax.jit(env.reset)(KEY, prm)
    s = s._replace(y=s.y.at[2].set(5000.0).at[3:6].multiply(0.3), av=s.av._replace(pos=s.av.pos.at[2].set(5000.0)))
    s1, (o, _, _, _) = jax.jit(lambda s: _steps(env, prm, s, jnp.tile(jnp.array([0.0, 0.0, 1.0, 1.0]), (12, 1)), KEY))(s)
    pc, burnt = np.asarray(o["chamber_pressure"]), float((s.y[13:15] - s1.y[13:15]).sum())
    assert pc[0] < 0.8 < 0.9 < pc[-1]
    assert 0.7 * veh.mdot_full * 1.2 < burnt < veh.mdot_full * 1.2


# ---- contract
def test_the_twin_has_its_own_version(envs):
    from physical_gym import envs as registration
    from physical_gym.compat import twin_id
    assert registration.twin_name(PLANT) == twin_id(PLANT) == envs["twin"].name == TWIN and registration.plant_name(TWIN) == registration.plant_name(PLANT) == PLANT
    assert "rocket-landing-twin-v1" not in core.registered() and registration.learner_hooks(TWIN) == registration.learner_hooks(PLANT) != registration.LearnerHooks()


def test_plant_and_twin_have_identical_spaces_and_registered_mismatch(envs):
    a, b = envs["plant"], envs["twin"]
    assert a.observation_space().to_dict() == b.observation_space().to_dict()
    assert a.action_space().to_dict() == b.action_space().to_dict()
    assert a.model != b.model and all({"plant", "twin", "source"} <= set(v) for v in a.MISMATCH.values())
    ia, ib = a.sample_instance(KEY), b.sample_instance(KEY)
    assert float(ia.k_ca) != float(ib.k_ca)


@pytest.mark.parametrize("role", ["plant", "twin"])
def test_contract(envs, role):
    env = envs[role]
    prm = env.default_params()
    n = 4
    ks = jax.random.split(KEY, n)
    s, o = jax.jit(jax.vmap(env.reset, (0, None)))(ks, prm)
    acts = jax.vmap(jax.vmap(env.action_space().sample))(jax.random.split(KEY, n * 6).reshape(n, 6, -1))
    run = jax.jit(jax.vmap(lambda s, a, k: _steps(env, prm, s, a, k)))
    s1, (obs, r, d, info) = run(s, acts, ks)
    s2, (obs2, r2, _, _) = run(s, acts, ks)
    assert all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves((s1, obs, r)), jax.tree.leaves((s2, obs2, r2))))      # same keys, same result
    assert check_finite((s1, obs, r, info))
    assert bool(jax.vmap(jax.vmap(env.observation_space().contains))(obs).all()) and bool(jax.vmap(env.observation_space().contains)(o).all())
    np.testing.assert_allclose(np.asarray(r), -np.asarray(sum(info["costs"].values())), atol=1e-6)
    assert info["truncated"].dtype == bool and info["converged"].all() and all(v.dtype == bool for v in info["violations"].values())
    # one episode alone gives the batched result (float32: up to reduction-order round-off)
    one, (oo, ro, _, _) = jax.jit(lambda s, a, k: _steps(env, prm, s, a, k))(jax.tree.map(lambda x: x[1], s), acts[1], ks[1])
    np.testing.assert_allclose(np.asarray(oo["nav_pos"]), np.asarray(obs["nav_pos"][1]), rtol=1e-5, atol=1e-2)
    np.testing.assert_allclose(np.asarray(ro), np.asarray(r[1]), atol=1e-4)


@pytest.mark.parametrize("role", ["plant", pytest.param("twin", marks=SLOW)])
def test_observation_is_unchanged_when_only_the_true_state_is_replaced(envs, role):
    """Instrument readings held fixed, true state and hidden instance replaced: every observation stays the same bit for bit.

    Checked at reset and after each of four steps, 40 km up with the engine off and at 8 km through ignition."""
    env = envs[role]
    prm, measure = env.default_params(), env._measure
    acts = jnp.tile(jnp.array([0.05, -0.03, 0.8, 1.0]), (4, 1))

    def run(st, key, readings):
        """Observations at reset and after each step, and the readings.  `readings` None: the real instruments."""
        log = []

        def pinned(y, t, ctrl, gust, bias, sea, inst, k):
            sens, b = measure(y, t, ctrl, gust, bias, sea, inst, k)
            if readings is not None:
                sens = jax.tree.map(lambda x: x[len(log)], readings)
            log.append(sens)
            return sens, b
        env._measure = pinned
        try:
            s, o = env.reset_to(st.y, st.gust, st.sea, st.inst, key)
            obs = [o]
            for i in range(4):
                s, o, *_ = env.step(s, acts[i], jax.random.fold_in(key, i), prm)
                obs.append(o)
        finally:
            env._measure = measure
        stack = lambda *x: jnp.stack(x)
        return jax.tree.map(stack, *obs), jax.tree.map(stack, *log)

    s0, _ = jax.jit(env.reset)(KEY, prm)
    low = s0._replace(y=s0.y.at[2].set(8000.0).at[3:6].multiply(0.35))
    live, held = jax.jit(lambda s, k: run(s, k, None)), jax.jit(run)
    for st in (s0, low):
        i = st.inst
        other = st._replace(
            y=st.y.at[:6].multiply(0.9).at[10:13].add(0.02).at[13:15].multiply(0.6).at[15:23].add(0.2), gust=st.gust + 8.0, sea=jax.tree.map(lambda x: x * 1.5 + 0.1, st.sea),
            inst=i._replace(k_ca=i.k_ca * 1.3, k_cn=i.k_cn * 0.7, k_thrust=i.k_thrust * 0.9, drho=i.drho + 0.1, m_prop=i.m_prop * 0.6, f_lox=i.f_lox * 0.9, prof=i.prof + 3.0,
                            hs=i.hs * 2, tp=i.tp * 1.5))
        _, readings = live(st, KEY)
        a, b = held(st, KEY, readings)[0], held(other, KEY, readings)[0]
        assert set(a) == set(env.observation_space().spaces) and "truth" not in a
        assert all(np.array_equal(a[k], b[k]) for k in a), [k for k in a if not np.array_equal(a[k], b[k])]
        c = live(other, KEY)[0]      # with live instruments the replacement does show, so the test can fail
        assert not np.array_equal(a["specific_force"], c["specific_force"]) and not np.array_equal(a["nav_pos"], c["nav_pos"])
    assert float(a["burn_time"][-1]) > 0.0


def test_success_flag_and_declared_discount():
    """info["success"] is the registered touchdown verdict: set by a soft contact on the deck, not by a hard one, not in flight."""
    env = core.make(PLANT)
    prm = env.default_params()
    s, _ = jax.jit(env.reset)(KEY, prm)
    step = jax.jit(env.step)
    act = jnp.array([0.0, 0.0, 0.4, -1.0])
    assert 1 / (1 - env.gamma) > 680
    _, _, _, d, info = step(s, act, KEY, prm)
    assert not bool(d) and not bool(info["success"])

    veh = env.p.veh
    y = s.y.at[:6].set(jnp.array([0.0, 0.0, 60.0, 0.0, 0.0, 0.0])).at[6:10].set(jnp.array([1.0, 0.0, 0.0, 0.0])).at[10:13].set(0.0).at[15:30].set(0.0)
    s_r = jc.mass_properties(veh, y[13], y[14], env.model.slosh_rp1)[2]
    y = y.at[2].add(0.02 - jc.lowest_foot(veh, env.p.plat, s.sea, y, s_r, s.t))
    for sink, ok in ((2.0, True), (12.0, False)):
        st = s._replace(y=y.at[5].set(-sink), av=s.av._replace(legs=jnp.ones(()), pos=y[:3], vel=jnp.array([0.0, 0.0, -sink])))
        _, _, r, d, info = step(st, act, KEY, prm)
        assert bool(d) and bool(info["success"]) == ok == bool(info["metrics"]["landed"])
        assert bool(info["costs"]["vehicle_loss"] > 0) != ok


def test_training_potential_telescopes_and_stays_out_of_the_reward():
    """Over any finished episode the discounted shaping terms add up to -Phi(s0), whatever the actions."""
    env = core.make(PLANT)
    prm, g = env.default_params(), env.gamma
    n = 3
    ks = jax.random.split(KEY, n)
    s, o = jax.jit(jax.vmap(env.reset, (0, None)))(ks, prm)
    # start low so that the episode ends within the scan
    y = s.y.at[:, :3].set(jnp.array([20.0, -10.0, 900.0])).at[:, 3:6].set(jnp.array([3.0, 0.0, -150.0]))
    s = s._replace(y=y, av=s.av._replace(pos=y[:, :3], vel=y[:, 3:6]))
    o = jax.vmap(env._obs)(s)
    ones = jnp.array([[0.0, 0.0, 1.0, 1.0], [0.05, 0.0, 0.7, 1.0], [0.0, 0.0, 0.4, -1.0]])

    def body(c, t):
        s, o, dn = c
        s1, o1, r, d, info = jax.vmap(env.step, (0, 0, 0, None))(s, ones, jax.vmap(lambda k: jax.random.fold_in(k, t))(ks), prm)
        f = jax.vmap(env.shaping_reward, (0, 0, 0, None))(o, o1, d, g)
        ok = jnp.abs(r + sum(info["costs"].values())) < 1e-5
        pick = lambda a, b: jnp.where(dn.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)
        return (jax.tree.map(pick, s, s1), jax.tree.map(pick, o, o1), dn | d), (jnp.where(dn, 0.0, f), dn | ok)
    (_, _, dn), (f, ok) = jax.jit(lambda: jax.lax.scan(body, (s, o, jnp.zeros(n, bool)), jnp.arange(300)))()
    phi0 = jax.vmap(env.training_potential)(o)
    assert bool(dn[2]) and bool(ok.all()) and bool((phi0 < 0).all())
    tot = (np.asarray(f, float) * g ** np.arange(300)[:, None]).sum(0)
    np.testing.assert_allclose(tot[np.asarray(dn)], -np.asarray(phi0)[np.asarray(dn)], atol=2e-3)


# ---- reconstruction
@pytest.mark.parametrize("role", ["plant", pytest.param("twin", marks=SLOW)])
def test_reconstruction_depends_on_the_record_only(envs, role):
    env = envs[role]
    assert all(assim.assert_isolated(env, env.default_params(), env.estimator(members=16), num_steps=6).values())


def test_reconstruction_fields_and_truth(envs):
    env, truth = envs["plant"], core.make(PLANT, obs_level="full")
    est = env.estimator(members=16)
    s, o = jax.jit(env.reset)(KEY, env.default_params())
    b, extra = jax.jit(est.start)(KEY, o)
    q, t = est.summary(b), np.asarray(env.belief_truth(s))
    assert q["mean"].shape == q["std"].shape == t.shape == (len(est.fields),) and check_finite((q, extra)) and float(q["std"].min()) > 0
    assert (np.abs(np.asarray(q["mean"]) - t) < 6 * np.asarray(q["std"]) + 1e-6)[:4].all()
    np.testing.assert_allclose(np.asarray(estimator.sounding_wind(o["sounding"], s.y[2])), np.asarray(env._wind_mean(s.inst)(s.y[2])), atol=15.0)
    assert "truth" in truth.observation_space().spaces and "truth" not in env.observation_space().spaces
    with pytest.raises(ValueError):
        env.estimator(env.default_params())


def test_reconstruction_uses_the_draws_of_the_scored_episodes(envs):
    env = assim.make(PLANT, obs="belief", estimator_options={"members": 16})
    est, prm, act, fold = env.est, env.default_params(), jnp.zeros(4), jax.random.fold_in

    @jax.jit
    def both(k0, k1):
        s, o = env.reset(k0, prm)
        s1, o1, *_ = env.step(s, act, k1, prm)
        b, _ = est.start(fold(jax.random.split(k0, 6)[5], 7), o)
        b1, _ = est.advance(b, act, o1, 1, fold(k1, 7))
        return (s.belief.x, s1.belief.x), (b.x, b1.x), est.start(fold(k0, assim.wrapper._FOLD), o)[0].x
    shown, by_hand, other = both(KEY, fold(KEY, 1))
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5), shown, by_hand)
    assert np.abs(np.asarray(other - shown[0]))[:, 0].max() > 1.0


# ---- learners
def test_learner_view_and_action(envs):
    env = envs["plant"]
    _, o = jax.jit(env.reset)(KEY, env.default_params())
    v = learner_view(o)
    assert v.ndim == 1 and v.dtype == jnp.float32 and bool(jnp.isfinite(v).all()) and float(jnp.abs(v).max()) < 10
    b = learner_view(dict(o, belief_mean=jnp.ones(16), belief_std=jnp.ones(16)))
    np.testing.assert_array_equal(np.asarray(b[:v.size]), np.asarray(v))
    assert (v.size, b.size) == (75, 97)
    dec = ContinuousAction(env).decode
    for h, want in ((4500.0 + 1, -1.0), (4500.0 - 1, 1.0)):       # u = 0.5 asks for ignition at 4500 m
        a = dec(learner_action(jnp.array([0.2, -0.2, 0.0, 0.5]), dict(o, height=jnp.float32(h))))
        assert np.sign(float(a[3])) == want and float(a[2]) == pytest.approx(0.7)


# ---- controllers
def test_baselines_are_named_and_plan_from_instruments(envs):
    pols = envs["plant"].baselines()
    assert set(pols) == {"random", "twin_mpc"} | {a + b for a in ("rule", "rule_twin") for b in ("", "_cem", "_over_cap")}


@pytest.mark.parametrize("name", ["rule", pytest.param("rule_over_cap", marks=SLOW)])
def test_released_version_keeps_its_flights(envs, name):
    env = envs["plant"]
    done, total, landed, length, pos = _fly(env, env.baselines()[name], range(700000, 700004), 1000)
    want = RELEASED[name]
    assert done.all() and landed.tolist() == want["landed"]
    np.testing.assert_allclose(length, want["length"], atol=1)
    np.testing.assert_allclose(total, want["return"], atol=0.05)


@SLOW
def test_the_planner_flies(envs):
    """Eight decisions from 5 km, plans included."""
    env = envs["plant"]
    prm, pol = env.default_params(), envs["plant"].baselines()["twin_mpc"]
    s, _ = jax.jit(env.reset)(KEY, prm)
    vel = jnp.array([90.0, 4.0, -380.0])
    s, o = env.reset_to(s.y.at[:3].set(jnp.array([-900.0, -20.0, 5000.0])).at[3:6].set(vel).at[6:10].set(jc.quat_from_axis(-vel / jnp.linalg.norm(vel), jnp.asarray(0.0))), s.gust, s.sea, s.inst, KEY)

    def body(c, k):
        s, o, m = c
        a, m = pol.apply(None, m, jax.tree.map(lambda x: x[None], o), None, k)
        s, o, r, d, _ = env.step(s, a[0], k, prm)
        return (s, o, m), (a[0], r, d)
    _, (a, r, d) = jax.jit(lambda c, ks: jax.lax.scan(body, c, ks))((s, o, pol.init_carry(1)), jax.random.split(KEY, 8))
    assert check_finite((a, r)) and not bool(d.any()) and bool((jnp.abs(a[:, :2]) < math.radians(15.1)).all())


def test_the_rule_of_one_flight_does_not_depend_on_the_other_flights(envs):
    """Tick 402 is no refresh for a coasting vehicle and is one for a burning vehicle."""
    env = envs["plant"]
    prm, pol = env.default_params(), policies.rule_policy()
    _, obs = jax.jit(jax.vmap(env.reset, (0, None)))(jax.random.split(KEY, 2), prm)
    c = pol.init_carry(2)
    _, c = jax.jit(lambda c, o: pol.apply(None, c, o, None, None))(c, obs)
    c = c._replace(tick=jnp.full(2, 402), miss=c.miss + 5.0)
    act = jax.jit(lambda c, o: pol.apply(None, c, o, None, None))
    one = lambda t: jax.tree.map(lambda x: x[:1], t)
    alone = act(one(c), one(obs))
    beside = act(c._replace(lit=jnp.array([False, True])), obs)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(np.asarray(a)[0], np.asarray(b)[0], rtol=1e-6, atol=1e-6), alone, beside)
    assert not np.allclose(beside[1].miss[1], c.miss[1])           # the burning vehicle did refresh


@SLOW
@pytest.mark.parametrize("role", ["plant", "twin"])
def test_action_gradient_matches_finite_differences_in_flight(role):
    """Airborne segments of 1 s, engine off at 12 km and engine on at 1.5 km, float64, no sensor noise."""
    with _x64(True):
        env = core.make(PLANT if role == "plant" else TWIN, obs_level="sensors_ideal")
        prm = env.nominal_params()
        s0, _ = jax.jit(env.reset)(KEY, prm)
        w = jnp.asarray(np.random.default_rng(1).normal(size=30)) / jnp.asarray([10.0] * 6 + [0.01] * 7 + [100.0] * 2 + [0.1] * 15)

        def segment(h, v, lit):
            vel = jnp.array([20.0, 5.0, -v])
            axis = -vel / jnp.linalg.norm(vel)
            y = s0.y.at[2].set(h).at[3:6].set(vel).at[23].set(0.7 * lit).at[6:10].set(jc.quat_from_axis(axis, jnp.asarray(0.0)))
            return s0._replace(y=y, t=jnp.asarray(50.0), sens=s0.sens._replace(pc=jnp.asarray(0.7 * lit), att=y[6:10], gyro=jnp.zeros(3)),
                               av=s0.av._replace(pos=y[:3], vel=vel, lit=jnp.asarray(lit), t_ign=jnp.asarray(40.0), z_cmd=axis))

        def cost(a, s, ignite):
            return _steps(env, prm, s, jnp.broadcast_to(jnp.concatenate([a, ignite[None]]), (10, 4)), KEY)[0].y @ w

        val, grad = jax.jit(cost), jax.jit(jax.grad(cost))
        a = jnp.array([0.002, -0.003, 0.72])                # small offsets: the 5 deg/s command slew limit stays inactive
        for h, v, lit in ((12000.0, 700.0, False), (1500.0, 210.0, True)):
            x = (segment(h, v, lit), jnp.asarray(1.0 if lit else -1.0))
            g = np.asarray(grad(a, *x))
            e = 1e-6
            fd = np.array([float(val(a.at[i].add(e), *x) - val(a.at[i].add(-e), *x)) / (2 * e) for i in range(3)])
            assert np.isfinite(g).all() and np.abs(g[:2]).min() > 0 and (g[2] != 0) == lit
            np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-5 * np.abs(g).max())


@SLOW
def test_smooth_twin_gradient_through_ignition_and_touchdown():
    """Total cost of the last 7.5 km, engine start and contact included: forward-mode derivative against central differences.

    The start lies above the ignition height of the law; lower down the engine is lit at once and that height has no effect."""
    with pytest.raises(ValueError):
        core.make(PLANT, smooth=True)
    with _x64(True):
        pl = mpc.Planner()
        env = pl.env
        env.obs_dtype = jnp.float64
        s0, _ = jax.jit(env.reset)(KEY, pl.prm)
        vel = jnp.array([130.0, 4.0, -540.0])
        zb = -vel / jnp.linalg.norm(vel)
        y = s0.y.at[:3].set(jnp.array([-1580.0, -20.0, 7500.0])).at[3:6].set(vel).at[6:10].set(jc.quat_from_axis(zb, jnp.asarray(0.0))).at[10:13].set(0.0)
        st = pl.finish(s0._replace(y=y, t=jnp.asarray(35.0), gust=jnp.zeros(2), av=s0.av._replace(pos=y[:3], vel=vel, z_cmd=zb, height=y[2] - 19.0)))
        est = policies.rule_init(jnp.float64).est
        m_end = jnp.asarray(env.p.veh.m_dry + 6000.0)

        @jax.jit
        def value(th):
            c, td, prop, n = pl.rollout(th, st, est, m_end)
            return c, td, n

        rng = np.random.default_rng(0)
        th = jnp.asarray(0.2 * rng.normal(size=mpc.DIM))
        names = {"ignition height": 2 * mpc.NK + 3, "braking throttle": 2 * mpc.NK, "aim point east": 2 * mpc.NK + 4, "tilt at 3 km": 2 * 7}
        dirs = np.eye(mpc.DIM)[list(names.values())]
        g = np.asarray(jax.jit(jax.vmap(lambda v: jax.jvp(lambda t: value(t)[0], (th,), (v,))[1]))(jnp.asarray(dirs)))
        e = 1e-5
        fd = np.array([float(value(th + e * v)[0] - value(th - e * v)[0]) / (2 * e) for v in dirs])
        a = mpc.law(env.p.veh, th, mpc.make_ctx(env.p.veh, th, est, m_end, pl.cfg.u_max), env._instruments(st), pl.cfg.tilt_max)
        assert float(a[3]) < 0 and int(value(th)[2]) < 700 and np.abs(fd).min() > 1e-4
        np.testing.assert_allclose(g, fd, rtol=0.02, atol=1e-3, err_msg=str(list(names)))

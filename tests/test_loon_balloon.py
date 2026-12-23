# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""loon-balloon-v2 and its twin: vehicle physics, winds, what the observation gives away, reconstruction, gradients, controllers, reference flights."""
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym as pg
from physical_gym.core import make, rollout
from physical_gym.envs import loon_balloon as L
from physical_gym.envs.loon_balloon import balloon as B, env as E, estimator as Es, planner as M, policies as P, seeker as K, solar, windgen as G
from physical_gym.envs.loon_balloon.grid import GZ
from physical_gym.envs.loon_balloon.params import M_AIR, R, Vehicle
from physical_gym.envs.loon_balloon.params import G as GRAVITY

slow = pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="slow: set RUN_SLOW=1")
PLANT, TWIN = "loon-balloon-v2", "loon-balloon-twin-v2"
KEY = jax.random.PRNGKey(0)
KEYS = jax.random.split(KEY, 32)
REFERENCE = Path(__file__).parent / "data" / "loon_balloon_reference.json"


@pytest.fixture(scope="module")
def envs():
    return {(n, o): make(n, obs_level=o) for n in (PLANT, TWIN) for o in ("sensors", "belief")}


@pytest.fixture
def double():
    was = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", was)


def f64(tree):
    return jax.tree.map(lambda v: jnp.asarray(v, jnp.float64) if jnp.issubdtype(jnp.asarray(v).dtype, jnp.floating) else v, tree)


def close(a, b, rtol=2e-4, atol=2e-3):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=rtol, atol=atol)


def equal(a, b):
    return all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


def one(policy, obs, key=KEY):
    """Action of a memoryless controller for one observation."""
    return policy.apply(None, (), jax.tree.map(lambda v: v[None], obs), jnp.ones(1, bool), key)[0][0]


# ---- vehicle -----------------------------------------------------------------------------------------------------
def start(veh, p=8000.0, el=-20.0):
    lnp = jnp.log(p)
    tg = B.gas_temperature_eq(lnp, B.t_ambient(lnp, B.T_TROPICS), el, 230.0, veh)
    return f64(B.State(B.n_air_at(lnp, tg, B.T_TROPICS, veh), tg, 2000.0, lnp, 0.0, 0.0))


def climb(acts, veh, el=-20.0):
    """Pressure [Pa] after every step of 180 s under a sequence of commands, safety layers off."""
    f = lambda s, a: (lambda r: (r[0], jnp.exp(r[0].lnp)))(B.step_vertical(s, a, el, 230.0, B.T_TROPICS, veh, 180.0, guard=False))
    return jax.lax.scan(f, start(veh, el=el), acts)[1]


def test_ballonet_content_and_equilibrium_are_inverse(double):
    s = start(Vehicle())
    x = B.equilibrium_lnp(s.lnp + 0.05, s.n_air, s.t_gas, B.T_TROPICS, Vehicle(), iters=6)
    assert abs(float(x - s.lnp)) < 2e-7


def test_pumping_sinks_and_venting_rises(double):
    assert climb(-jnp.ones(20), Vehicle())[-1] > 8300.0 and climb(jnp.ones(20), Vehicle())[-1] < 7700.0


def test_equilibrium_step_agrees_with_explicit_ascent_at_terminal_speed(double):
    """1 s integration of the ascent at terminal speed, with the same ballonet and heat laws."""
    veh, acts = Vehicle(), np.r_[-np.ones(10), np.zeros(5), np.ones(10)]
    s = start(veh)

    def second(c, a):
        n, tg, lnp = c
        p, ta = jnp.exp(lnp), B.t_ambient(lnp, B.T_TROPICS)
        v, dp = B.volume(p, veh.n_he + n, tg, veh)
        pump, _, valve = B.acs_flow(p, dp, tg, veh)
        rho = p * M_AIR / (R * ta)
        net = rho * v - B.mass(n, veh)
        w = jnp.sign(net) * jnp.sqrt(2 * jnp.abs(net) * GRAVITY / (rho * veh.cod * v ** (2 / 3)))
        q = B.heat(tg, v, p, ta, -20.0, 230.0, veh) / B.heat_capacity(n, veh)
        c = n + (jnp.maximum(-a, 0) * pump - jnp.maximum(a, 0) * valve) / M_AIR, tg + q, lnp - w * M_AIR * GRAVITY / (R * ta)
        return c, jnp.exp(c[2])
    p = jax.lax.scan(second, (s.n_air, s.t_gas, s.lnp), jnp.repeat(jnp.asarray(acts), 180))[1][179::180]
    assert float(jnp.abs(p - climb(jnp.asarray(acts), veh)).max()) < 60.0            # Pa, on excursions of about 1 kPa


def test_pressure_gradient_matches_differences(double):
    a = jnp.concatenate([-0.7 * jnp.ones(10), 0.4 * jnp.ones(10)])
    f = lambda a: climb(a, Vehicle())[-1]
    g, h = jax.grad(f)(a), 1e-4
    for i in (0, 9, 12, 19):
        fd = (f(a.at[i].add(h)) - f(a.at[i].add(-h))) / (2 * h)
        assert abs(float(g[i] - fd)) < 2e-4 * abs(float(fd)) + 1e-6


def test_sun_stands_where_the_almanac_says(double):
    """Equator, Greenwich, 21 December 2020, 12:00 UTC: declination -23.44 deg."""
    day = float((np.datetime64("2020-12-21") - np.datetime64("1970-01-01")).astype(int))
    assert abs(float(solar.elevation(0.0, 0.0, (day, 43200.0))) - 66.56) < 0.1


# ---- environment -------------------------------------------------------------------------------------------------
def test_reward_is_service_minus_pumping_and_flights_end_after_48_hours(envs):
    env = envs[PLANT, "belief"]
    p = env.default_params()
    tr = jax.jit(lambda k: rollout(env, p, env.baselines()["random"], k, 97, 4)[0])(KEY)
    assert bool(jax.vmap(jax.vmap(env.observation_space(p).contains))(tr.obs).all())
    cost = tr.info["costs"]
    np.testing.assert_allclose(tr.reward, 1.0 - cost["lost_service"] - cost["pump"], atol=1e-6)
    assert bool(tr.done[95].all()) and bool((tr.info["truncated"][95] | tr.info["lost"][95]).all())
    assert set(tr.info["violations"]) == {"burst", "battery_empty", "zero_pressure", "altitude_band"}


def test_errors_of_the_balloons_have_the_stated_spread(envs):
    plant, twin = (jax.vmap(envs[n, "sensors"].sample_params)(jax.random.split(KEY, 4000)).veh.std(0) for n in (PLANT, TWIN))
    np.testing.assert_allclose(plant, [0.10, 0.10, 0.01, 0.20], rtol=0.06)
    np.testing.assert_allclose(twin, Es.PRIOR[:4], rtol=0.06)
    assert all({"plant", "twin", "source"} <= set(v) for v in pg.mismatch(PLANT).values())


def test_a_smoothed_reward_is_marked():
    assert make(PLANT, smooth_edge_km=10).changes_reward and not make(PLANT).changes_reward


def test_learner_view_is_a_vector_of_bounded_numbers(envs):
    for obs in ("sensors", "belief"):
        env = envs[PLANT, obs]
        v = L.learner_view(jax.jit(env.reset)(KEY, env.default_params())[1])
        assert v.shape == (170,) and v.dtype == jnp.float32 and float(jnp.abs(v).max()) <= 20.0


def test_training_potential_needs_the_position_only(envs):
    env = envs[PLANT, "sensors"]
    s, o = jax.jit(env.reset)(KEY, env.default_params())
    assert float(env.training_potential_obs(o)) == pytest.approx(float(env.training_potential(s)), abs=1e-6)


# ---- winds -------------------------------------------------------------------------------------------------------
def test_unresolved_wind_has_the_stated_covariance():
    x = jnp.array([[0.0, 0.0, 9.1, 0.0], [150.0, 80.0, 9.15, 2.0]])
    f = lambda k: jax.vmap(lambda q: G._eval(G.draw(k, "plant").fine, q))(x)
    w = np.array(jax.jit(jax.vmap(f))(jax.random.split(KEY, 6000)))
    s2, length = np.square(G.NOISE["sig"]), G.NOISE["L"]
    c = (s2 * np.exp(-np.sqrt((((np.array(x[0] - x[1])) / length) ** 2).sum(-1)))[:, None]).sum(0)
    np.testing.assert_allclose(w.var(0), np.tile(s2.sum(0), (2, 1)), rtol=0.08)
    np.testing.assert_allclose((w[:, 0] * w[:, 1]).mean(0), c, atol=0.08 * s2.sum(0).max())
    assert abs((w[:, 0, 0] * w[:, 0, 1]).mean()) < 0.5


def test_real_winds_are_returned_at_the_grid_points_and_forecasts_when_issued():
    env = make(PLANT, wind="reanalysis")
    d = env.real
    assert len(d.day) == 8
    for i in (0, 7):
        x = jnp.array([(9 - 6) * 2.0 * 111.195 * np.cos(np.radians(d.lat[i])), (6 - 2) * 2.0 * 111.195, G.LNP[3], 3.0 * 17])
        close(G.reanalysis(d, i, x), d.era[:, 19 * i + 17, 3, 2, 9], 0.02, 0.02)
    early, late = (np.array(G.cycle_mean(d, 0, jnp.array([0.0, 0.0, 9.2, 42.0]), now)) for now in (29.0, 31.0))
    assert not np.allclose(early, late)                                              # the second forecast is unknown before it is issued


def test_real_boxes_know_the_temperature_forecast_of_the_launch_day_only():
    table = np.load(G.DATA / "real_temperature.npz")["by_cycle"]                     # [box, day of issue, level]
    env = make(PLANT, wind="reanalysis")
    o = jax.jit(jax.vmap(lambda k: env.reset(k, env.default_params())[1]))(KEYS)
    gap = np.abs(np.asarray(o["forecast_temperature"])[:, None] - table[None, :, 0]).max(-1).min(-1)
    assert gap.max() < 1e-3 and np.abs(table[:, 0] - table[:, 1]).max() > 0.1


# ---- what the policy can know ------------------------------------------------------------------------------------
@pytest.mark.parametrize("wind", ("synthetic", "reanalysis"))
@pytest.mark.parametrize("obs", ("sensors", "belief"))
def test_observation_is_the_same_bit_by_bit_when_only_the_truth_changes(obs, wind):
    """Keep every reading, replace the true wind and the true balloon, observe again, after a reset and after a step.

    One compiled program sees both cases: two programs may round differently in the last bit, which says nothing about a leak."""
    env = make(PLANT, obs_level=obs, wind=wind)
    p, other, real = env.default_params(), G.draw(jax.random.PRNGKey(99), "plant").fine, env.real

    @jax.jit
    def look(k, hidden):
        pick = lambda new, old: jax.tree.map(lambda x, y: jnp.where(hidden, x, y), new, old)
        env.real = real
        s0 = env.reset(k, p)[0]
        s1 = env.step(s0, jnp.array([0.4]), k, p)[0]
        if real is not None:                                                         # another true wind, the same published forecast
            env.real = real._replace(era=pick(real.era[:, ::-1] + 7.0, real.era))
        out = []
        for s in (s0, s1):
            b = s.b._replace(n_air=pick(1.1 * s.b.n_air, s.b.n_air))
            s = s._replace(field=s.field._replace(fine=pick(other, s.field.fine)), veh=pick(s.veh + 0.3, s.veh), dT=pick(s.dT + 5.0, s.dT), b=b)
            out.append((env.observe(s, p, k), env.truth(s, s.b.x, s.b.y, s.b.lnp, 9.0)))
        return out
    a, b = look(KEY, False), look(KEY, True)
    env.real = real
    for (x, u), (y, v) in zip(a, b):
        assert equal(x, y) and float(jnp.abs(u - v).max()) > 0.1


@pytest.mark.parametrize("obs", ("sensors", "belief"))
def test_first_target_says_no_more_than_the_pressure_reading(envs, obs):
    env = envs[PLANT, obs]
    s, o = jax.jit(jax.vmap(lambda k: env.reset(k, env.default_params())))(KEYS)
    seen, read = jnp.exp(M.target_lnp(o["target"])), 100.0 * o["pressure"]
    assert float(jnp.abs(read - jnp.exp(s.b.lnp)).max()) > 10.0 and float(jnp.abs(seen - read).max()) < 0.5


def test_reconstruction_is_a_function_of_readings_and_commands(envs):
    """The flight computer replayed outside the environment on the recorded readings and commands gives the "belief" observation."""
    a, b = envs[PLANT, "sensors"], envs[PLANT, "belief"]
    p, act, ks = a.default_params(), jax.random.uniform(KEY, (6, 1), minval=-1, maxval=1), jax.random.split(KEY, 6)

    def fly(env):
        s, o = env.reset(KEY, p)
        return o, jax.lax.scan(lambda s, x: env.step(s, x[0], x[1], p)[:2], s, (act, ks))[1]
    (a0, oa), (b0, ob) = jax.jit(lambda: fly(a))(), jax.jit(lambda: fly(b))()
    est = a.estimator()
    key = lambda t: jax.random.split(jax.random.fold_in(jax.random.PRNGKey(7), t))
    c = jax.jit(lambda o: est.update(est.init(key(0)[0]), o, key(0)[1])[0])(a0)
    close(est.entries(c), {k: b0[k] for k in est.entries(c)}, 1e-3, 2e-2)
    then = jax.jit(lambda c, u, o, t: est.update(est.predict(c, u, None, key(t)[0]), o, key(t)[1])[0])
    for t in range(6):
        c = then(c, act[t], jax.tree.map(lambda v: v[t], oa), t + 1)
        close(est.entries(c), {k: ob[k][t] for k in est.entries(c)}, 1e-3, 2e-2)
    assert float(ob["column_uncertainty"][-1].min()) < 0.5


# ---- gradients and controllers -----------------------------------------------------------------------------------
@slow
@pytest.mark.parametrize("role", ("plant", "twin"))
def test_gradient_of_a_short_flight_matches_differences(double, role):
    """Through ballonet, heat, equilibrium, wind and the smoothed reward, in double precision (the scored reward jumps at 50 km)."""
    env = L.make_env(role, smooth_edge_km=6.0)
    p = f64(env.default_params())
    s0 = f64(env.reset(KEY, p)[0])

    @jax.jit
    def ret(a):
        def body(s, u):
            s, _, r, _, _ = env.step(s, u[None], KEY, p)
            return f64(s), r
        return jax.lax.scan(body, s0, a)[1].sum()
    a, d, h = jnp.array([0.2, -0.3, 0.1, 0.5]), jnp.array([1.0, -0.5, 0.7, 0.2]), 1e-5
    g, fd = jax.jit(jax.grad(ret))(a), float((ret(a + h * d) - ret(a - h * d)) / (2 * h))
    assert abs(fd) > 1e-6 and abs(float(g @ d) - fd) < 1e-4 * abs(fd)


def test_planner_and_twin_drift_alike_in_a_sheared_wind():
    """One twin step of a rising balloon in a wind that depends on altitude only: the path of the planner is the path of the twin."""
    env = make(TWIN)
    p, z0 = env.default_params(), jnp.log(11000.0)
    s = jax.jit(env.reset)(KEYS[0], p)[0]
    b = s.b._replace(lnp=z0, x=jnp.float32(0.0), y=jnp.float32(0.0))
    s = s._replace(b=b._replace(n_air=B.n_air_at(z0, b.t_gas, s.tprof + s.dT, Es.vehicle(s.veh))))
    shear = lambda z: jnp.stack([60.0 * (z - z0), 0.0 * z])
    env.truth = lambda s, x, y, z, h: shear(z)
    up = jnp.array([1.0])
    x = float(env.step(s, up, KEYS[1], p)[0].b.x)
    site, plan = Es.Site(*s.station, s.day, s.tprof + s.dT), jnp.full(M.NK, M.target_lnp(up[0]))
    z = M.rollout_vertical(plan, s.b, site, E.START_H, Es.vehicle(s.veh), env.sub_s, s.b.x, s.b.y)[0][:env.n_sub]
    assert abs(x) > 1.0 and abs(float((shear(z)[0] * env.sub_s / 1000.0).sum()) - x) < 0.05 * abs(x)


def test_rule_flies_to_the_altitude_that_carries_it_home(envs):
    """A wind that blows towards the station at one level only; the rule reads no vehicle estimate."""
    env = envs[PLANT, "belief"]
    o = jax.jit(env.reset)(KEY, env.default_params())[1]
    w = jnp.zeros_like(o["column_wind"]).at[..., 0].set(8.0).at[:, 7, 0].set(-8.0)
    o = {**o, "position": jnp.array([120.0, 0.0]), "column_wind": w, "column_gradient": 0.0 * o["column_gradient"], "pressure": jnp.exp(GZ[7]) / 100.0}
    a = one(P.stay_plan("belief"), o)
    assert abs(float(M.target_lnp(a)[0]) - float(GZ[7])) < 0.06 and equal(a, one(P.stay_plan("belief"), {**o, "vehicle": o["vehicle"] + 1.0}))


def test_station_seeker_goes_to_the_level_with_the_best_score(envs):
    env = envs[PLANT, "belief"]
    o = jax.jit(env.reset)(KEY, env.default_params())[1]
    w, z, p = o["column_wind"][0], jnp.log(K.LEVELS), 100.0 * o["pressure"]
    best = K.best_level(K.SeekerParams(), *o["position"], p, *(jnp.interp(z, GZ, v) for v in (w[:, 0], w[:, 1], o["column_uncertainty"][0])))
    a = one(P.station_seeker(**K.SeekerParams()._asdict()), o)
    assert abs(float(jnp.exp(M.target_lnp(a)[0])) - float(jnp.clip(best, 5200.0, 13800.0))) < 1.0


def test_names_of_the_controllers_and_the_memory_of_the_rule(envs):
    env = envs[PLANT, "sensors"]
    names = {"random", "idle", "rule", "rule_over_cap", "rule_forecast_only", "station_seeker", "twin_mpc"}
    assert set(pg.baselines(PLANT)) == names == set(envs[PLANT, "belief"].baselines()) | {"rule_forecast_only"}
    memory = jax.tree.map(lambda v: v[0], env.baselines()["rule"].init_carry(1))
    after = L.controller_executed(memory, jnp.array([0.7]))
    assert float(after[1][0]) == pytest.approx(0.7) and equal(after[0], memory[0]) and L.controller_executed((), jnp.array([0.7])) == ()


@slow
@pytest.mark.parametrize("name", ("rule_forecast_only", "station_seeker", "idle"))      # "rule" flies in test_reference_flights
def test_controllers_run(envs, name):
    env = envs[PLANT, "sensors"]
    tr = rollout(env, env.default_params(), env.baselines()[name], KEY, 4, 2)[0]
    assert np.isfinite(np.asarray(tr.reward)).all() and float(jnp.abs(tr.action).max()) < 1.05          # the balloon clips at 1


@slow
def test_planner_flies_the_first_target_of_its_plan(envs):
    env = envs[PLANT, "belief"]
    o = jax.jit(env.reset)(KEY, env.default_params())[1]
    policy = P.gradient_mpc(nsamp=2, iters=2)
    a, plan = jax.jit(policy.apply)(None, policy.init_carry(1), jax.tree.map(lambda v: v[None], o), jnp.ones(1, bool), KEY)
    np.testing.assert_allclose(M.target_lnp(a[0]), plan[0, :1], atol=1e-5)
    assert M.LO <= float(plan.min()) and float(plan.max()) <= M.HI


def test_plans_start_from_the_reconstructed_wind(envs):
    """Without uncertainty every state drawn from the belief carries the reconstructed column and its gradient, and the twin steps from it."""
    env = envs[TWIN, "sensors"]
    p = env.default_params()

    @jax.jit
    def look(k):
        s0, o = env.reset(k, p)
        est = env.estimator()
        b = est.start(k, o)[0]
        s = jax.tree.map(lambda v: v[1], est.ensemble(b._replace(unc=0.0 * b.unc), k, 3))
        (x, y), h = o["position"], o["utc_hour"]
        wind = jnp.stack([env.truth(s, x + dx, y + dy, jnp.asarray(GZ)[5], h) for dx, dy in ((0.0, 0.0), (90.0, 0.0), (0.0, 90.0))])
        s1, o1, r, *_ = env.step(s, jnp.zeros(1), k, p)
        return s0.t, s1.t, r, o1, wind, b.wind[0, 5], b.grad[0, 5]
    t0, t1, r, o1, wind, column, slope = look(KEY)
    np.testing.assert_allclose(wind, jnp.stack([column, column + 0.9 * slope[:, 0], column + 0.9 * slope[:, 1]]), atol=2e-2)
    assert int(t1) == int(t0) + 1 and np.isfinite(r) and np.isnan(o1["wind"]).all()   # no instruments inside a plan


@pytest.mark.parametrize("algo, on", (("cem", "rule"), pytest.param("cem", None, marks=slow), pytest.param("mppi", None, marks=slow)))
def test_sampling_planners_fly(algo, on):
    policy, log = pg.learn(PLANT, algo, on=on, horizon=4, samples=8, elites=4, iterations=1, particles=2)
    out = pg.evaluate(PLANT, policy, episodes=2, max_steps=3)
    assert np.isfinite(out["returns"]).all() and log["plant_steps"] == 0


def test_first_use_inside_a_trace():
    """The modules hold arrays made at import. In a new process the first call of baselines() may be traced by a planner: none of them may be imported there."""
    code = f"import jax, sys; from physical_gym.core import make; env = make({PLANT!r}); n = set(sys.modules); jax.eval_shape(lambda k: (env.baselines(), k)[1], jax.random.PRNGKey(0)); "
    code += "new = [m for m in set(sys.modules) - n if m.startswith('physical_gym.envs')]; assert not new, new"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[1])


# ---- reference flights -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", (PLANT, TWIN))
def test_reference_flights(envs, name):
    """Rewards of every step and the last state of two flights under the rule, computed by the version that the published scores belong to."""
    ref = json.loads(REFERENCE.read_text())[name]
    env = envs[name, "sensors"]
    tr, last = rollout(env, env.default_params(), env.baselines()["rule"], jax.random.PRNGKey(ref["seed"]), ref["steps"], 2, auto_reset=False)
    while hasattr(last, "env_state"):                                                # the wrappers of rollout
        last = last.env_state
    b = last.b
    np.testing.assert_allclose(tr.reward.T, ref["reward"], atol=ref["tolerance"]["reward"])
    np.testing.assert_allclose(jnp.stack([b.x, b.y]).T, ref["position_km"], atol=ref["tolerance"]["position_km"])
    np.testing.assert_allclose(jnp.exp(b.lnp), ref["pressure_pa"], atol=ref["tolerance"]["pressure_pa"])

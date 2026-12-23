# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Tokamak: equations against formulas and invariants, plant and twin, instruments, delay, gradients, estimator, controllers.
The contract that all environments share is checked in test_envs.py."""
import os
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym as pg
from physical_gym.core import make
from physical_gym.envs.tokamak import MISMATCH, core, design, lqg, make_env, policies, realtime, solver
from physical_gym.envs.tokamak import env as tokamak
from physical_gym.envs.tokamak.green import MU0, field_filament, flux_filament, mutual_rects
from physical_gym.envs.tokamak.machine import Machine, build, time_matrices

SLOW = pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="set RUN_SLOW=1")
PLANT, TWIN, LSN = "tokamak-v2", "tokamak-twin-v2", "tokamak-lsn-v2"
K = jax.random.PRNGKey
HIDDEN = {"pl", "beta0", "alphan", "Rp", "meas", "gaps", "alpha_m", "vessel_scale", "Ainv"}      # fields of the state that no instrument shows


@lru_cache(maxsize=None)
def setup(name):
    env = make(name)
    return env, env.default_params(), jax.jit(env.reset), jax.jit(env.step)


def scrambled(state):
    return state._replace(**{f: jax.tree.map(lambda x: 1.7 * x + 1.0, getattr(state, f)) for f in HIDDEN})


# ------------------------------------------------------------------ equations
def test_ring_field_against_biot_savart():
    Rs, Zs, R, Z, h = 1.0, 0.2, 0.7, -0.1, 1e-6
    BR, BZ = field_filament(Rs, Zs, R, Z)
    dR = (flux_filament(Rs, Zs, R + h, Z) - flux_filament(Rs, Zs, R - h, Z)) / (2 * h)
    dZ = (flux_filament(Rs, Zs, R, Z + h) - flux_filament(Rs, Zs, R, Z - h)) / (2 * h)
    assert BR == pytest.approx(-dZ / (2 * np.pi * R), rel=1e-7) and BZ == pytest.approx(dR / (2 * np.pi * R), rel=1e-7)
    phi = np.linspace(0, 2 * np.pi, 20001)[:-1]
    source = np.stack([Rs * np.cos(phi), Rs * np.sin(phi), np.full_like(phi, Zs)], 1)
    dl = np.stack([-Rs * np.sin(phi), Rs * np.cos(phi), 0 * phi], 1) * (phi[1] - phi[0])
    r = np.array([R, 0, Z]) - source
    B = (MU0 / (4 * np.pi) * np.cross(dl, r) / np.linalg.norm(r, axis=1)[:, None] ** 3).sum(0)
    assert B[0] == pytest.approx(BR, rel=1e-6) and B[2] == pytest.approx(BZ, rel=1e-6)


def test_self_inductance_of_a_round_wire():
    """Many square cells in a round section against mu0 R (ln(8 R / a) - 7/4)."""
    R0, a = 1.0, 0.05
    x = np.linspace(-a, a, 41)
    h = x[1] - x[0]
    X, Z = np.meshgrid(x, x)
    m = X**2 + Z**2 <= a**2
    n = m.sum()
    cells = {"R": R0 + X[m], "Z": Z[m], "w": np.full(n, h), "h": np.full(n, h)}
    a_eff = np.sqrt(n * h * h / np.pi)
    assert mutual_rects(cells, cells, same=True).mean() == pytest.approx(MU0 * R0 * (np.log(8 * R0 / a_eff) - 1.75), rel=5e-3)


def _double(d):
    f = lambda x: jnp.asarray(x, jnp.float64)
    p = d["profile"]
    return (core.Plasma(I=f(d["I"]), w=f(d["w"]), Ip=f(d["Ip"]), Psi=f(d["Psi"]), axis=f(d["axis"])),
            core.Profile(f(p["beta0"]), f(p["alpha_m"]), f(p["alpha_n"]), f(0.0)))


def test_reference_equilibrium_is_stationary():
    """Voltages that hold the coil currents, no plasma resistance: one step changes nothing."""
    d = make(PLANT).ref
    with core.double_precision():
        pl, prof = _double(d)
        new, _ = core.step(core.make_static(d["mats"], jnp.float64), pl, jnp.asarray(d["mats"]["Rhat"] * d["I"]), prof)
        assert abs(float(new.Ip) / d["Ip"] - 1) < 1e-6
        assert np.abs(np.asarray(new.axis) - d["axis"]).max() < 1e-5


def test_flux_is_conserved_without_resistance():
    """No resistance and no voltage: the flux linked by every conductor and by the plasma stays what it was."""
    d = make(PLANT).ref
    m = dict(d["mats"])
    m.update(time_matrices(m, m["dt"], np.zeros_like(m["Rhat"])))
    with core.double_precision():
        st = core.make_static(m, jnp.float64)
        pl, prof = _double(d)
        pl = pl._replace(I=pl.I.at[m["coil_names"].index("G")].set(300.0))
        linked = lambda pl: st.M_cc @ pl.I + st.M_cp @ (pl.Ip * pl.w)
        end, _ = jax.lax.scan(lambda pl, _: (core.step(st, pl, jnp.zeros(m["nC"]), prof)[0], None), pl, None, length=20)
        assert float(jnp.abs(linked(end) - linked(pl)).max()) < 1e-9 and abs(float(end.Psi - pl.Psi)) < 1e-9
        assert float(jnp.abs(end.axis - pl.axis).max()) > 1e-6                    # it did move


def rigid_growth_rate(m, I0, J, h=1e-3):
    """Vertical growth rate if the plasma moved as a rigid body: a second, linear way to the instability.
    Force balance I . dg/dz dz + g . dI = 0 with g = d(M_cp J)/dz turns the circuits into (M_cc - g g'/s) dI/dt = -R dI."""
    fil = dict(zip("RZwh", m["fil"].T))
    cells = {"R": m["Rp"], "Z": m["Zp"], "w": np.full(len(m["Rp"]), m["dR"]), "h": np.full(len(m["Rp"]), m["dZ"])}
    flux = lambda dz: m["W"] @ (mutual_rects(fil, dict(cells, Z=cells["Z"] + dz), n_far=4, n_near=4) @ J)
    up, here, down = flux(h), flux(0.0), flux(-h)
    g, s = (up - down) / (2 * h), I0 @ (up - 2 * here + down) / h**2
    return np.linalg.eigvals(-np.linalg.solve(m["M_cc"] - np.outer(g, g) / s, np.diag(m["Rhat"]))).real.max()


@SLOW
@pytest.mark.parametrize("name,rate", [(PLANT, 47.9), (LSN, 206.9)])
def test_the_vertical_instability_grows_at_the_expected_rate(name, rate):
    """Growth rate under holding voltages after a kick of 5 A in coil G, from the increments of the height over 5 ms while the displacement is
    0.3 to 10 mm. The increments do not see the constant offset that the kick leaves. A rigid plasma gives 38 and 173 per second."""
    d = make(name).ref
    m = d["mats"]
    with core.double_precision():
        st = core.make_static(m, jnp.float64)
        pl, prof = _double(d)
        v = jnp.asarray(m["Rhat"] * d["I"])
        pl = pl._replace(I=pl.I.at[m["coil_names"].index("G")].set(5.0))
        _, z = jax.lax.scan(lambda pl, _: (lambda q: (q, q.axis[1]))(core.step(st, pl, v, prof)[0]), pl, None, length=600)
    z = np.asarray(z)
    dz, moved = np.abs(z[50:] - z[:-50]), np.abs(z[50:] - z[0])
    linear = (moved > 3e-4) & (moved < 1e-2) & (dz > 0) & (np.cumsum(moved >= 1e-2) == 0)
    assert linear.sum() > 20
    fitted = np.polyfit(1e-4 * np.flatnonzero(linear), np.log(dz[linear]), 1)[0]
    assert fitted == pytest.approx(rate, rel=0.05)
    assert 0.7 < fitted / rigid_growth_rate(m, d["I"], d["Ip"] * d["w"]) < 1.6


# ------------------------------------------------------------------ the environment
# Reference: 8 periods from PRNGKey(0) with constant actions 0.05 (-1)^k, computed in double precision (the random numbers are the single-precision
# ones): rewards, then R, Z of the axis (m) and plasma current (MA). Three double-precision runs (GPU and CPU with jax 0.12.2, CPU with 0.5.0) agree to 1e-7.
# The environment runs in single precision. Measured distance from the reference, largest over the 8 periods of the four environments:
#                      plasma current   axis       reward
#   GPU, jax 0.12.2         8 A         0.03 mm    0.004
#   CPU, jax 0.5.0          7 A         0.01 mm    0.001
#   CPU, jax 0.12.2        56 A         0.06 mm    0.012
# Tolerance: 100 A and 0.1 mm. In the reward, 100 A of 250 kA cost 0.02 and 0.1 mm of mean gap error costs 0.01, together 0.03.
REFERENCE = {
    "tokamak-v2": ([-0.5215, -1.00463, -0.77069, -0.96421, -1.00481, -1.09807, -1.36552, -1.82269], [0.894875, -0.002946, 0.244222]),
    "tokamak-twin-v2": ([-0.7769, -1.20117, -0.93329, -1.03692, -0.89967, -0.83926, -0.97818, -1.35386], [0.890218, -0.003118, 0.246421]),
    "tokamak-lsn-v2": ([-1.11025, -1.16968, -1.05937, -1.00929, -1.08115, -1.11075, -1.03279, -0.83831], [0.893714, -0.008108, 0.25003]),
    "tokamak-lsn-twin-v2": ([-1.87903, -2.17522, -2.18359, -2.33877, -2.3647, -2.43867, -2.60348, -2.88323], [0.88958, -0.02142, 0.245138]),
}


@pytest.mark.parametrize("name", list(REFERENCE))
def test_reference_numbers(name):
    env, p, reset, step = setup(name)
    s, _ = reset(K(0), p)
    a = 0.05 * (-1.0) ** jnp.arange(env.ncoil)
    rewards = []
    for i in range(8):
        s, _, r, _, _ = step(s, a, K(i + 1), p)
        rewards.append(float(r))
    want, end = REFERENCE[name]
    np.testing.assert_allclose([*s.pl.axis, s.pl.Ip / 1e6], end, rtol=0, atol=1e-4)
    np.testing.assert_allclose(rewards, want, rtol=0, atol=0.03)


@SLOW
@pytest.mark.parametrize("config", ["limited", "lsn"])
def test_stored_reference_is_what_the_solver_gives(config):
    d = tokamak.solve_reference(33, 65, 1e-4, config)
    with np.load(tokamak.DATA / f"reference_{config}_33x65.npz") as z:
        for k in ("I", "w", "axis", "Ip", "Psi"):
            np.testing.assert_allclose(z[k], d[k], rtol=1e-9, atol=1e-9 * np.abs(d[k]).max(), err_msg=k)


@SLOW
@pytest.mark.parametrize("name", ["tokamak-v2", "tokamak-lsn-v2"])
def test_rules_of_the_package(name):
    pg.check_env(name)


def test_the_twin_differs_as_declared():
    plant, twin = setup(PLANT)[1], setup(TWIN)[1]
    for name, item in MISMATCH.items():
        for role, p in (("plant", plant), ("twin", twin)):
            for f, v in item["fields"][role].items():
                assert float(getattr(p, f)) == pytest.approx(v), (name, f)
    s = [jax.vmap(setup(n)[0].reset, (0, None))(jax.random.split(K(0), 16), setup(n)[1])[0] for n in (PLANT, TWIN)]
    assert 1.4 <= float(s[0].alpha_m.min()) and float(s[0].alpha_m.max()) <= 1.8 and np.all(np.asarray(s[1].alpha_m) == 2.0)
    assert setup(PLANT)[0].solver == "picard" and setup(TWIN)[0].solver == "anderson"
    with pytest.raises(ValueError):
        make_env("plant", solver="anderson")


def test_episodes_start_in_equilibrium():
    """What remains in the first period is the drift of the profile, about 0.4 % of the plasma current (standard deviation)."""
    for name in (PLANT, TWIN):
        env, p, *_ = setup(name)
        s, _ = jax.vmap(env.reset, (0, None))(jax.random.split(K(4), 16), p)
        s1, *_ = jax.jit(jax.vmap(env.step, (0, None, 0, None)))(s, jnp.zeros(env.ncoil), jax.random.split(K(5), 16), p)
        assert np.abs(np.asarray(s.pl.Ip) / env.Ip0 - 1).max() < 1e-3
        assert np.abs(np.asarray(s1.pl.Ip / s.pl.Ip) - 1).max() < 0.015


def test_a_lost_plasma_is_charged_for_the_rest_of_the_episode():
    env, p, reset, step = setup(PLANT)
    s, _ = reset(K(0), p)
    s = s._replace(t=jnp.int32(99), pl=s.pl._replace(Psi=0.3 * s.pl.Psi))
    _, _, r, done, info = step(s, jnp.zeros(env.ncoil), K(1), p)
    assert bool(done) and bool(info["violations"]["plasma_lost"]) and not bool(info["truncated"])
    assert float(info["costs"]["lost_plasma"]) == 20.0 * (2000 - 100 + 1) and float(r) < -38000


def test_readings_are_late_noisy_and_nothing_else():
    env, p, reset, step = setup(PLANT)
    s0, _ = reset(K(1), p)
    s1, o1, *_ = step(s0, jnp.full(env.ncoil, 0.3), K(2), p)
    sd = np.asarray(env.noise_sd(p))
    late = (np.asarray(o1["magnetics"]) - np.asarray(s0.meas)) / sd                 # the record of the state before the step
    assert 0.7 < late.std() < 1.3 and np.abs(late).max() < 5
    assert np.abs((np.asarray(s1.meas) - np.asarray(s0.meas)) / sd).max() > 5       # which the present one would not pass for
    a, b = env.observe(s1, p, K(9)), env.observe(scrambled(s1), p, K(9))
    assert set(a) == {"magnetics", "v_last", "time"} and all(np.array_equal(a[k], b[k]) for k in a)
    assert float(env.log_likelihood(o1, s1, p)) > float(env.log_likelihood(o1, s1._replace(meas_lag=s1.meas_lag + 3 * sd), p)) + 100


def test_accelerated_solver_is_closer_to_the_solution_than_the_plain_one():
    env, p, *_ = setup(TWIN)
    s, _ = jax.vmap(env.reset, (0, None))(jax.random.split(K(0), 4), p)
    v = jnp.zeros((4, env.nC)).at[:, : env.ncoil].set(0.1 * jax.random.normal(K(9), (4, env.ncoil)) * env.v_max)

    def run(step, n):
        return jax.jit(jax.vmap(lambda s, v: step(env.st, s.pl, v, env._profile(s), n_iter=n, fac=env.fac, Ainv=s.Ainv)[0]))(s, v)
    ref, plain, fast = run(core.step, 200), run(core.step, 40), run(solver.step, 8)
    err = lambda a: float(jnp.sqrt(jnp.mean(jnp.sum((a.axis - ref.axis) ** 2, -1))))
    assert err(fast) < 5e-5 and err(fast) < err(plain) + 1e-5
    assert float(jnp.abs(fast.Ip / ref.Ip - 1).max()) < 1e-4


def test_accelerated_solver_survives_singular_systems():
    """x = c x + b in one dimension: all differences are parallel, so from the third sweep on only rounding keeps the small system from being singular."""
    c, b = (jax.random.uniform(k, (200_000, 1), jnp.float32, lo, hi) for k, lo, hi in zip(jax.random.split(K(0)), (-0.9, 0.5), (0.9, 2.0)))
    x, residual = jax.jit(jax.vmap(lambda c, b: solver.anderson(lambda x: c * x + b, b, 8)))(c, b)
    assert bool(jnp.isfinite(x).all() and jnp.isfinite(residual).all())


@pytest.mark.parametrize("name", [TWIN, pytest.param(PLANT, marks=SLOW), pytest.param(LSN, marks=SLOW)])
def test_gradient_against_finite_differences(name):
    """Three steps, gaps and plasma current, along single coils and along the gradient."""
    env, p, reset, _ = setup(name)
    s0, _ = reset(K(1), p)

    def f(a):
        s = s0
        for i in range(3):
            s, *_ = env.step(s, a, K(i), p)
        return 1e2 * jnp.sum(s.gaps * jnp.linspace(-1, 1, env.n_gap)) + 1e-3 * (s.pl.Ip - 250e3)
    a0, h = jnp.full(env.ncoil, 0.2), 0.2
    g = np.asarray(jax.jit(jax.grad(f))(a0))
    dirs = np.stack([*np.eye(env.ncoil)[[0, 1, 12, 17]], g / np.linalg.norm(g)])
    x = np.asarray(jax.jit(jax.vmap(f))(jnp.asarray(np.concatenate([a0 + h * dirs, a0 - h * dirs]), jnp.float32)))
    fd = (x[:5] - x[5:]) / (2 * h)
    np.testing.assert_allclose(dirs @ g, fd, rtol=0.05, atol=0.03 * np.abs(fd).max())


# ------------------------------------------------------------------ estimator and controllers
@pytest.fixture(scope="module")
def discharge():
    """24 periods of the plant under the rule, with the belief that the estimator forms on the way."""
    env, p, reset, _ = setup(PLANT)
    est, rule = env.estimator(), env.baselines()["rule"]

    def body(c, k):
        s, o, b, h = c
        b, _ = est.advance(b, o["v_last"], o)
        a, h = rule.apply(None, h, jax.tree.map(lambda x: x[None], o), jnp.zeros(1, bool), k)
        s1, o1, *_ = env.step(s, a[0], k, p)
        return (s1, o1, b, h), (s, o, b, a[0])
    s, o = reset(K(1), p)
    return est, jax.jit(lambda: jax.lax.scan(body, (s, o, est.init(), rule.init_carry(1)), jax.random.split(K(2), 24))[1])()


def test_the_estimate_depends_on_the_readings_only(discharge):
    """Every hidden quantity of the plant is replaced, the record of the instruments stays: no bit of the belief changes."""
    env, p, *_ = setup(PLANT)
    est, (S, _, B, _) = discharge
    b, s = jax.tree.map(lambda x: x[18], B), jax.tree.map(lambda x: x[19], S)
    advance = jax.jit(lambda b, o: est.advance(b, o["v_last"], o)[0])
    b1, b2 = (advance(b, env.observe(x, p, K(5))) for x in (s, scrambled(s)))
    assert all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(b1), jax.tree.leaves(b2)))


def test_the_estimate_can_be_advanced_and_read_in_one_loop(discharge):
    env, p, *_ = setup(PLANT)
    est, _ = discharge
    o = jax.vmap(lambda k: env.reset(k, p)[1])(jax.random.split(K(6), 6))
    b0, _ = est.start(K(7), jax.tree.map(lambda x: x[0], o))

    def body(b, x):
        b = est.advance(b, x["v_last"], x)[0]
        return b, est.summary(b)["mean"]
    b1, means = jax.jit(lambda o: jax.lax.scan(body, b0, o))(o)
    assert np.isfinite(means).all()
    np.testing.assert_allclose(means[-1], est.summary(b1)["mean"], rtol=1e-4, atol=1e-5)


def test_the_estimate_is_accurate(discharge):
    est, (S, _, B, _) = discharge
    m = jax.vmap(est.summary)(B)
    names = list(est.names)
    gaps = [i for i, n in enumerate(names) if n.startswith("gap")]
    assert m["mean"].shape == (24, len(names)) and bool(jnp.all(m["std"] > 0))
    assert np.sqrt(np.mean((np.asarray(m["mean"][5:, gaps]) - np.asarray(S.gaps[5:])) ** 2)) < 3e-3
    assert np.abs(np.asarray(m["mean"][5:, :2] - S.pl.axis[5:])).max() < 0.01
    now = jax.tree.map(lambda x: x[23], S)
    drawn = est.ensemble(jax.tree.map(lambda x: x[23], B), K(3), 4)                 # states of the twin near the true state
    assert np.all(np.asarray(drawn.alpha_m) == 2.0) and np.abs(np.asarray(drawn.gaps - now.gaps)).max() < 0.02
    late, early = (dict(zip(names, est.reliable(jax.tree.map(lambda x: x[i], B)).tolist())) for i in (23, 3))
    assert set(est.unreliable) <= set(names) and late["gap[0]"] and not early["gap[0]"] and not late["R_plasma"]


def test_belief_in_the_observation():
    env = make(PLANT, obs_level="belief")
    p = env.default_params()
    s, o = env.reset(K(1), p)
    assert bool(env.observation_space(p).contains(o))
    assert set(o) == {"magnetics", "v_last", "time", "belief_mean", "belief_std", "belief_param_mean", "belief_param_std"}


def test_controllers_of_the_twin_repeat_the_actions_from_the_readings_alone(discharge):
    """The rule built from the twin, fed with the recorded readings of the plant, gives the same voltages."""
    _, (_, O, _, A) = discharge
    rule = setup(TWIN)[0].baselines()["rule"]
    apply = lambda h, o: rule.apply(None, h, jax.tree.map(lambda x: x[None], o), jnp.zeros(1, bool), K(9))[::-1]
    replay = jax.jit(lambda O: jax.lax.scan(apply, rule.init_carry(1), O)[1])(O)[:, 0]
    np.testing.assert_allclose(replay, A, atol=2e-3)


@pytest.mark.parametrize("name", [PLANT, LSN])
def test_baselines_run(name):
    env, p, reset, step = setup(name)
    pols = pg.baselines(name)
    assert set(pols) == {"random", "rule", "rule_over_cap", "lqg", "twin_mpc"}
    s, o = reset(K(1), p)
    for key, pol in pols.items():
        if key == "twin_mpc":
            continue
        a, _ = jax.jit(pol.apply)(None, pol.init_carry(1), jax.tree.map(lambda x: x[None], o), jnp.zeros(1, bool), K(0))
        assert a.shape == (1, env.ncoil) and bool(jnp.all(jnp.abs(a) <= 1.0)), key
    with pytest.raises(ValueError):
        make_env("plant", obs_level="full").baselines()


@SLOW
@pytest.mark.parametrize("name", [PLANT, LSN])
def test_development_scores(name):
    """Short episodes, 8 seeds: far from the full table, close enough to notice a controller that broke."""
    env = make(name, episode="short")
    got = {k: pg.evaluate(env, v, episodes=8)["return_mean"] for k, v in env.baselines().items() if k in ("rule", "lqg", "twin_mpc")}
    want = {PLANT: dict(rule=-339, lqg=-140, twin_mpc=-140), LSN: dict(rule=-3226, lqg=-121, twin_mpc=-114)}[name]
    for k, v in want.items():
        assert got[k] == pytest.approx(v, rel=0.4 if k == "rule" else 0.15), got


def test_linear_model_of_the_controllers_against_one_step_of_the_twin():
    ctl, _ = realtime.controller_for(setup(TWIN)[0])
    env, L = ctl.env, lqg.linear_for(ctl.env)
    pl = core.Plasma(I=env.I_ref, w=env.w0, Ip=jnp.float32(env.Ip0), Psi=jnp.float32(env.Psi0), axis=env.axis0)
    prof = core.Profile(*(jnp.float32(x) for x in (env.prof0["beta0"], env.alpha_m, env.prof0["alpha_n"], 1e-6 * L.Rp0)))
    a = 0.02 * jax.random.normal(K(0), (L.nc,))
    step = jax.jit(lambda v: core.step(env.st, pl, v, prof, n_iter=80)[0].I)
    v = jnp.zeros(L.nC).at[: L.nc].set(a * env.v_max)
    dI = np.asarray(step(v) - step(0 * v))[: L.nc] / L.imax[: L.nc]
    np.testing.assert_allclose(dI, (L.D @ np.asarray(a, float))[: L.nc], atol=0.05 * np.abs(dI).max())


@pytest.mark.parametrize("name", [TWIN, "tokamak-lsn-twin-v2"])
def test_loop_voltage_moves_nothing_and_fits_the_supplies(name):
    """The coils that drive the plasma current: one unit of flux everywhere in the plasma, within the limits."""
    env = setup(name)[0]
    m, w, volts = env.mats, np.asarray(env.ref["w"]), policies.TUNED[env.config].volts
    u, use = policies.load_drive(env, volts)
    flux = m["M_gc"][m["P"]][:, : env.ncoil] @ u
    np.testing.assert_allclose(flux[w > 0.02 * w.max()], 1.0, atol=2e-3)
    assert np.abs(volts * use).max() < 0.72 and u[env.iG] == 0.0


def test_other_grids_run_but_have_no_controllers():
    env = make_env("twin", grid="17x33", episode="short")
    p = env.default_params()
    s, _ = env.reset(K(0), p)
    r = jax.jit(env.step)(s, jnp.zeros(env.ncoil), K(1), p)[2]
    assert np.isfinite(float(r)) and int(p.horizon) == 500
    with pytest.raises(RuntimeError, match="33x65"):
        env.estimator()
    m = build(Machine(grid_nr=9, grid_nz=17), gap_points=design.miller(**design.DEFAULT_TARGET))
    assert np.allclose(m["M_cc"], m["M_cc"].T) and np.linalg.eigvalsh(m["M_cc"]).min() > 0 and np.linalg.eigvalsh(m["M_pp"]).min() > 0

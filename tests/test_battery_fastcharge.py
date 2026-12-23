# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""battery-fastcharge-v1 / battery-fastcharge-twin-v1: contract, plant/twin pair, observation hygiene, baselines."""
import copy
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.core import AutoReset, VecEnv, check_finite, make, rollout

slow = pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="set RUN_SLOW=1 (compiles the MPC)")
PLANT, TWIN = "battery-fastcharge-v1", "battery-fastcharge-twin-v1"


@pytest.fixture(scope="module")
def plant():
    return make(PLANT)


@pytest.fixture(scope="module")
def twin():
    return make(TWIN)


def _scan(env, params, key, actions):
    s0, o0 = env.reset(key, params)

    def body(s, x):
        a, k = x
        s, o, r, d, info = env.step(s, a, k, params)
        return s, (o, r, d, info)
    s, out = jax.lax.scan(body, s0, (actions, jax.random.split(jax.random.fold_in(key, 1), len(actions))))
    return s, o0, out


def test_making_the_environment_leaves_the_precision_flag_alone(plant):
    from physical_gym.envs.battery_fastcharge import env as A
    from physical_gym.envs.classic.parity import x64
    before = bool(jax.config.jax_enable_x64)
    A._load_model()
    assert bool(jax.config.jax_enable_x64) == before
    with x64(True):                                       # the first use of the battery may come inside such a block
        A._load_model()
        assert jax.config.jax_enable_x64
    assert bool(jax.config.jax_enable_x64) == before
    s, o = plant.reset(jax.random.PRNGKey(0), plant.default_params())
    assert all(x.dtype == jnp.float32 for x in jax.tree.leaves(o))
    assert s.s["cn"].dtype == jnp.result_type(float)


def test_plant_and_twin_have_identical_spaces(plant, twin):
    for level in plant.obs_levels:
        a, b = make(PLANT, obs_level=level), make(TWIN, obs_level=level)
        for sp in ("observation_space", "action_space"):
            assert getattr(a, sp)(a.default_params()).to_dict() == getattr(b, sp)(b.default_params()).to_dict()
        oa, ob = (jax.eval_shape(lambda k, e=e: e.reset(k, e.default_params())[1], jax.random.PRNGKey(0)) for e in (a, b))
        assert jax.tree.map(lambda x: (x.shape, x.dtype), oa) == jax.tree.map(lambda x: (x.shape, x.dtype), ob)
    sa, sb = (jax.eval_shape(lambda k, e=e: e.step(e.reset(k, e.default_params())[0], jnp.zeros(1), k, e.default_params()), jax.random.PRNGKey(0))
              for e in (plant, twin))
    assert jax.tree.structure(sa) == jax.tree.structure(sb)


@pytest.mark.parametrize("name", [PLANT, TWIN])
@pytest.mark.parametrize("level", ["full", "sensors_ideal", "sensors"])
def test_random_actions_with_auto_reset(name, level):
    env = make(name, obs_level=level)
    p = env.default_params()
    tr, _ = rollout(env, p, env.baselines()["random"], jax.random.PRNGKey(3), 200, 4)
    assert check_finite(tr.obs) and check_finite(tr.reward) and bool(tr.done.any())
    sp = env.observation_space(p)
    assert bool(jax.vmap(jax.vmap(sp.contains))(tr.obs).all())
    np.testing.assert_allclose(sum(tr.info["costs"].values()), -tr.reward, rtol=1e-5)
    assert all(v.dtype == bool for v in tr.info["violations"].values())
    assert set(tr.info["violations"]) == {"plating_margin", "overtemperature", "not_charged"}
    assert not bool(tr.info["truncated"].any())


def test_reproducible_and_batch_equals_single(plant):
    p, n = plant.default_params(), 3
    venv = VecEnv(AutoReset(plant), n)
    key = jax.random.PRNGKey(5)
    acts = jax.random.uniform(jax.random.PRNGKey(6), (12, n, 1), minval=-1.0, maxval=1.0)
    outs = []
    for _ in range(2):
        s, o = jax.jit(venv.reset)(key, p)
        step = jax.jit(venv.step)
        for t in range(12):
            s, o, r, d, _ = step(s, acts[t], jax.random.PRNGKey(100 + t), p)
        outs.append((o, r))
    assert all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(outs[0]), jax.tree.leaves(outs[1])))
    one = AutoReset(plant)
    for i in range(n):
        s, _ = one.reset(jax.random.split(key, n)[i], p)
        f = jax.jit(one.step)
        for t in range(12):
            s, o, r, d, _ = f(s, acts[t, i], jax.random.split(jax.random.PRNGKey(100 + t), n)[i], p)
        for k in o:
            np.testing.assert_allclose(o[k], outs[0][0][k][i], rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(r, outs[0][1][i], rtol=1e-4, atol=1e-5)


def test_instances(plant, twin):
    keys = jax.random.split(jax.random.PRNGKey(0), 4000)
    a, b = (jax.vmap(e.sample_params)(keys).cell for e in (plant, twin))
    assert float(a.E_D.min()) >= 15e3 and float(b.E_D.min()) > 0.0 and float(b.amb_sd.max()) == 0.0
    assert abs(float(b.E_D.mean()) - 20e3) < 1.5e3 and abs(float(b.D_n.std()) - 0.69) < 0.03
    assert abs(float(a.D_n.mean()) + 0.3) < 0.02 and abs(float(b.D_n.mean())) < 0.04
    # default params: a new cell at every reset; pinned params: always the same cell
    d, s = plant.default_params(), plant.sample_params(jax.random.PRNGKey(9))
    c = [plant.reset(jax.random.PRNGKey(k), d)[0].cell.R_contact for k in range(2)]
    assert float(c[0]) != float(c[1])
    assert all(float(plant.reset(jax.random.PRNGKey(k), s)[0].cell.R_contact) == float(s.cell.R_contact) for k in range(2))


def test_sensor_observations_carry_no_hidden_information(plant):
    """Changing everything the instruments cannot see leaves the observation unchanged, bit for bit."""
    p, k = plant.default_params(), jax.random.PRNGKey(2)
    s, _ = plant.reset(k, p)
    s, *_ = plant.step(s, jnp.array([0.5]), k, p)
    o = plant.observe(s, p, k)
    hidden = dict(s.s, cn=s.s["cn"] * 1.3, cp=s.s["cp"] * 0.7, ce=s.s["ce"] * 1.1, Tc=s.s["Tc"] + 9.0, q_sei=s.s["q_sei"] + 1.0, q_pl=s.s["q_pl"] + 1.0)
    s2 = s._replace(cell=jax.tree.map(lambda x: x * 1.5 + 1.0, s.cell), s=hidden, amb=s.amb + 5.0)
    o2 = plant.observe(s2, p, k)
    assert set(o) == {"current_A", "voltage_V", "surface_temp_C", "charge_Ah", "time"}
    assert all(np.array_equal(o[q], o2[q]) for q in o)
    ideal = make(PLANT, obs_level="sensors_ideal").observe(s, p, k)
    assert float(ideal["voltage_V"]) == pytest.approx(float(s.v)) and float(o["voltage_V"]) != float(ideal["voltage_V"])


def test_physics_through_the_environment(plant):
    """Full current: the 3.6 V limit holds, charge is counted, the cell heats, violations are flagged."""
    p = plant.nominal_params()
    s, _, (o, r, d, info) = _scan(make(PLANT, obs_level="sensors_ideal"), p, jax.random.PRNGKey(0), jnp.ones((120, 1)))
    assert float(o["voltage_V"].max()) < 3.6 + 3e-3
    np.testing.assert_allclose(np.cumsum(np.asarray(o["current_A"])) * 4 / 3600, o["charge_Ah"], rtol=1e-4)
    assert float(o["surface_temp_C"].max()) > float(o["surface_temp_C"][0]) + 3
    assert bool(info["violations"]["plating_margin"].any()) and bool(d.any())
    assert bool(info["success"][int(jnp.argmax(d))])
    # no current: the deadline ends the task and is charged
    s, _, (o, r, d, info) = _scan(plant, p, jax.random.PRNGKey(0), -jnp.ones((330, 1)))
    assert bool(d[-1]) and not bool(d[:-1].any()) and float(info["costs"]["not_charged"][-1]) == 30.0
    assert float(jnp.abs(o["charge_Ah"]).max()) == 0.0


def test_action_gradient_matches_finite_differences():
    env = make(TWIN, smooth=True)
    p = env.nominal_params()
    s0, _ = env.reset(jax.random.PRNGKey(0), p)

    def f(u):
        s, info = s0, None
        for _ in range(2):
            s, _, _, info = env.transition(s, u, 0.0, p)
        return s.v
    g = float(jax.jit(jax.grad(f))(jnp.float32(0.1)))
    h = 0.02
    fd = (float(f(jnp.float32(0.1 + h))) - float(f(jnp.float32(0.1 - h)))) / (2 * h)
    assert g > 0 and abs(g - fd) < 0.02 * abs(fd)        # 64 bit check over 60 steps: docs/envs/battery_fastcharge/env_port_check.json


def test_log_likelihood_prefers_the_true_state(twin):
    p, k = twin.nominal_params(), jax.random.PRNGKey(4)
    s, _ = twin.reset(k, p)
    s, o, *_ = twin.step(s, jnp.array([0.0]), k, p)
    good, bad = twin.log_likelihood(o, s, p), twin.log_likelihood(o, s._replace(v=s.v + 0.3), p)
    assert np.isfinite(good) and good > bad + 5


def test_rules_charge_the_cell(plant):
    b = plant.baselines()
    assert {"random", "rule", "rule_over_cap", "rule_taper_over_cap", "twin_mpc", "twin_mpc_cautious"} <= set(b)
    J = {}
    for nm in ("rule", "rule_over_cap", "rule_dataset"):
        tr, _ = rollout(plant, plant.default_params(), b[nm], jax.random.PRNGKey(11), 330, 16, auto_reset=False)
        assert bool(tr.info["success"].any(0).all()), nm
        J[nm] = float(-tr.reward.sum(0).mean())
    assert J["rule_over_cap"] < J["rule"] < J["rule_dataset"]


@slow
def test_mpc_charges_the_cell_and_avoids_plating(plant):
    b, res = plant.baselines(), {}
    for nm in ("rule_dataset", "twin_mpc"):
        tr, _ = rollout(plant, plant.default_params(), b[nm], jax.random.PRNGKey(11), 330, 2, auto_reset=False)
        assert bool(tr.info["success"].any(0).all()), nm
        res[nm] = float(-tr.reward.sum(0).mean())
    assert res["twin_mpc"] < res["rule_dataset"]


def test_port_check_file_is_within_tolerance():
    r = json.load(open(Path(__file__).resolve().parents[1] / "docs/envs/battery_fastcharge/env_port_check.json"))
    assert max(r["step_by_step_max_error"].values()) < 1e-5          # the environment leaves the film out of the porosity
    assert all(v["max_abs_diff_per_cell"] < (2e-3 if k == "mpc" else 1e-4) for k, v in r["episode_cost"].items())
    assert r["gradient"]["state_functional"]["max_err_over_max_grad"] < 1e-6


# ---- state reconstruction
def test_belief_uses_the_instrument_record_only(plant):
    """The belief is a function of the readings: replaying the recorded observations gives the belief of the episode; changing
    everything the instruments cannot see changes no bit of it; changing later readings changes later beliefs only."""
    from physical_gym import assim
    env, p, n = assim.make(PLANT, obs="belief", estimator_options={"members": 16}), plant.default_params(), 25
    est = env.estimator()
    keys = jax.random.split(jax.random.PRNGKey(4), n)
    acts = jax.random.uniform(jax.random.PRNGKey(5), (n, 1), minval=-1.0, maxval=1.0)
    s0, o0 = env.reset(jax.random.PRNGKey(3), p)

    @jax.jit
    def play(s, key, p):
        def body(s, x):
            s, o, *_ = env.step(s, x[0], x[1], p)
            return s, (s.env_state, o)
        return jax.lax.scan(body, s, (acts, keys))[1]
    states, os = play(s0, None, p)
    raw = {k: v for k, v in os.items() if not k.startswith("belief_")}

    @jax.jit
    def replay(raw, hidden):
        """Belief along the record, with `hidden` as the plant state next to it."""
        def body(b, x):
            a, o, k, j, h = x
            s = assim.wrapper.BeliefState(h, b, j - 1)
            b, _ = est.advance(s.belief, a, o, s.k + 1, jax.random.fold_in(k, assim.wrapper._FOLD))
            return b, est.summary(b)
        return jax.lax.scan(body, s0.belief, (acts, raw, keys, jnp.arange(1, n + 1), hidden))[1]
    ref = replay(raw, states)
    mean = jnp.concatenate([os["belief_mean"], os["belief_param_mean"]], 1)
    np.testing.assert_allclose(ref["mean"], mean, rtol=1e-4, atol=1e-4)
    garbage = jax.tree.map(lambda x: x * 0 + 7 if x.dtype == jnp.int32 else x * jnp.nan, states)
    for x, y in zip(jax.tree.leaves(ref), jax.tree.leaves(replay(raw, garbage))):
        np.testing.assert_array_equal(x, y)
    later = replay(dict(raw, voltage_V=raw["voltage_V"].at[n // 2:].add(0.01)), states)
    np.testing.assert_array_equal(later["mean"][:n // 2], ref["mean"][:n // 2])
    assert bool((later["mean"][n // 2:] != ref["mean"][n // 2:]).any())


def test_belief_environment_and_twin_states(plant, twin):
    from physical_gym import assim
    env, p = assim.make(PLANT, obs="belief", estimator_options={"members": 16}), plant.default_params()
    tr, _ = rollout(env, p, plant.baselines()["rule"], jax.random.PRNGKey(3), 200, 4)
    assert check_finite(tr.obs) and bool(tr.done.any())
    sp = env.observation_space(p)
    assert set(tr.obs) == set(sp.spaces) >= {"voltage_V", "belief_mean", "belief_std", "belief_param_mean", "belief_param_std"}
    # members are states of the twin environment, and its own step forecasts what the filter forecasts
    est, k = env.estimator(), jax.random.PRNGKey(8)
    s, _ = env.reset(k, p)
    for j in range(5):
        s, *_ = env.step(s, jnp.array([0.2]), jax.random.fold_in(k, j), p)
    x = env.twin_states(s, k, 6)
    y = jax.vmap(lambda x: twin.transition(x, jnp.array([0.2]), 0.0, twin.default_params())[0])(x)
    assert bool((y.t == 6).all()) and check_finite(y.s)
    s2, *_ = env.step(s, jnp.array([0.2]), k, p)
    ref = est.summary(s2.belief)
    assert abs(float((y.s["Tc"] - 273.15).mean() - ref["mean"][1])) < 0.3


def test_missing_the_deadline_has_a_gradient_in_the_smooth_twin_only():
    def last_step(smooth, q):
        env = make(TWIN, smooth=smooth)
        p = env.nominal_params()
        s, _ = env.reset(jax.random.PRNGKey(0), p)
        s = s._replace(t=jnp.int32(p.horizon - 1), q=jnp.asarray(q, s.q.dtype))
        return lambda a: env.transition(s, a[None], 0.0, p)[3]["costs"]["not_charged"]
    a, h = jnp.float32(0.0), 0.5
    hard, soft = last_step(False, 0.4), last_step(True, 0.4)
    assert float(hard(a)) == 30.0 and float(jax.grad(hard)(a)) == 0.0
    g, fd = float(jax.grad(soft)(a)), float(soft(a + h) - soft(a - h)) / (2 * h)
    assert g < -0.1 and abs(g - fd) < 0.02 * abs(fd)                       # more current, smaller penalty
    assert abs(float(last_step(True, 0.0)(jnp.float32(-1.0))) - 30.0) < 1e-4   # nothing charged: the full penalty
    assert float(last_step(True, 0.879)(jnp.float32(1.0))) == 0.0


def test_gradient_of_a_whole_charge_is_finite_in_32_bit(twin):
    """No intermediate number of the SEI rate leaves the 32 bit range, and neither does the gradient of 330 steps."""
    env = make(TWIN, smooth=True)
    p = env.nominal_params()
    s0, _ = env.reset(jax.random.PRNGKey(0), p)

    def J(a):
        def body(c, k):
            s, on = c
            s1, r, d, _ = env.transition(s, a[k // 33][None], 0.0, p)
            return (jax.tree.map(lambda x, y: jnp.where(on, x, y), s1, s), on & ~d), -r * on
        return jax.lax.scan(body, (s0, jnp.array(True)), jnp.arange(330))[1].sum()
    g = jax.jit(jax.grad(J))(jnp.linspace(-0.8, 0.3, 10).astype(jnp.float32))
    assert check_finite(g) and float(jnp.abs(g).max()) > 0.1


@pytest.mark.parametrize("name", [PLANT, TWIN])
def test_fast_step_reproduces_the_registered_model(name, monkeypatch):
    """The environment's diffusion operators and voltage limit against those of model.py (dense inverses with the film in
    the porosity, bisection with interpolation), over whole charges: 8C reaches the voltage limit."""
    from physical_gym.envs.battery_fastcharge import env as A
    env = make(name)
    p = env.default_params()

    def cost(key, level):
        s, _ = env.reset(key, p)

        def body(c, _):
            s, on = c
            s1, r, d, _ = env.transition(s, level[None], 0.3, p)
            return (jax.tree.map(lambda x, y: jnp.where(on, x, y), s1, s), on & ~d), (-r * on, s1.i * on)
        s, (J, i) = jax.lax.scan(body, (s, jnp.array(True)), None, length=250)
        return J.sum(), i, s[0].s["Tc"]
    args = jax.random.split(jax.random.PRNGKey(4), 6), jnp.array([1.0, 1.0, 0.6, 0.3, 0.1, -0.1])
    J, i, T = jax.jit(jax.vmap(cost))(*args)
    monkeypatch.setattr(A, "make_ops", lambda P, s, dt=A.DT: A.M.make_ops(P, s, dt))
    monkeypatch.setattr(A, "limited_current", A.M.limited_current)
    J0, i0, T0 = jax.jit(jax.vmap(lambda k, a: cost(k, a)))(*args)
    assert bool((i[0] < 8.79).any())                                 # the limit was active
    np.testing.assert_allclose(i, i0, atol=2e-3)
    np.testing.assert_allclose(T, T0, atol=2e-3)
    np.testing.assert_allclose(J, J0, atol=2e-2)


def test_derivative_through_the_voltage_limit():
    """Where the limit binds, the applied current answers to the cell's state, not to the command."""
    from physical_gym.envs.battery_fastcharge import env as A
    env = make(TWIN)
    s, _ = env.reset(jax.random.PRNGKey(0), env.nominal_params())
    s = s.s
    P = A.cell_params(env.nominal_params().cell)
    limit = A.M.algebraic(P, s, -5.0)["V"]
    f = lambda cp, i: A.limited_current(P, dict(s, cp=cp), i, limit, 12)
    assert abs(float(f(s["cp"], jnp.asarray(-8.0))) + 5.0) < 1e-3
    g = lambda x: f(s["cp"] * (1 + x), jnp.asarray(-8.0))
    fd = float(g(5e-3) - g(-5e-3)) / 1e-2
    assert abs(fd) > 0.1 and abs(float(jax.grad(g)(0.0)) / fd - 1) < 0.05
    assert float(jax.grad(lambda c: f(s["cp"], c))(-8.0)) == 0.0 and float(jax.grad(lambda c: f(s["cp"], c))(-1.0)) == 1.0


# ---- version 1
def test_thermal_model_is_within_published_values(plant):
    """The surface temperature alone does not determine these; an unconstrained fit once ended at 16.5 K/W and 27 J/K."""
    from physical_gym.envs.battery_fastcharge import env as A
    P = A.P_CAL
    assert P["R_cs"] == pytest.approx(1 / (8 * np.pi * 0.20 * 0.065), rel=1e-6)          # mean of the jelly roll to the can
    assert 33.0 <= P["C_core"] + P["C_surf"] <= 67.0             # the split between the two nodes is not determined by the data (ENV.md)
    base = A.M.load_base()                                         # neither are these two: values of the base set, inside the published ranges
    assert P["m_n"] == pytest.approx(base["m_n"]) and P["D_e"] == pytest.approx(base["D_e"]) and 1.3e-10 <= P["D_e"] <= 7.5e-10
    assert 10.0 < 1 / (P["R_sa"] * 4.18e-3) < 100.0                                      # W/m2/K over the whole can: a ventilated chamber
    m, sd = plant.estimator().prior["R_cs"]
    assert m == 0.0 and np.exp(-1.645 * sd) * P["R_cs"] < 2.0 and np.exp(1.645 * sd) * P["R_cs"] > 5.0
    with pytest.raises(ValueError):
        A.make_env("plant", version=0)
    # constant 8 C to 80 %: core minus surface below the 13 K of the hand estimate for 2.3 W and the centre-to-surface resistance
    s, *_ = [plant.reset(jax.random.PRNGKey(0), plant.nominal_params())[0]]
    for _ in range(75):
        s, *_ = plant.step(s, jnp.ones(1), jax.random.PRNGKey(1), plant.nominal_params())
    assert 3.0 < float(s.s["Tc"] - s.s["Ts"]) < 13.0


@pytest.mark.parametrize("gamma", [1.0, 0.999, 0.99])
def test_training_potential_telescopes(plant, gamma):
    """Discounted over any episode the shaping reward sums to -Phi(s0), whatever the policy and however the episode ends."""
    p = plant.default_params()
    for level in (-1.0, 0.0):                                                  # misses the deadline; reaches 80 %
        def body(c, k):
            s, o, on, g = c
            s1, o1, r, d, _ = plant.step(s, jnp.array([level]), k, p)
            phi, phi1 = plant.training_potential(s, p), plant.training_potential(s1, p)
            F = plant.training_shaping(phi, phi1, d, gamma)
            out = (jnp.where(on, g * F, 0.0), jnp.abs(phi - plant.training_potential_obs(o, p)), on & d)
            return (s1, o1, on & ~d, g * gamma), out
        s, o = plant.reset(jax.random.PRNGKey(3), p)
        F, gap, end = jax.lax.scan(body, (s, o, jnp.array(True), 1.0), jax.random.split(jax.random.PRNGKey(4), 330))[1]
        assert int(end.sum()) == 1 and float(gap.max()) < 1e-4
        assert float(F.sum()) == pytest.approx(-float(plant.training_potential(s, p)), abs=2e-3) and float(F.sum()) == pytest.approx(30.0, abs=2e-3)


def test_filter_prior_can_be_replaced_and_traced(plant):
    from physical_gym.envs.battery_fastcharge import env as A
    from physical_gym.envs.battery_fastcharge import policies as B
    k = jax.random.PRNGKey(0)
    S, a = B.filter_prior(k, jnp.asarray(303.0), 64, A.estimator_prior())
    m, sd = A.lognormal(*A.DIFFUSION_PRIOR["E_D"])
    assert float(a[:, 8].mean()) == pytest.approx(m, abs=1e-5) and abs(float(a[:, 8].std()) - sd) < 0.25 * sd        # the mean is exact
    assert float(jnp.abs(a[:, 10:]).max()) == 0.0
    o = plant.reset(k, plant.default_params())[1]

    @jax.jit
    def margin(R_mean, sig_v):
        est = plant.estimator(prior=A.estimator_prior(R_contact=(R_mean, 1e-4), k_sei=(0.0, 0.3)), sig_v=sig_v)
        b, _ = est.start(k, o)
        b, _ = est.advance(b, jnp.zeros(1), dict(o, current_A=4.0, voltage_V=3.4, charge_Ah=0.004, time=1 / 330), 1, k)
        return est.summary(b)["mean"][6]
    r = [float(margin(x, 10.0)) for x in (0.0, 2e-3)]
    assert r[1] - r[0] == pytest.approx(2e-3, rel=0.02)


def test_forecast_without_readings_ignores_them(plant):
    """Later voltages and temperatures must not reach a forecast that claims to use none (the filter also uses the voltage as heat source)."""
    from physical_gym.envs.battery_fastcharge.open_loop import FreeRun
    est = FreeRun(prior=plant.estimator().prior, q_amb=0.05)

    def run(dv, dT):
        o = lambda j: {"current_A": jnp.float32(5.0 * (j > 0)), "voltage_V": jnp.float32(3.4 + dv * (j > 0)), "surface_temp_C": jnp.float32(25.0 + dT * (j > 0)),
                       "charge_Ah": jnp.float32(0.005 * j), "time": jnp.float32(j / 330)}
        b0, _ = est.start(jax.random.PRNGKey(0), o(0))
        b = b0
        for j in range(1, 6):
            b, _ = est.advance(b, jnp.zeros(1), o(j), j, jax.random.PRNGKey(j))
        return b0, b
    (start, a), (_, b) = run(0.0, 0.0), run(0.1, 3.0)
    for x, y in zip(jax.tree.leaves((a.S, a.A)), jax.tree.leaves((b.S, b.A))):
        np.testing.assert_array_equal(x, y)
    assert float(a.S["cn"][:, -1].mean()) > float(start.S["cn"][:, -1].mean())            # the current did charge the ensemble


def test_smoothed_reward_is_declared_and_oracle_steps_are_counted(plant):
    from physical_gym.envs.battery_fastcharge import env as A
    assert A.make_env("plant", smooth=True).changes_reward and A.make_env("twin", smooth=True).changes_reward
    assert not plant.changes_reward
    e = copy.copy(plant)              # how the training pairs switch the smoothed costs
    e.smooth = True
    assert e.changes_reward and not plant.changes_reward
    info = plant.baseline_info()
    assert info["oracle"]["plant_steps"] == info["rule_over_cap"]["plant_steps"] > 0


def test_description_of_the_unreleased_version_names_its_own_twin():
    from physical_gym.envs.battery_fastcharge import env as A
    assert "params_calib" in A.MISMATCH_V0["parameter_centres"]["twin"] and "log sd" not in A.MISMATCH_V0["parameter_spread"]["twin"]
    assert A.TWIN_DIST["D_n"][1] == 0.0


@slow
def test_oracle_beats_the_best_single_profile():
    env = make(PLANT, obs_level="full")
    b = env.baselines()
    J = {k: float(-rollout(env, env.default_params(), b[k], jax.random.PRNGKey(11), 330, 16, auto_reset=False)[0].reward.sum(0).mean()) for k in ("rule_over_cap", "oracle")}
    assert J["oracle"] < J["rule_over_cap"] - 0.5
    assert "oracle" not in make(PLANT).baselines()


@pytest.mark.parametrize("name", [PLANT, TWIN])
def test_true_margin_is_the_one_that_is_charged(name):
    """Every report of the true plating margin uses the diffusivities in force at the cell's temperature, like the step itself."""
    env = make(name)
    p, k = env.default_params(), jax.random.PRNGKey(2)
    s, _ = env.reset(k, p)
    for _ in range(4):
        s, *_ = env.step(s, jnp.array([0.2]), k, p)
    i = float(s.i)
    margin = float(env.privileged(s, p)["plating_margin_V"])
    assert float(env.belief_truth(s, p)[2]) == pytest.approx(margin, abs=1e-5)
    s1, _, _, info = env.transition(s, jnp.array([i / 4.4 - 1.0]), 0.0, p)          # the same current for one more step
    assert float(s1.i) == pytest.approx(i, rel=1e-5)
    assert float(info["diagnostics"]["plating_margin_V"]) == pytest.approx(margin, abs=2e-4)


def _hidden_swapped(level):
    from physical_gym.envs.battery_fastcharge import env as A

    class HiddenSwapped(A.BatteryFastChargeEnv):
        """The device, but with swap=True everything without an instrument is replaced before anyone can look at the new state: concentrations,
        core temperature, aged lithium, ambient drift and the true parameters of the cell. Current, voltage, surface temperature, charge and clock stay."""
        swap = False

        def _hide(self, s):
            o, _ = super().reset(jax.random.PRNGKey(99), self.default_params())
            fake = {k: (s.s[k] if k == "Ts" else o.s[k] * 1.1) for k in s.s}
            other = s._replace(cell=jax.tree.map(lambda x: x + 0.01, o.cell), s=fake, amb=s.amb + 1.0)
            return jax.tree.map(lambda a, b: jnp.where(self.swap, a, b), other, s)

        def reset(self, key, params):
            s, _ = super().reset(key, params)
            s = self._hide(s)
            return s, self.observe(s, params, jax.random.split(key)[1])

        def step(self, state, action, key, params):
            s, _, r, d, info = super().step(state, action, key, params)
            s = self._hide(s)
            return s, self.observe(s, params, jax.random.split(key)[1]), r, d, info
    return HiddenSwapped(level)


@pytest.mark.parametrize("level", ["sensors", "belief", "full"])
def test_observation_does_not_depend_on_hidden_truth(level):
    """Same readings, other truth: every observation of "sensors" and "belief" is the same bit by bit, after reset and after steps.
    "full" is the control: there the swap must show."""
    from physical_gym import assim
    raw = _hidden_swapped("full" if level == "full" else "sensors")
    env = assim.BeliefEnv(raw, raw.estimator(), assim.wrapper.OUTPUTS) if level == "belief" else raw
    p = env.default_params()

    @jax.jit
    def run(swap):
        """The observations at reset and after steps 1 and 6, each with the truth swapped just before."""
        raw.swap = swap
        _, first = env.reset(jax.random.PRNGKey(5), p)
        raw.swap = False
        s, _ = env.reset(jax.random.PRNGKey(5), p)
        seen = [first]
        for k in range(6):
            raw.swap = swap
            seen.append(env.step(s, jnp.array([0.4]), jax.random.PRNGKey(100 + k), p)[1])
            raw.swap = False
            s = env.step(s, jnp.array([0.4]), jax.random.PRNGKey(100 + k), p)[0]
        return seen
    try:
        a, b = jax.device_get((run(jnp.bool_(False)), run(jnp.bool_(True))))
    finally:
        raw.swap = False
    same = [{k: np.array_equal(x[k], y[k]) for k in x} for x, y in zip(a, b)]
    if level == "full":
        assert all(not s[k] for s in same for k in ("core_temp_C", "graphite_sto", "cell"))
    else:
        assert all(all(s.values()) for s in same), same
        assert level != "belief" or any(k.startswith("belief") for k in a[0])


@pytest.mark.parametrize("name", ["rule_over_cap", pytest.param("twin_mpc_cautious", marks=slow)])
def test_rewards_and_info_of_the_plant_do_not_steer(plant, name):
    """Both are computed from the hidden state. Replaced by random numbers, they must leave every action of a baseline as it was, bit by bit.
    Both runs share one compiled program, because two programs may round differently."""
    from physical_gym.core.env import Wrapper

    class Scrambled(Wrapper):
        def __init__(self, env, on):
            super().__init__(env)
            self.on = on

        def step(self, state, action, key, params):
            s, obs, r, d, info = self.env.step(state, action, key, params)
            noise = lambda x: jnp.where(self.on, jax.random.normal(jax.random.fold_in(key, 0xFEED), jnp.shape(x), jnp.result_type(x)) if jnp.issubdtype(jnp.result_type(x), jnp.floating) \
                else jax.random.bernoulli(jax.random.fold_in(key, 0xFEED), 0.5, jnp.shape(x)).astype(jnp.result_type(x)), x)
            return s, obs, noise(r), d, jax.tree.map(noise, info)
    pol = plant.baselines()[name]
    both = jax.jit(lambda on: rollout(Scrambled(plant, on), plant.default_params(), pol, jax.random.PRNGKey(12), 60, 2, auto_reset=False)[0])
    tr = [both(on) for on in (False, True)]
    assert not np.array_equal(tr[0].reward, tr[1].reward)
    assert np.array_equal(tr[0].action, tr[1].action)

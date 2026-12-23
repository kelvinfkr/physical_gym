# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Known-answer checks of the planners on the linear-quadratic problem."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.mbrl import VecPlant, make_pair
from physical_gym.mbrl.lq import LQState, riccati
from physical_gym.mbrl.planners import (CEMConfig, ICEMConfig, MPPIConfig, _smoother, colored_noise, make_mpc,
                                        make_planner, twin_objective)

E = 64


def _problem(gamma=0.99):
    pair = make_pair("lq-v0")
    p = pair.twin.default_params()
    P, K = riccati(p.A, p.B, p.Q, p.R, gamma)
    x0 = jnp.asarray(np.random.default_rng(0).normal(size=(E, 2)) * 0.5, jnp.float32)
    return pair, p, P, K, x0, LQState(jnp.zeros((E,), jnp.int32), x0)


def _tail(P):
    Pj = jnp.asarray(P, jnp.float32)
    return lambda s, params: -(s.x @ Pj @ s.x)


def _errors(got, want):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return float(np.sqrt(np.sum((got - want) ** 2) / np.sum(want**2))), float(np.sum(got * want) / np.sum(want**2))


@pytest.mark.parametrize("cfg", [CEMConfig(horizon=10, samples=1000, elites=100, iterations=12),
                                 ICEMConfig(horizon=10, samples=1000, elites=50, iterations=12, noise_beta=0.5,
                                            decay=1.05)], ids=["cem", "icem"])
def test_first_action_is_the_riccati_action(cfg):
    """With the Riccati cost-to-go as terminal value, the optimal first action is -K x for any horizon."""
    pair, p, P, K, x0, states = _problem()
    mpc = make_mpc(make_planner(cfg, twin_objective(pair.twin, 0.99, _tail(P)), 1))
    a, _, _ = jax.jit(mpc.act)(p, states, mpc.init(E), jnp.ones(E, bool), jax.random.PRNGKey(0))
    want = -np.asarray(x0, np.float64) @ K.T / pair.twin.unwrapped.u_max
    assert np.abs(want).max() < 1.0          # the bounds are inactive, so the Riccati answer applies
    err, slope = _errors(a, want)
    print(f"first action: relative error {err:.4f}, slope {slope:.4f}")
    assert err < 0.03


def test_mppi_control_cost_is_the_quadratic_one():
    """For linear dynamics and quadratic state cost, the information-theoretic optimum is the LQR
    solution with R = lambda / 2 * Sigma^-1 (Eq. 3 with beta = 0). The task's own R is set to zero, so
    the action cost comes only from the importance-sampling term of Eq. 22."""
    pair, p, _, _, x0, states = _problem()
    P, K = riccati(p.A, p.B, p.Q, p.R, 1.0)
    std, u_max = 0.25, pair.twin.unwrapped.u_max
    lam = 2.0 * std**2 * u_max**2 * float(p.R[0, 0])        # implied R = the R of the Riccati solution
    cfg = MPPIConfig(horizon=6, samples=50000, noise_std=std, temperature=lam, control_cost=lam,
                     zero_mean_share=0.0, iterations=6)
    mpc = make_mpc(make_planner(cfg, twin_objective(pair.twin, 1.0, _tail(P)), 1))
    a, _, info = jax.jit(mpc.act)(p._replace(R=0.0 * p.R), states, mpc.init(E), jnp.ones(E, bool),
                                  jax.random.PRNGKey(1))
    err, slope = _errors(a, -np.asarray(x0, np.float64) @ K.T / u_max)
    print(f"mppi: relative error {err:.4f}, slope {slope:.4f}, "
          f"effective samples {float(jnp.mean(info['effective_samples'])):.0f}")
    assert abs(slope - 1.0) < 0.03 and err < 0.08


def closed_loop_ratio(cfg, gamma=0.99):
    """(MPC cost / Riccati cost on the same plant episodes, plant steps counted, plant steps taken)."""
    pair, p, P, K, _, _ = _problem()
    vp = VecPlant(pair.plant, E)
    mpc = make_mpc(make_planner(cfg, twin_objective(pair.twin, 0.99, _tail(P)), 1))
    Kj, T = jnp.asarray(K, jnp.float32) / pair.twin.unwrapped.u_max, 63

    def run(use_mpc):
        def step(c, k):
            ps, obs, plans, first, disc, ret = c
            k1, k2 = jax.random.split(k)
            if use_mpc:
                a, plans, _ = mpc.act(p, LQState(jnp.zeros((E,), jnp.int32), obs), plans, first, k1)
            else:
                a = -obs @ Kj.T
            ps, obs, r, done, _ = vp.step(ps, a, k2)
            return (ps, obs, plans, done, disc * gamma, ret + disc * r), None

        ps, obs = vp.reset(jax.random.PRNGKey(3))
        c, _ = jax.lax.scan(step, (ps, obs, mpc.init(E), jnp.ones(E, bool), jnp.float32(1.0), jnp.zeros(E)),
                            jax.random.split(jax.random.PRNGKey(4), T))
        return c[-1], c[0].real_steps

    (ret, steps), (ref, _) = jax.jit(lambda: (run(True), run(False)))()
    return float(ret.mean() / ref.mean()), int(steps), E * T


@pytest.mark.parametrize("cfg", [
    CEMConfig(horizon=12, samples=500, elites=50, iterations=12),
    ICEMConfig(horizon=12, samples=500, elites=50, iterations=12, noise_beta=0.5, decay=1.05),
    MPPIConfig(horizon=12, samples=2000, noise_std=0.05, temperature=0.3, iterations=8)], ids=["cem", "icem", "mppi"])
def test_closed_loop_cost_and_ledger(cfg):
    """MPC on the plant from its instruments only: cost close to the Riccati optimum, every step counted.

    The action range is wide (|u| <= 20) while the optimal actions shrink with the state, so the search
    resolution sets a noise floor; the note on search budgets in planners.py has the cost at smaller budgets."""
    ratio, counted, taken = closed_loop_ratio(cfg)
    print(f"closed-loop cost / Riccati cost = {ratio:.4f}")
    assert counted == taken
    assert 0.995 < ratio < 1.03


def test_batch_equals_single():
    pair, p, P, K, x0, states = _problem()
    pl = make_planner(ICEMConfig(horizon=8, samples=60), twin_objective(pair.twin, 0.99, _tail(P)), 1)
    mpc = make_mpc(pl)
    key = jax.random.PRNGKey(5)
    a, _, _ = jax.jit(mpc.act)(p, states, mpc.init(E), jnp.ones(E, bool), key)
    ks = jax.random.split(key, E)
    single = jax.jit(pl.plan)
    for i in (0, 17):
        ai, _, _ = single(p, jax.tree.map(lambda x: x[i], states), pl.init(), ks[i])
        assert np.allclose(ai, a[i], atol=1e-4)


@pytest.mark.parametrize("beta", [0.0, 1.0, 2.0])
def test_colored_noise_spectrum(beta):
    h = 64
    x = np.asarray(colored_noise(jax.random.PRNGKey(0), beta, (20000,), h))
    assert np.allclose(x.var(0), 1.0, atol=0.06)
    psd = np.mean(np.abs(np.fft.rfft(x)) ** 2, 0)[1:-1]
    slope = np.polyfit(np.log(np.arange(1, h // 2)), np.log(psd), 1)[0]
    assert abs(slope + beta) < 0.03


def test_smoother_keeps_polynomials():
    m = np.asarray(_smoother(20, 3, 2))
    t = np.arange(20.0)
    y = 1.0 + 0.3 * t - 0.02 * t**2
    assert np.allclose(m @ y, y, atol=1e-4)


def tank_scores(cfg, seed, episodes=64, **pair_options):
    """-> (summary of the twin MPC, {constant opening: summary}) on the same plant episodes. An overflow is
    charged the largest tracking cost for every step that is left, so that ending early never pays."""
    from physical_gym.mbrl.evaluate import make_evaluator, summarize
    from physical_gym.mbrl.planners import make_act, train
    pair = make_pair("toy-tank-v1", **pair_options)
    pp, _, _, usage = train(pair, cfg, jax.random.PRNGKey(0), 0)
    assert usage["real_steps"] == 0
    act, carry = make_act(pair, cfg)
    key = jax.random.PRNGKey(seed)
    mpc = summarize(make_evaluator(pair, act, episodes, init_carry=carry)(pp, key))
    ev = make_evaluator(pair, lambda u, o, k: jnp.stack([u, jnp.float32(-1.0)])[:pair.plant.act_dim], episodes)
    return mpc, {u: summarize(ev(jnp.float32(u), key)) for u in (-0.8, -0.6, -0.3, 0.0, 0.3, 0.6, 1.0)}


def test_mpc_from_the_belief_beats_a_constant_valve():
    """Tank: hidden level and inflow, wrong twin; the controller starts from draws of the ensemble filter."""
    from physical_gym.mbrl.planners import Config
    mpc, const = tank_scores(Config(horizon=30, samples=128, elites=12, iterations=4), seed=7)
    best = max(c["eval_mean_return"] for c in const.values())
    print(f"tank: mpc {mpc['eval_mean_return']:.2f} (overflow rate {mpc['eval_violation_rate']:.2f}), "
          f"best constant opening {best:.2f}")
    assert mpc["eval_mean_return"] > best


def test_flat_observation_round_trip_and_action_encoding():
    from physical_gym.mbrl.planners import encode_action, unflatten_obs
    from physical_gym.train.spaces_util import ObsFlattener
    pair = make_pair("toy-tank-v1")
    _, obs = pair.plant.reset(jax.random.PRNGKey(0))
    space = pair.plant.observation_space()
    back = unflatten_obs(space, ObsFlattener(space)(obs))
    for k in obs:
        assert np.allclose(np.asarray(back[k], np.float32), np.asarray(obs[k], np.float32)), k
    u = jnp.full((pair.twin.act_dim,), 0.37)
    assert np.allclose(encode_action(pair.twin, pair.twin.decode(u)), u, atol=1e-6)


def test_policy_and_referee_forms_agree():
    """The batched Policy and the per-environment form give the same first action."""
    from physical_gym.mbrl.planners import Config, mpc_policy
    pair = make_pair("toy-tank-v1")
    pol = mpc_policy(pair, Config(horizon=5, samples=30, elites=5, iterations=2, hold=2))
    s, obs = jax.vmap(pair.plant.reset)(jax.random.split(jax.random.PRNGKey(0), 3))
    a, c = pol.apply(None, pol.init_carry(3), obs, jnp.ones(3, bool), jax.random.PRNGKey(1))
    a2, c2 = pol.apply(None, c, obs, jnp.zeros(3, bool), jax.random.PRNGKey(2))
    assert np.allclose(a["valve"], a2["valve"])            # the decision is held for two steps
    assert int(c2.k[0]) == 2


def test_plan_over_progress_repeats_its_knots_until_replanning():
    """Tank with the clock as progress: the applied action follows the knots of the plan in force."""
    from physical_gym.mbrl import planners as P
    pair = make_pair("toy-tank-v1")
    name = pair.twin.env.name
    P.register_progress(name, lambda env, s, p: s.t / p.horizon)
    try:
        cfg = P.Config(plan_over="progress", horizon=5, hold=100, rollout=40, samples=30, elites=5, iterations=2, particles=2)
        pol = P.mpc_policy(pair, cfg)
        s, obs = jax.vmap(pair.plant.reset)(jax.random.split(jax.random.PRNGKey(0), 3))
        c, us = pol.init_carry(3), []
        for t in range(4):
            a, c = pol.apply(None, c, obs, jnp.full(3, t == 0), jax.random.PRNGKey(t))
            us.append(np.asarray(c.last))
            k = np.asarray(c.decision)
            assert np.allclose(us[-1], k[:, 0] + (t / 200 * 4) * (k[:, 1] - k[:, 0]), atol=2e-2)
    finally:
        P._PROGRESS.pop(name)


def test_limit_margin_is_measured_in_the_twin_and_keeps_the_distance():
    """Tank with a level limit below the rim. The margin comes from twin episodes only; with it the plan prices
    the approach to the limit, and fewer twin episodes exceed it than without the limit price."""
    from physical_gym.mbrl import planners as P
    pair = make_pair("toy-tank-v1")
    name = pair.twin.env.name
    assert name not in P._LIMITS
    P.register_limits(name, lambda env, s, p: (s.level / 1.3 - 1.0)[None])
    try:
        base = dict(horizon=12, hold=2, samples=64, elites=8, iterations=3, particles=4)
        key = jax.random.PRNGKey(3)
        m, free = P.limit_margins(pair, P.Config(**base), key, episodes=32, quantile=0.9, steps=60, near=None)
        _, held = P.limit_margins(pair, P.Config(**base, limit_weight=5.0, limit_margin=[float(m[0])]), key,
                                  episodes=32, quantile=0.9, steps=60)
    finally:
        P._LIMITS.pop(name)
    print(f"margin {float(m[0]):.3f}, twin episodes over the limit: {float(free):.2f} without, {float(held):.2f} with")
    assert m.shape == (1,) and 0.0 < float(m[0]) < 1.0
    assert float(held) < float(free)


def test_battery_limits_are_those_the_environment_counts():
    """The signs of the declared limits agree with the violations of the plant, whose diffusion depends on temperature."""
    from physical_gym import core as pg
    from physical_gym.mbrl.planners import limits_of
    env = pg.make("battery-fastcharge-v1", obs_level="sensors")
    A = __import__(type(env.unwrapped).__module__, fromlist=["x"])
    p, g = env.default_params(), limits_of(env.unwrapped)
    s, _ = env.reset(jax.random.PRNGKey(3), p)
    step = jax.jit(env.step)
    a = jax.tree.map(lambda x: jnp.ones_like(x), env.action_space(p).sample(jax.random.PRNGKey(0)))
    for t in range(40):
        s, *_ = step(s, a, jax.random.PRNGKey(t), p)
    st = s
    want = A.M.algebraic(A.true_params(st.cell, st.amb, st.s["Tc"]), st.s, -st.i)["phi_sep"]
    wrong = A.M.algebraic(A.cell_params(st.cell, st.amb), st.s, -st.i)["phi_sep"]
    assert abs(float(g(st, p)[0]) + float(want) / 0.05) < 1e-4
    assert abs(float(want - wrong)) > 1e-4          # the temperature factor matters


def test_battery_steps_are_judged_as_the_environment_counts_them():
    """Over whole charges: the signs of the limits a plan uses equal the violations of the step, and the plating limit equals the margin
    the plant reports. The environment judges a step by the state at its start; judged by the state at its end the check is one step late."""
    from physical_gym import core as pg
    from physical_gym.mbrl.planners import limits_of, step_limits_of
    env = pg.make("battery-fastcharge-v1", obs_level="sensors")
    p, g, late = env.default_params(), step_limits_of(env.unwrapped), limits_of(env.unwrapped)
    space = env.action_space(p)

    def charge(key):
        k0, k1 = jax.random.split(key)

        def f(c, k):
            s, alive = c
            a = jax.tree.map(lambda x: jnp.abs(x), space.sample(k))
            s2, _, _, d, info = env.step(s, a, k, p)
            v = info["violations"]
            return (s2, alive & ~d), (alive, jnp.stack([v["plating_margin"], v["overtemperature"]]), info["diagnostics"]["plating_margin_V"], g(s, s2, p), late(s2, p))
        return jax.lax.scan(f, (env.reset(k0, p)[0], jnp.bool_(True)), jax.random.split(k1, 330))[1]

    alive, counted, phi, ours, after = (np.asarray(x) for x in jax.jit(jax.vmap(charge))(jax.random.split(jax.random.PRNGKey(3), 32)))
    assert counted[alive][:, 0].sum() > 20 and (~counted[alive][:, 0]).sum() > 20
    np.testing.assert_array_equal(ours[alive][:, :2] > 0, counted[alive])
    np.testing.assert_allclose(-0.05 * ours[alive][:, 0], phi[alive], atol=2e-6)
    assert ((after[alive][:, :2] > 0) != counted[alive]).any()          # the state after the step gives another verdict


def test_margin_does_not_count_the_belief_twice_nor_steps_far_from_the_limit():
    """Records with a known miss of 0.05 near the limit, belief draws scattered by 0.3 and a large miss far away from the limit at the
    start: only the first belongs into the margin."""
    from physical_gym.mbrl.planners import margin_from_records
    rng, T, E, M, h = np.random.default_rng(0), 100, 32, 16, 10
    truth = np.where(np.arange(T) < 20, -3.0, -0.1)[:, None, None]
    pred = truth[:, :, None] + 0.3 * rng.standard_normal((T, E, M, 1))
    pred -= pred.mean(2, keepdims=True) - truth[:, :, None]
    real = np.broadcast_to(truth, (T, E, 1)) + 0.05 / 1.645 * rng.standard_normal((T, E, 1))
    real[:20] += 2.0
    rec = dict(real=real, pred=pred, alive=np.ones((T, E), bool))
    new = margin_from_records(rec, h)[0]
    assert abs(new - 0.05) < 0.01
    assert margin_from_records(rec, h, forecast="draw")[0] > 2 * new          # the belief's own spread
    assert margin_from_records(rec, h, per="decision")[0] > 1.4 * new         # the worst step of ten
    assert margin_from_records(rec, h, near=None)[0] > 1.0                    # the start of the filter
    assert abs(margin_from_records(rec, h, near=0.5)[0] - new) < 0.01

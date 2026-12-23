# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Environment boundaries and reconstruction reports."""
import importlib
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym as pg
from physical_gym import assim, core
from physical_gym.assim.protocol import dense_records
from physical_gym.envs.entry import limit

KEY = jax.random.PRNGKey(3)


def balloon(monkeypatch):
    from physical_gym.envs.loon_balloon import env as L
    e = L.LoonBalloonEnv()
    monkeypatch.setattr(e, "truth", lambda *args: jnp.zeros(2))
    monkeypatch.setattr(e, "_read", lambda s, *args: (s, {}))
    p = e.default_params()
    z, t = jnp.log(10000.0), jnp.float32(210)
    b = L.B.State(L.B.n_air_at(z, t, L.B.T_TROPICS, L.VEH), t, jnp.float32(0), z, jnp.float32(0), jnp.float32(0))
    return e, L.State(b, p.veh, p.dT, L.B.T_TROPICS, p.station, p.day, None, None, jnp.zeros(2), 500., z, jnp.int32(0)), p


def test_balloon_charges_requested_duty(monkeypatch):
    e, s, p = balloon(monkeypatch)
    _, _, reward, _, info = e.step(s, jnp.array([-1.]), KEY, p)
    assert 0 <= info["pump_duty_used"] < info["pump_duty"]
    np.testing.assert_allclose(info["costs"]["pump"], 0.02 * info["pump_duty"])
    np.testing.assert_allclose(reward, 1 - info["costs"]["pump"])


def test_instrument_noise_sets_likelihood(monkeypatch):
    from physical_gym.envs.loon_balloon.env import VEH
    e, s, p = balloon(monkeypatch)
    obs = dict(position=jnp.zeros(2), wind=jnp.zeros(2), pressure=jnp.exp(s.b.lnp) / 100, superpressure=s.dp,
               gas_temperature=s.b.t_gas, charge=s.b.charge / VEH.batt_wh)
    base = e.log_likelihood(obs, s, p)
    for k, sd in dict(position=jnp.array([0.01, 0]), wind=jnp.array([0.3, 0]), pressure=0.1, superpressure=20.).items():
        score = e.log_likelihood({**obs, k: obs[k] + sd}, s, p)
        np.testing.assert_allclose(score - base, -0.5, atol=2e-4)


@pytest.mark.parametrize("width", [-1., np.nan, np.inf])
def test_smoothing_width_must_be_finite_and_nonnegative(width):
    with pytest.raises(ValueError, match="smooth_edge_km"):
        core.make("loon-balloon-v2", smooth_edge_km=width)


def test_blind_randomization_seals_parameters():
    def tune():
        env, p = pg.make("toy-tank-v1", randomize=True)
        _, s = env.reset(KEY, p)
        env.step(KEY, s, {"valve": 0.5, "measure": 0}, p)
        return s.params.max_outflow
    with pytest.raises(AssertionError, match="hidden"):
        assim.assert_blind_choice(tune)


def test_magnetics_require_valid_channels_and_one_step_delay():
    from physical_gym.envs.tokamak.estimator import MagneticEstimator

    class Checked(Exception):
        pass

    def update(rc, prior, observed, mask):
        np.testing.assert_array_equal(mask, [True, False, False, False, False, False, False])
        raise Checked

    ctl = SimpleNamespace(env=SimpleNamespace(n_meas=7), update=update)
    est = SimpleNamespace(ctl=ctl, rc=None, dt_s=1.)
    b = dense_records(jnp.ones(7), 1., True, t=2., delay_s=1.)
    b = b._replace(sensor_id=b.sensor_id.at[1].set(-1), quality=b.quality.at[2].set(0), observation_error=b.observation_error.at[3].set(0),
                   arrived_at=b.arrived_at.at[4].set(3), observed_at=b.observed_at.at[5].set(0).at[6].set(2))
    with pytest.raises(Checked):
        MagneticEstimator.update(est, SimpleNamespace(b=SimpleNamespace(k=2)), b)


def test_policy_uses_existing_reconstruction():
    from physical_gym.envs.loon_balloon.policies import with_estimator
    est = SimpleNamespace(init=lambda k: jnp.int32(0), predict=lambda b, *a: b, update=lambda b, *a: (b + 1, {}),
                          entries=lambda b: {"vehicle": b})
    pol = with_estimator(core.as_policy(lambda k, o: o["vehicle"][:, None]), est)
    for obs, expected in (({"vehicle": jnp.array([7])}, 7), ({"wind": jnp.zeros((1, 2))}, 1)):
        a, _ = jax.jit(pol.apply)(None, pol.init_carry(1), obs, jnp.ones(1, bool), KEY)
        assert a[0, 0] == expected


def test_balloon_scale_selects_bounded_view():
    e, p = pg.make("loon-balloon-v2", obs="belief", scale=(1.,) * 6)
    assert e.observation_space(p)["belief_bounded"].shape == (12,)
    with pytest.raises(ValueError, match="scale"):
        pg.make("loon-balloon-v2", obs="belief", scale=0.)


@pytest.mark.parametrize("name", ["battery-fastcharge-v1", "tokamak-v2"])
def test_fixed_priors_reject_twin_params(name):
    with pytest.raises(ValueError, match="twin_params"):
        assim.make(name, obs="belief", twin_params=())


def test_replanning_period_override(monkeypatch):
    from physical_gym.envs.battery_fastcharge import planner as P
    from physical_gym.envs.battery_fastcharge.estimator import FilterBelief
    monkeypatch.setattr(P, "descend", lambda cost, theta, *args: (0, theta + 1))
    pol = P.belief_planner(np.zeros(P.N_KNOTS), {"every": 3})
    x = jnp.ones(1)
    b = FilterBelief(x[:, None], x[:, None], jnp.ones(1, jnp.int32), x, x, x)

    def play(pp):
        return pol.apply(pp, pol.init_carry(1), (dict(charge_Ah=x, time=x), b), x > 2, KEY)[1].theta
    assert (play(None) == 0).all() and (play({"every": 1}) == 1).all()
    assert (jax.jit(play)({"every": 1}) == 1).all()
    for bad in (0, -2, 1.5):
        with pytest.raises(ValueError, match="every"):
            play({"every": bad})


@pytest.mark.parametrize("name,high", [("CartPole-v1", 1), ("MountainCar-v0", 2), ("Acrobot-v1", 2)])
def test_classic_choices_use_nearest_action(name, high):
    e, p = pg.make(name)
    _, s = e.reset(KEY, p)
    np.testing.assert_array_equal(e.step(KEY, s, high + 1, p)[0], e.step(KEY, s, high, p)[0])


def test_choice_bounds_and_rounding():
    sp = core.Tuple([core.Discrete(3, start=4), core.MultiDiscrete([2, 4, 3])])
    a, b = jax.jit(lambda x: limit(sp, (0, x)))(jnp.array([-1., 1.8, 6.]))
    assert a == 4
    np.testing.assert_array_equal(b, [0, 2, 2])


def test_gym_rejects_invalid_choices():
    pytest.importorskip("gymnasium")
    from physical_gym.compat import GymnasiumEnv, GymnasiumVectorEnv
    for env, action in [(GymnasiumEnv("CartPole-v1"), 2), (GymnasiumVectorEnv("CartPole-v1", 2), [0, -1])]:
        env.reset(seed=0)
        with pytest.raises(ValueError, match="action"):
            env.step(action)


def test_partial_reset_limits_parameter_changes():
    pytest.importorskip("gymnasium")
    from physical_gym.compat import GymnasiumVectorEnv
    mask = np.array([True, False])
    env = GymnasiumVectorEnv("Pendulum-v1", 2, autoreset_mode="disabled", batched_params=True)
    env.reset(seed=0)
    env.reset(options={"reset_mask": mask, "params": env.params._replace(max_steps=jnp.array([1, 1]), max_torque=jnp.ones(2))})
    np.testing.assert_array_equal(env.action_space.high, [[1.], [2.]])
    np.testing.assert_array_equal(env.step(np.zeros((2, 1)))[3], mask)
    shared = GymnasiumVectorEnv("Pendulum-v1", 2)
    shared.reset(seed=0)
    with pytest.raises(ValueError, match="params"):
        shared.reset(options={"reset_mask": mask, "params": shared.params._replace(max_steps=1)})


def test_vector_bounds_follow_each_pendulum():
    from physical_gym.compat import ClipAction, RescaleAction
    v, p = pg.make_vec("Pendulum-v1", 2, batched_params=True, autoreset_mode="disabled")
    p = p._replace(max_torque=jnp.array([1., 2.]))
    np.testing.assert_array_equal(v.action_space(p).high, [[1.], [2.]])
    np.testing.assert_array_equal(v.sample_action(KEY, p), jax.vmap(v.env.sample_action)(v.keys(KEY), p))
    _, s = v.reset(KEY, p)
    for wrapped, a in ((ClipAction(v), 3.), (RescaleAction(v), 1.)):
        info = wrapped.step(KEY, s, jnp.full((2, 1), a), p)[-1]
        np.testing.assert_allclose(info["costs"]["torque"], [0.001, 0.004])


def test_export_stops_charging_at_first_end(tmp_path):
    e = core.make("toy-tank-v1")
    p = e.default_params()._replace(horizon=jnp.int32(1))
    policy = lambda key, obs: {"valve": jnp.full(1, 0.5), "measure": jnp.ones(1, jnp.int32)}
    core.export_rollout(e, p, policy, KEY, 2, 1, tmp_path, stop_at_done=False)
    _, _, series, events = core.load_rollout(tmp_path)
    assert series["info/costs/measurement"][1] == series["action/measure"][1] == 0
    assert [(e["type"], e["step"]) for e in events] == [("measurement", 1), ("truncated", 1)]


def reconstruction(monkeypatch, *, empty=False, record_fn=None, num_steps=1, train_envs=3, **options):
    scoring = importlib.import_module("physical_gym.assim.evaluate")

    def record(env, p, est, pol, key, n, *args):
        y = jnp.full((2, n, 1), 1. if n == 3 else 2.)
        std = jnp.ones_like(y).at[1].set(3.)
        alive = jnp.ones((2, n), bool).at[1].set(~jnp.bool_(empty))
        return dict(x=y, mean=y, std=std, alive=alive, truth=y, stats={"n_used": jnp.ones((1, n))})
    monkeypatch.setattr(scoring, "_record", record_fn or record)
    monkeypatch.setattr(scoring, "_ridge", lambda x, y, w, test, *a: (test[..., :1], jnp.ones(1), y[0, 0]))
    fields = [SimpleNamespace(name="level", unit="m", kind="state")]
    return scoring.evaluate_reconstruction(None, None, SimpleNamespace(fields=fields), policy=(), truth=lambda s, p: s,
                                           num_steps=num_steps, num_envs=2, train_envs=train_envs, bootstrap=4, **options)


def test_diagnostics_skip_warmup_and_empty_batches(monkeypatch):
    counts = iter([0, 1, 1, 1])

    def record(*args):
        y = jnp.ones((3, 1, 1))
        stats = dict(n_used=jnp.array([[1], [next(counts)]]), nis=jnp.array([[99.], [2.]]))
        return dict(x=y, mean=y, std=y, alive=jnp.ones((3, 1), bool), truth=y, stats=stats)

    with jax.disable_jit():
        out = reconstruction(monkeypatch, record_fn=record, num_steps=2, train_envs=2, batch=1, warmup=2)
    assert out["stats"]["nis"] == 2 and out["stats"]["n_used"] == 0.5


def test_diagnostics_weight_records_and_keep_components():
    from physical_gym.assim.evaluate import _diagnostics
    stats = dict(n_used=jnp.array([[0, 1, 3], [1, 1, 1]]), nis=jnp.array([[np.nan, 2., 6.], [0., 0., 0.]]),
                 innovation=jnp.arange(12).reshape(2, 3, 2))
    out = _diagnostics(stats, jnp.array([[True] * 3, [False] * 3]))
    assert out["nis"] == 5
    np.testing.assert_array_equal(out["innovation"], [2, 3])


def test_reconstruction_reports_mean_deviation_and_test_spread(monkeypatch):
    out = reconstruction(monkeypatch)
    assert out["mean_std"][0] == 2 and out["truth_sd"][0] == 0
    np.testing.assert_array_equal(out["ci95"]["truth_sd"], np.zeros((2, 1)))


def test_reconstruction_needs_live_samples(monkeypatch):
    for warmup in (1, 2):
        with pytest.raises(ValueError, match="warmup"):
            reconstruction(monkeypatch, empty=True, warmup=warmup)


def test_fixed_box_bounds():
    i = core.Box(16777217, 16777217, (), jnp.int32)
    assert i.sample(KEY) == 16777217 and i.contains(16777217) and not i.contains(16777216)
    b = core.Box([False, True], [False, True], (2,), jnp.bool_)
    assert not b.contains([True, False])
    np.testing.assert_array_equal(jax.vmap(b.sample)(jax.random.split(KEY, 4)), [[False, True]] * 4)


def test_zero_ignitions_blocks_guidance():
    e = core.make("rocket-landing-twin-v2", max_ignitions=0)
    s, _ = e.reset(KEY, e.default_params())
    s = s._replace(av=s.av._replace(pos=s.av.pos.at[2].set(3000.)))
    _, av, _ = e._autopilot(s, jnp.ones(4))
    assert not av.lit and av.n_ign == 0


def test_ensemble_needs_two_members():
    with pytest.raises(ValueError, match="members"):
        pg.make("toy-tank-v1", obs="belief", estimator_options={"members": 1})


def test_observe_preserves_inner_history():
    e = core.AutoReset(core.History(core.make("Pendulum-v1"), 2))
    p = e.default_params()
    s, obs = e.reset(KEY, p)
    np.testing.assert_array_equal(e.observe(s, p, KEY), obs)


def test_device_infos_mark_final_rows():
    pytest.importorskip("gymnasium")
    from physical_gym.compat import GymnasiumVectorEnv
    e = GymnasiumVectorEnv("Pendulum-v1", 2, output="jax", autoreset_mode="same_step", max_episode_steps=1)
    e.reset(seed=0)
    info = e.step(jnp.zeros((2, 1)))[-1]
    assert info["_final_info"].all() and not info["_costs"].any()
    assert info["final_info"]["_costs"].all() and isinstance(info["final_info"]["costs"]["angle"], jax.Array)


def test_stack_keeps_a_reconstruction_only_view():
    from physical_gym.correction import readings
    from physical_gym.train.spaces_util import ObsFlattener
    space = core.Dict({"belief_mean": core.Box(-1., 1., (1,))})
    flat = ObsFlattener(readings(space))
    np.testing.assert_array_equal(flat(readings({"belief_mean": jnp.ones(1)})), [1.])


def test_seeker_stays_inside_pressure_range():
    from physical_gym.envs.loon_balloon import policies as P
    z = jnp.zeros((1, 1, len(P.GZ)))
    obs = dict(column_wind=jnp.stack([z, z], -1), column_uncertainty=z, position=jnp.zeros((1, 2)), pressure=jnp.array([50.]))
    a, _ = P.station_seeker(trust=True).apply(None, (), obs, jnp.ones(1, bool), KEY)
    assert a[0, 0] == 1.

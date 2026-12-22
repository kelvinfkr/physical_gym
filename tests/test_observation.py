# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.core import (AutoReset, SensorSpec, WithPrivileged, sensor_init, sensor_read,
                               sensor_update)
from physical_gym.envs.toy_tank.plant import TankEnv

K = jax.random.PRNGKey


def _expected(t, period, delay):
    s = [k for k in range(0, t - delay + 1) if k % period == 0]
    return (s[-1], t - s[-1]) if s else (None, 0)


@pytest.mark.parametrize("period,delay", [(3, 2), (1, 0), (2, 3), (4, 0)])
def test_sensor_sample_delay_hold_exact(period, delay):
    spec = SensorSpec(period=period, delay=delay)
    ss = sensor_init(spec)
    upd = jax.jit(lambda ss, t: sensor_update(ss, spec, t, 10.0 * t, K(0)))
    for t in range(15):
        ss = upd(ss, t)
        r = sensor_read(ss, t)
        s_exp, age = _expected(t, period, delay)
        if s_exp is None:
            assert not bool(r.valid) and float(r.value) == 0.0
        else:
            assert bool(r.valid) and float(r.value) == 10.0 * s_exp and int(r.age) == age


def test_on_demand_and_dropout():
    spec = SensorSpec(period=0, delay=1)  # only on demand
    ss = sensor_init(spec)
    ss = sensor_update(ss, spec, 0, 1.0, K(0))
    ss = sensor_update(ss, spec, 1, 2.0, K(1), demand=True)
    assert not bool(sensor_read(ss, 1).valid)
    ss = sensor_update(ss, spec, 2, 3.0, K(2))
    r = sensor_read(ss, 2)
    assert bool(r.valid) and float(r.value) == 2.0 and int(r.age) == 1
    lost = sensor_update(sensor_init(SensorSpec(1, 0)), SensorSpec(1, 0), 0, 5.0, K(3), dropout=1.0)
    assert not bool(sensor_read(lost, 0).valid)


def test_tank_age_valid_and_levels():
    env = TankEnv("sensors_ideal", period=3, delay=2)
    p = env.default_params()
    s, o = env.reset(K(0), p)
    assert float(o["level_valid"]) == 0.0 and float(o["level_age"]) == 0.0
    levels = [float(s.level)]
    step = jax.jit(env.step)
    for t in range(1, 12):
        s, o, r, d, info = step(s, {"valve": 0.3, "measure": 0}, K(t), p)
        levels.append(float(s.level))
        s_exp, age = _expected(t, 3, 2)
        if s_exp is None:
            assert float(o["level_valid"]) == 0.0
        else:
            assert float(o["level_valid"]) == 1.0
            assert float(o["level"]) == pytest.approx(levels[s_exp], abs=1e-7)  # no noise: exact
            assert float(o["level_age"]) == age * env.dt_s
    sp = env.observation_space(p)
    assert sp["level_age"].meta["role"] == "age" and sp["level_valid"].meta["of"] == "level"


def test_obs_level_switch_same_dynamics():
    p = TankEnv().default_params()
    outs = {}
    for lvl in ("full", "sensors_ideal", "sensors"):
        env = TankEnv(lvl, period=2, delay=1)
        s, o = env.reset(K(5), p)
        for t in range(6):
            s, o, *_ = env.step(s, {"valve": 0.2, "measure": t % 2}, K(t), p)
        outs[lvl] = (s, o)
        assert bool(env.observation_space(p).contains(o))
    assert set(outs["full"][1]) == {"level", "inflow", "leak", "time"}
    assert "level_age" in outs["sensors"][1]
    # the hidden dynamics do not depend on the observation track
    np.testing.assert_allclose(outs["full"][0].level, outs["sensors"][0].level)
    # noise only on the "sensors" track
    assert float(outs["sensors_ideal"][1]["level"]) != float(outs["sensors"][1]["level"])
    with pytest.raises(ValueError):
        TankEnv("bogus")


def test_measurement_action_cost_and_likelihood():
    env = TankEnv("sensors", period=0, delay=0)
    p = env.default_params()
    s, o = env.reset(K(0), p)
    s, o, r, d, info = env.step(s, {"valve": 0.0, "measure": 1}, K(1), p)
    assert float(info["costs"]["measurement"]) == pytest.approx(float(p.measure_cost))
    assert float(o["level_valid"]) == 1.0 and bool(info["reported"])
    ll = env.log_likelihood(o, s, p)
    assert np.isfinite(float(ll)) and float(ll) != 0.0


def test_privileged_wrapper_keeps_obs():
    env = TankEnv("sensors")
    p = env.default_params()
    w = AutoReset(WithPrivileged(env))
    plain = AutoReset(env)
    s, o = w.reset(K(0), p)
    s2, o2 = plain.reset(K(0), p)
    a = {"valve": 0.5, "measure": 0}
    _, o, _, _, info = w.step(s, a, K(1), p)
    _, o2, _, _, info2 = plain.step(s2, a, K(1), p)
    for k in o:
        np.testing.assert_array_equal(o[k], o2[k])
    assert info["privileged"].shape == (4,) and "privileged" not in info2
    assert "leak" not in o  # hidden parameter stays out of the sensors track


def test_tank_log_likelihood_report_events():
    """Cover actual report/no-report x particle report/no-report and delayed samples."""
    env = TankEnv("sensors", period=1, delay=0)
    p = env.default_params()
    s0, _ = env.reset(K(0), p)
    g0 = sensor_init(env.gauge, (), jnp.float32)
    g_rep = sensor_update(g0, env.gauge, 1, 1.0, K(1), noise_std=0.02, dropout=0.0)
    g_drp = sensor_update(g0, env.gauge, 1, 1.0, K(1), noise_std=0.02, dropout=1.0)
    s_rep = s0._replace(t=jnp.int32(1), gauge=g_rep)
    s_drp = s0._replace(t=jnp.int32(1), gauge=g_drp)

    # Case 1 & 2: actual new report arrived -> dropped particle MUST NOT score higher than reported particle
    obs_new = {"level": jnp.float32(1.2), "level_age": jnp.float32(0.0), "level_valid": jnp.float32(1.0)}
    ll_fn = jax.jit(env.log_likelihood)
    ll_rep = float(ll_fn(obs_new, s_rep, p))
    ll_drp = float(ll_fn(obs_new, s_drp, p))
    assert ll_rep == pytest.approx(-47.0069, abs=1e-3)
    assert ll_drp == pytest.approx(ll_rep, abs=1e-5)

    # Closer physical level always outscores farther level even if closer particle simulated a dropout
    g_close_drp = sensor_update(g0, env.gauge, 1, 1.2, K(1), noise_std=0.02, dropout=1.0)
    ll_close_drp = float(ll_fn(obs_new, s0._replace(t=jnp.int32(1), gauge=g_close_drp), p))
    assert ll_close_drp > ll_rep + 40.0

    # Case 3 & 4: no new report arrived (stale held value or invalid) -> 0.0 for both particles
    obs_stale = {"level": jnp.float32(1.2), "level_age": jnp.float32(env.dt_s), "level_valid": jnp.float32(1.0)}
    obs_invalid = {"level": jnp.float32(0.0), "level_age": jnp.float32(0.0), "level_valid": jnp.float32(0.0)}
    for obs_no in (obs_stale, obs_invalid):
        assert float(ll_fn(obs_no, s_rep, p)) == 0.0
        assert float(ll_fn(obs_no, s_drp, p)) == 0.0

    # Dropout == 1.0 makes observing a new report impossible (-inf)
    assert float(ll_fn(obs_new, s_rep, p._replace(dropout=jnp.float32(1.0)))) == -np.inf

    # Delayed sensor: t < delay cannot produce a new report (-inf); t == delay uses buf_true at t - delay
    env_d = TankEnv("sensors", period=1, delay=2)
    gd = sensor_init(env_d.gauge, (), jnp.float32)
    gd = sensor_update(gd, env_d.gauge, 0, 1.0, K(2), noise_std=0.02, dropout=1.0)
    gd = sensor_update(gd, env_d.gauge, 1, 1.5, K(3), noise_std=0.02, dropout=1.0)
    obs_d = {"level": jnp.float32(1.0), "level_age": jnp.float32(2 * env_d.dt_s), "level_valid": jnp.float32(1.0)}
    assert float(env_d.log_likelihood(obs_d, s0._replace(t=jnp.int32(1), gauge=gd), p)) == -np.inf
    gd = sensor_update(gd, env_d.gauge, 2, 1.9, K(4), noise_std=0.02, dropout=1.0)
    ll_d = float(env_d.log_likelihood(obs_d, s0._replace(t=jnp.int32(2), gauge=gd), p))
    assert np.isfinite(ll_d) and ll_d > 0.0  # matches level(0)=1.0, not level(2)=1.9


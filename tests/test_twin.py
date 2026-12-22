# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.core import (ControlLog, EnsembleKalman, ObservationRecord, ReplaySource,
                               empty_obs_batch, ensemble_step, pack_records, visible)
from physical_gym.core.twin import batch_to_records, split_time
from physical_gym.envs.toy_tank.plant import TankEnv

K = jax.random.PRNGKey
A = {"valve": jnp.float32(0.4), "measure": jnp.int32(0)}


def _setup(E=48):
    env = TankEnv("sensors", period=4, delay=2)
    p = env.default_params()
    est = EnsembleKalman(env, p, E, env.twin_vec, env.twin_set, env.observation_operator, 2,
                         env.TWIN_NAMES, env.validate)
    return env, p, est


def _truth(env, p, n, key=7, drop=()):
    """Simulator truth -> host records + control log (the only things the twin may see)."""
    s, _ = env.reset(K(key), p)
    step = jax.jit(env.step)
    synth = jax.jit(env.synthetic_observations)
    recs, log, levels = [], ControlLog(), [float(s.level)]
    for i in range(1, n + 1):
        log.append((i - 1) * env.dt_s, A)
        s, *_ = step(s, A, jax.random.fold_in(K(key), i), p)
        levels.append(float(s.level))
        for r in batch_to_records(synth(s, p, jax.random.fold_in(K(key + 1), i))):
            if (i, r.sensor_id) not in drop:
                recs.append(r)
    return recs, log, np.array(levels)


def _run_twin(env, p, est, source, log, n, cap=8):
    """Twin loop: input = replayed records + control log only (no simulator state)."""
    reg = env.sensor_registry()
    pred, upd = jax.jit(est.predict), jax.jit(est.update)
    belief = est.init(K(99), p)
    source.reset()
    out = []
    for i in range(1, n + 1):
        t = i * env.dt_s
        _, acts = log.between((i - 2) * env.dt_s, (i - 1) * env.dt_s)
        belief = pred(belief, acts[-1], t, jax.random.fold_in(K(5), i), p)
        batch, stats = pack_records(source.poll(t), reg, cap, decision_time=t)
        belief, ustats = upd(belief, batch, jax.random.fold_in(K(6), i), p)
        out.append((jax.device_get(est.summary(belief)), int(ustats["n_used"]), stats))
    return out


def test_no_observations_is_open_loop_with_growing_spread():
    env, p, est = _setup()
    b = est.init(K(0), p)
    # start from a perfectly known state (all members equal): only process noise spreads it
    b = b._replace(ensemble=jax.tree.map(lambda x: jnp.broadcast_to(x[0], x.shape), b.ensemble))
    upd = jax.jit(est.update)
    stds, ens = [], b.ensemble
    for i in range(1, 25):
        k = jax.random.fold_in(K(1), i)
        b = est.predict(b, A, i * env.dt_s, k, p)
        ens, *_ = ensemble_step(env, ens, A, jax.random.split(k, est.E), p)
        b2, st = upd(b, empty_obs_batch(4), K(i), p)
        for x, y in zip(jax.tree.leaves(b2.ensemble), jax.tree.leaves(b.ensemble)):
            np.testing.assert_array_equal(x, y)                 # exact no-op
        np.testing.assert_array_equal(b.ensemble.level, ens.level)  # == plain ensemble propagation
        assert int(st["n_used"]) == 0
        stds.append(float(est.summary(b)["std"][0]))            # level
    assert stds[0] < 1e-3 and stds[-1] > 10 * stds[1] and stds[-1] > stds[len(stds) // 2]
    assert np.isinf(np.asarray(est.summary(b)["obs_age"])).all()


def test_multirate_missing_data_improves_on_open_loop():
    env, p, est = _setup()
    n = 40
    drop = {(4, 0), (8, 0), (9, 1)}  # lost records
    recs, log, levels = _truth(env, p, n, drop=drop)
    out = _run_twin(env, p, est, ReplaySource(recs, log), log, n)
    open_loop = _run_twin(env, p, est, ReplaySource([], log), log, n)
    err = np.array([abs(o[0]["mean"][0] - levels[i + 1]) for i, o in enumerate(out)])
    err_ol = np.array([abs(o[0]["mean"][0] - levels[i + 1]) for i, o in enumerate(open_loop)])
    assert err[-10:].mean() < 0.5 * err_ol[-10:].mean()
    used = [o[1] for o in out]
    # inflow meter every 3 steps on time; gauge every 4 steps, 2 steps late (dropped ones missing;
    # the truth stream starts at step 1, so there is no gauge sample of step 0)
    exp = [int(i % 3 == 0 and (i, 1) not in drop) + int(i >= 3 and (i - 2) % 4 == 0 and (i - 2, 0) not in drop)
           for i in range(1, n + 1)]
    assert used == exp
    s = out[-1][0]
    assert s["obs_valid"].tolist() == [1.0, 1.0] and np.all(s["obs_age"] >= 0)


def test_pack_records_late_out_of_order_dedup_and_too_old():
    env = TankEnv()
    reg = env.sensor_registry()
    recs = [ObservationRecord(0, 1.0, observed_at=60, arrived_at=300),     # late
            ObservationRecord(1, 0.004, observed_at=240, arrived_at=240),
            ObservationRecord(0, 1.1, observed_at=120, arrived_at=180),    # out of order arrival
            ObservationRecord(0, 1.1, observed_at=120, arrived_at=200),    # duplicate (later copy)
            ObservationRecord(0, 9.0, observed_at=0, arrived_at=10),       # too old at t=300
            ObservationRecord(0, 5.0, observed_at=290, arrived_at=310),    # future at t=300
            ObservationRecord(0, 100.0, observed_at=200, arrived_at=200, unit="cm")]
    b, st = pack_records(recs, reg, 6, decision_time=300, max_age=250, converters={("cm", "m"): lambda v: v / 100})
    assert st["future"] == 1 and st["too_old"] == 1 and st["duplicate"] == 1 and st["unit_error"] == 0
    valid = np.asarray(b.valid)
    assert valid.sum() == 4
    assert np.asarray(b.observed_at)[valid].tolist() == [60, 120, 200, 240]   # time-aligned order
    assert float(b.value[2]) == pytest.approx(1.0)                            # cm -> m
    mask, n_old = visible(b, 200.0)
    assert np.asarray(mask).sum() == 2 and int(n_old) == 0                    # arrived_at <= 200
    mask, n_old = visible(b, 300.0, max_age=150.0)
    assert int(n_old) == 2


def test_replay_reproducible_causal_and_no_future_leak():
    env, p, est = _setup(E=24)
    n = 20
    recs, log, _ = _truth(env, p, n)
    for r in recs[::3]:            # make some arrivals late and out of order
        r.arrived_at += 2 * env.dt_s
    src = ReplaySource(recs, log)
    seen_t = []
    src.reset()
    for i in range(1, n + 1):
        got = src.poll(i * env.dt_s)
        assert all(r.arrived_at <= i * env.dt_s for r in got)
        seen_t += [r.arrived_at for r in got]
    assert seen_t == sorted(seen_t)
    with pytest.raises(ValueError):
        src.poll(0.0)
    a = _run_twin(env, p, est, src, log, n)
    b = _run_twin(env, p, est, src, log, n)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x[0]["mean"], y[0]["mean"])
    # a record that arrives after the last decision time changes nothing (no future leakage)
    extra = recs + [ObservationRecord(0, 123.0, observed_at=5 * env.dt_s, arrived_at=(n + 1) * env.dt_s)]
    c = _run_twin(env, p, est, ReplaySource(extra, log), log, n)
    for x, y in zip(a, c):
        np.testing.assert_array_equal(x[0]["mean"], y[0]["mean"])


def test_policy_input_never_sees_simulator_truth():
    env, p, est = _setup(E=24)
    n = 12
    recs, log, _ = _truth(env, p, n, key=7)
    # a second "truth" with different hidden leak/inflow but the SAME record stream:
    # the twin (and hence the policy input) must not differ
    a = _run_twin(env, p, est, ReplaySource(recs, log), log, n)
    b = _run_twin(env, p, est, ReplaySource([ObservationRecord(**r.__dict__) for r in recs], log), log, n)
    for x, y in zip(a, b):
        for k in x[0]:
            np.testing.assert_array_equal(x[0][k], y[0][k])
    recs2, _, _ = _truth(env, p, n, key=8)
    c = _run_twin(env, p, est, ReplaySource(recs2, log), log, n)
    assert not np.allclose(a[-1][0]["mean"], c[-1][0]["mean"])   # records do matter
    assert set(a[-1][0]) == {"mean", "std", "obs_age", "obs_valid"}


def test_control_log_and_validate_flags():
    log = ControlLog()
    log.append(0.0, A)
    log.append(60.0, {"valve": jnp.float32(1.0), "measure": jnp.int32(1)})
    t, acts = log.between(0.0, 60.0)
    assert t == [60.0] and float(acts[0]["valve"]) == 1.0
    assert float(log.last_before(30.0)["valve"]) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        log.append(30.0, A)
    times, arr = log.arrays()
    assert arr["valve"].shape == (2,)
    env, p, est = _setup(E=8)
    b = est.init(K(0), p)
    _, st = est.update(b, empty_obs_batch(2), K(1), p)
    assert float(st["level_in_bounds"]) == 1.0 and float(st["leak_nonnegative"]) == 1.0
    assert math.isfinite(float(est.summary(b)["mean"][0]))


def test_pack_records_validation_and_dedup_modes():
    env = TankEnv()
    reg = env.sensor_registry()
    recs = [
        ObservationRecord(0, 1.0, observed_at=100.0, arrived_at=90.0),                     # negative delay
        ObservationRecord(0, float("nan"), observed_at=100.0, arrived_at=100.0),           # NaN value
        ObservationRecord(0, 1.0, observed_at=100.0, arrived_at=100.0, quality=0.0),       # bad quality
        ObservationRecord(0, 1.0, observed_at=100.0, arrived_at=100.0, observation_error=0.0),  # nonpositive err
        ObservationRecord(0, 1.1, observed_at=120.0, arrived_at=120.0),                    # earlier copy
        ObservationRecord(0, 1.5, observed_at=120.0, arrived_at=140.0),                    # later copy
    ]
    b_latest, st_latest = pack_records(recs, reg, 4, decision_time=200.0, dedup="latest")
    assert st_latest["invalid_time"] == 1 and st_latest["invalid_value"] == 2 and st_latest["bad_quality"] == 1
    assert st_latest["duplicate"] == 1 and int(np.asarray(b_latest.valid).sum()) == 1
    assert float(b_latest.value[0]) == pytest.approx(1.5)

    b_earliest, st_earliest = pack_records(recs, reg, 4, decision_time=200.0, dedup="earliest")
    assert st_earliest["duplicate"] == 1 and int(np.asarray(b_earliest.valid).sum()) == 1
    assert float(b_earliest.value[0]) == pytest.approx(1.1)


def test_enkf_ignores_invalid_and_nan_records():
    from physical_gym.core.twin import ObsBatch
    env, p, est = _setup(E=16)
    b = est.init(K(0), p)._replace(t=jnp.float32(120.0))
    bad = ObsBatch(
        sensor_id=jnp.array([0, 0, 0, 0], jnp.int32),
        channel=jnp.array([0, 0, 0, 0], jnp.int32),
        value=jnp.array([jnp.nan, 1.0, 1.0, 1.0], jnp.float32),
        observed_at=jnp.array([120.0, 120.0, 120.0, 120.0], jnp.float32),
        arrived_at=jnp.array([120.0, 120.0, 120.0, 100.0], jnp.float32),  # 4th has negative delay
        quality=jnp.array([1.0, 0.0, 1.0, 1.0], jnp.float32),             # 2nd has quality=0
        observation_error=jnp.array([0.02, 0.02, 0.0, 0.02], jnp.float32),  # 3rd has err=0
        valid=jnp.ones(4, bool),
    )
    b2, st = jax.jit(est.update)(b, bad, K(1), p)
    assert int(st["n_used"]) == 0
    for x, y in zip(jax.tree.leaves(b2.ensemble), jax.tree.leaves(b.ensemble)):
        np.testing.assert_array_equal(x, y)


def test_pack_records_unknown_sensor_ids_and_pre_dedup_validation():
    """Reject negative, out-of-range, float, bool sensor_ids
    without crashing; validate/convert units before dedup so invalid duplicate doesn't overwrite valid."""
    from physical_gym.core.twin import SensorInfo, SensorRegistry

    reg = SensorRegistry([
        SensorInfo(0, "flow", "m3/h", default_error=0.5),
        SensorInfo(1, "pressure", "m", default_error=0.2),
    ])
    recs = [
        ObservationRecord(-1, 9.0, 0.0, 0.0),                         # negative id
        ObservationRecord(2, 9.0, 0.0, 0.0),                          # out of range
        ObservationRecord(True, 9.0, 0.0, 0.0),                       # bool id
        ObservationRecord(0.5, 9.0, 0.0, 0.0),                        # float id
        ObservationRecord(np.int64(1), 1.0, 10.0, 10.0, unit="m"),    # valid numpy id
        ObservationRecord(1, 50.0, 10.0, 20.0, unit="kPa"),           # later copy with invalid unit!
    ]
    b, st = pack_records(recs, reg, 4, decision_time=30.0, dedup="latest")
    assert st["invalid_id"] == 4
    assert st["unit_error"] == 1
    assert st["duplicate"] == 0
    assert int(np.asarray(b.valid).sum()) == 1
    assert int(b.sensor_id[0]) == 1 and float(b.value[0]) == pytest.approx(1.0)


def test_pack_records_cross_unit_error_scaling_and_enkf_invariance():
    """Explicit observation_error scales by |df/dx| for affine conversions (including offset
    units like °C -> K), default_error stays in registry unit, and EnKF posterior matches identically."""
    from physical_gym.core.twin import SensorInfo, SensorRegistry

    # 1. Scale unit (cm -> m) + identical EnKF posterior on TankEnv
    env, p, est = _setup(E=24)
    reg = env.sensor_registry()
    b_m, _ = pack_records(
        [ObservationRecord(0, 1.0, 60.0, 60.0, observation_error=0.02, unit="m")], reg, 2
    )
    b_cm, _ = pack_records(
        [ObservationRecord(0, 100.0, 60.0, 60.0, observation_error=2.0, unit="cm")],
        reg, 2, converters={("cm", "m"): lambda x: x / 100.0},
    )
    assert float(b_m.value[0]) == pytest.approx(1.0) and float(b_cm.value[0]) == pytest.approx(1.0)
    assert float(b_m.observation_error[0]) == pytest.approx(0.02)
    assert float(b_cm.observation_error[0]) == pytest.approx(0.02)

    prior = est.init(K(0), p)._replace(t=jnp.float32(60.0))
    post_m, st_m = est.update(prior, b_m, K(42), p)
    post_cm, st_cm = est.update(prior, b_cm, K(42), p)
    assert int(st_m["n_used"]) == 1 and int(st_cm["n_used"]) == 1
    np.testing.assert_allclose(est.summary(post_m)["mean"], est.summary(post_cm)["mean"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(est.summary(post_m)["std"], est.summary(post_cm)["std"], rtol=1e-6, atol=1e-6)

    # 2. Offset unit (°C -> K) keeps std unchanged; default_error stays in registry unit (K)
    treg = SensorRegistry([SensorInfo(0, "temp", "K", default_error=1.5)])
    bt_exp, _ = pack_records(
        [ObservationRecord(0, 25.0, 0.0, 0.0, observation_error=0.5, unit="°C")], treg, 1
    )
    bt_def, _ = pack_records(
        [ObservationRecord(0, 25.0, 0.0, 0.0, observation_error=None, unit="°C")], treg, 1
    )
    assert float(bt_exp.value[0]) == pytest.approx(298.15)
    assert float(bt_exp.observation_error[0]) == pytest.approx(0.5)
    assert float(bt_def.observation_error[0]) == pytest.approx(1.5)


def test_pack_records_unix_timestamp_precision_and_f32_overflow():
    """Unix timestamps (1.8e9 s) must not leak +30s arrivals in visible();
    value=1e39 overflowing float32 must be rejected and counted as invalid_value."""
    from physical_gym.core.twin import SensorInfo, SensorRegistry

    reg = SensorRegistry([SensorInfo(0, "p", "m")])
    t = 1800000000
    b, st = pack_records([ObservationRecord(0, 1.0, t, t + 30)], reg, 1)
    assert st["invalid_time"] == 0 and bool(b.valid[0])
    assert not bool(visible(b, t)[0][0])           # 30s before arrival -> NOT visible
    assert not bool(visible(b, t + 29.5)[0][0])    # 0.5s before arrival -> NOT visible
    assert bool(visible(b, t + 30)[0][0])          # at arrival -> visible
    recs_back = batch_to_records(b)
    assert recs_back[0].observed_at == pytest.approx(float(t), abs=1e-3)
    assert recs_back[0].arrived_at == pytest.approx(float(t + 30), abs=1e-3)

    # Float32 overflow rejection (1e39 is finite in float64 but inf in float32)
    b_ov, st_ov = pack_records([ObservationRecord(0, 1e39, 0.0, 0.0)], reg, 1)
    assert st_ov["invalid_value"] == 1
    assert not bool(b_ov.valid[0])


def test_unix_epoch_predict_update_and_jit_visible():
    """Unix timestamps through predict -> jax.jit(update) and jax.jit(visible)."""
    from physical_gym.core.twin import _split_time_f32

    env, p, est = _setup(E=16)
    reg = env.sensor_registry()
    act = {"valve": jnp.float32(0.4), "measure": jnp.int32(0)}

    # Case 1: t=1795824000, decision t+80, obs observed_at=t+90, arrived_at=t+100 -> n_used=0
    t0 = 1795824000
    b_obs, _ = pack_records([ObservationRecord(0, 1.0, t0 + 90, t0 + 100, observation_error=0.02)], reg, 2)
    m_jit, _ = jax.jit(visible)(b_obs, _split_time_f32(t0 + 80))
    assert not bool(m_jit[0])
    prior = est.predict(est.init(K(0), p), act, t0 + 80, K(1), p)
    post, st = jax.jit(est.update)(prior, b_obs, K(2), p)
    assert int(st["n_used"]) == 0
    assert np.all(np.isfinite(np.asarray(est.summary(post)["mean"])))

    # Case 2: t=1700000000, decision +65 vs arrived +90 -> n_used=0; decision +5 vs arrived +4 -> n_used=1
    t1 = 1700000000
    b_late, _ = pack_records([ObservationRecord(0, 1.0, t1 + 60, t1 + 90, observation_error=0.02)], reg, 2)
    p65 = est.predict(est.init(K(3), p), act, t1 + 65, K(4), p)
    _, st65 = jax.jit(est.update)(p65, b_late, K(5), p)
    assert int(st65["n_used"]) == 0

    b_ready, _ = pack_records([ObservationRecord(0, 1.0, t1 + 1, t1 + 4, observation_error=0.02)], reg, 2)
    p5 = est.predict(est.init(K(6), p), act, t1 + 5, K(7), p)
    post5, st5 = jax.jit(est.update)(p5, b_ready, K(8), p)
    assert int(st5["n_used"]) == 1
    assert float(est.summary(post5)["obs_age"][0]) == pytest.approx(4.0, abs=1e-3)


def test_enkf_masks_variance_overflow_and_nan_channel_padding():
    """(1) observation_error=1e20 overflows sd**2 in f32 -> must be masked, never NaN;
    (2) sensor 0 returning NaN with valid sensor 1 across capacity=1,2,4 -> n_used=1, finite posterior."""
    from physical_gym.core.twin import EnsembleKalman, SensorInfo, SensorRegistry

    env, p, est = _setup(E=16)
    reg = env.sensor_registry()
    b0 = est.init(K(0), p)._replace(t=jnp.float32(60.0), t_lo=jnp.float32(0.0))

    # 1a. Pure overflow record -> masked cleanly (n_used=0, finite)
    b_big, _ = pack_records([ObservationRecord(0, 1.0, 60.0, 60.0, observation_error=1e20)], reg, 2)
    post_big, st_big = jax.jit(est.update)(b0, b_big, K(1), p)
    assert int(st_big["n_used"]) == 0
    assert np.all(np.isfinite(np.asarray(est.summary(post_big)["mean"])))

    # 1b. Mixed batch (1 valid + 1 variance-overflow) -> n_used=1, finite posterior
    b_mix, _ = pack_records([
        ObservationRecord(0, 1.0, 60.0, 60.0, observation_error=0.02),
        ObservationRecord(0, 1.0, 50.0, 55.0, observation_error=1e20),
    ], reg, 4)
    post_mix, st_mix = jax.jit(est.update)(b0, b_mix, K(2), p)
    assert int(st_mix["n_used"]) == 1
    assert np.all(np.isfinite(np.asarray(est.summary(post_mix)["mean"])))

    # 2. Sensor 0 projection is NaN, only sensor 1 is valid, tested at capacity 1, 2, 4
    reg2 = SensorRegistry([SensorInfo(0, "bad", "m", default_error=0.05), SensorInfo(1, "level", "m", default_error=0.05)])
    est2 = EnsembleKalman(
        env, p, 16,
        vec_fn=est.vec_fn, set_fn=est.set_fn,
        operator=lambda s, pr: jnp.array([jnp.nan, s.level], jnp.float32),
        n_sensors=2, names=est.names,
    )
    prior2 = est2.init(K(10), p)._replace(t=jnp.float32(60.0), t_lo=jnp.float32(0.0))
    for cap in (1, 2, 4):
        b_ch1, _ = pack_records([ObservationRecord(1, 1.05, 60.0, 60.0, observation_error=0.05)], reg2, cap)
        post2, st2 = jax.jit(est2.update)(prior2, b_ch1, K(11), p)
        assert int(st2["n_used"]) == 1
        assert np.all(np.isfinite(np.asarray(est2.summary(post2)["mean"])))
        assert np.all(np.isfinite(np.asarray(est2.summary(post2)["std"])))


def test_replay_source_validates_sensor_id_arrivals_and_poll_time():
    """Reject fractional sensor_id in from_arrays, drop NaN arrival times without
    blocking later valid packets, and reject non-finite poll(NaN)."""
    with pytest.raises(ValueError, match="integer"):
        ReplaySource.from_arrays([0.5], [1.0], [0.0], [0.0])
    with pytest.raises(ValueError, match="integer"):
        ReplaySource.from_arrays([True], [1.0], [0.0], [0.0])

    # NaN arrived_at must not block subsequent valid arrived_at=1.0 packet
    rs = ReplaySource.from_arrays([0, 0, 0], [1.0, 2.0, 3.0], [0.0, 0.0, 1.0], [0.0, float("nan"), 1.0])
    assert rs.dropped_invalid == 1
    p0 = rs.poll(0.0)
    assert len(p0) == 1 and p0[0].value == pytest.approx(1.0)
    with pytest.raises(ValueError, match="finite"):
        rs.poll(float("nan"))
    p1 = rs.poll(1.0)
    assert len(p1) == 1 and p1[0].value == pytest.approx(3.0)





def test_array_replay_accepts_jax_integer_ids():
    ids = jnp.array([0, 1], jnp.int32)
    values = jnp.array([1., 2.])
    times = jnp.array([0., 1.])
    source = ReplaySource.from_arrays(ids, values, times, times)
    assert [r.sensor_id for r in source.poll(1)] == [0, 1]
    with pytest.raises(ValueError, match="sensor_id"):
        ReplaySource.from_arrays(jnp.array([0.5, 1.0]), values, times, times)
    with pytest.raises(ValueError, match="sensor_id"):
        ReplaySource.from_arrays(jnp.array([False, True]), values, times, times)


def test_synthetic_and_empty_observations_share_jit_structure():
    env = TankEnv()
    params = env.default_params()
    state, _ = env.reset(K(0), params)

    @jax.jit
    def observe(active, state):
        return jax.lax.cond(active,
                            lambda: env.synthetic_observations(state, params, K(1)),
                            lambda: empty_obs_batch(2))

    actual, missing = observe(True, state), observe(False, state)
    assert actual.valid.shape == (2,)
    assert not bool(missing.valid.any())


def test_compiled_prediction_preserves_host_split_utc():
    env, params, est = _setup(8)
    epoch = 1795824000
    batch, _ = pack_records([ObservationRecord(0, 1.0, epoch + 90, epoch + 100)],
                            env.sensor_registry(), 2)
    initial = est.init(K(0), params)
    predict, update = jax.jit(est.predict), jax.jit(est.update)
    for when, expected in [(80, 0), (100, 1)]:
        prior = predict(initial, A, split_time(epoch + when), K(1), params)
        post, stats = update(prior, batch, K(2), params)
        assert int(stats["n_used"]) == expected
        if expected:
            assert float(est.summary(post)["obs_age"][0]) == pytest.approx(10)


@pytest.mark.parametrize("bad_time", [float("nan"), float("inf"), -float("inf")])
def test_host_clocks_reject_nonfinite_decisions_and_controls(bad_time):
    registry = TankEnv().sensor_registry()
    record = ObservationRecord(0, 1.0, 4.0, 5.0)
    with pytest.raises(ValueError, match="finite"):
        pack_records([record], registry, capacity=1, decision_time=bad_time)
    batch, _ = pack_records([record], registry, capacity=1)
    assert bool(batch.valid[0])

    log = ControlLog()
    log.append(10, 10)
    with pytest.raises(ValueError, match="finite"):
        log.append(bad_time, 99)
    with pytest.raises(ValueError, match="time order"):
        log.append(5, 5)
    assert log.times == [10] and log.actions == [10]
    assert log.last_before(10) == 10


@pytest.mark.parametrize("dtype", [np.int32, np.uint32])
def test_jit_integer_clock_preserves_seconds_and_nearest_high_word(dtype):
    from physical_gym.core.twin import _split_time_f32

    limits = np.iinfo(dtype)
    times = [limits.min, limits.max, 0, 5, 255, 256, 2**24 - 1, 2**24 + 1,
             1_700_000_005, 1_700_000_065]
    if dtype == np.int32:
        times.extend([-1, -255, -(2**24 + 1)])
    values = np.asarray(times, dtype=dtype)
    high, low = jax.jit(_split_time_f32)(jnp.asarray(values))
    np.testing.assert_array_equal(np.asarray(high), values.astype(np.float32))
    np.testing.assert_array_equal(np.asarray(high, np.float64) + np.asarray(low), values)


def test_jitted_integer_decision_clock_respects_packet_arrival():
    env, params, est = _setup(E=8)
    predict, update = jax.jit(est.predict), jax.jit(est.update)
    action = {"valve": jnp.float32(0.4), "measure": jnp.int32(0)}
    prior = est.init(K(0), params)
    utc = 1_700_000_000
    for decision, sampled, arrived, expected in [(65, 60, 90, 0), (5, 1, 4, 1)]:
        record = ObservationRecord(0, 1.0, utc + sampled, utc + arrived, observation_error=0.02)
        batch, _ = pack_records([record], env.sensor_registry(), 1)
        predicted = predict(prior, action, jnp.int32(utc + decision), K(1), params)
        posterior, stats = update(predicted, batch, K(2), params)
        assert int(stats["n_used"]) == expected
        if expected:
            assert float(est.summary(posterior)["obs_age"][0]) == decision - sampled
def test_jit_predict_int32_unix_epoch_causality():
    """jax.jit(est.predict) receiving jnp.int32 Unix epoch seconds must
    preserve exact 1-second causality under default float32 (x64=False)."""
    env, p, est = _setup(E=16)
    reg = env.sensor_registry()
    act = {"valve": jnp.float32(0.4), "measure": jnp.int32(0)}
    jit_predict = jax.jit(est.predict)
    jit_update = jax.jit(est.update)

    t0 = 1700000000
    # Decision +65 vs arrival +90 -> MUST NOT leak (n_used == 0)
    b_late, _ = pack_records([ObservationRecord(0, 1.0, t0 + 60, t0 + 90, observation_error=0.02)], reg, 2)
    prior65 = jit_predict(est.init(K(10), p), act, jnp.int32(t0 + 65), K(11), p)
    assert float(np.float64(prior65.t) + np.float64(prior65.t_lo)) == pytest.approx(float(t0 + 65), abs=1e-3)
    _, st65 = jit_update(prior65, b_late, K(12), p)
    assert int(st65["n_used"]) == 0

    # Decision +5 vs arrival +4 -> MUST assimilate (n_used == 1, obs_age == 4 s)
    b_ready, _ = pack_records([ObservationRecord(0, 1.0, t0 + 1, t0 + 4, observation_error=0.02)], reg, 2)
    prior5 = jit_predict(est.init(K(13), p), act, jnp.int32(t0 + 5), K(14), p)
    assert float(np.float64(prior5.t) + np.float64(prior5.t_lo)) == pytest.approx(float(t0 + 5), abs=1e-3)
    post5, st5 = jit_update(prior5, b_ready, K(15), p)
    assert int(st5["n_used"]) == 1
    assert float(est.summary(post5)["obs_age"][0]) == pytest.approx(4.0, abs=1e-3)


def test_zero_capacity_keeps_a_valid_empty_batch_and_overflow_counter():
    registry = TankEnv().sensor_registry()
    batch, stats = pack_records([ObservationRecord(0, 1.0, 0, 0)], registry, 0)
    assert batch.valid.shape == (0,)
    assert stats["overflow"] == 1
    assert batch_to_records(batch) == []


def test_out_of_range_quality_cannot_displace_a_valid_observation():
    registry = TankEnv().sensor_registry()
    # The last packet's float64 quality rounds to 1 in the batch's float32 type.
    records = [
        ObservationRecord(0, 1.2, 0.0, 10.0, quality=1.0),
        ObservationRecord(0, 9.0, 0.0, 20.0, quality=2.0),
        ObservationRecord(0, 8.0, 0.0, 30.0, quality=np.nextafter(1.0, 2.0)),
    ]
    batch, stats = pack_records(records, registry, capacity=1, decision_time=30.0)
    assert (stats["bad_quality"], stats["duplicate"]) == (2, 0)
    assert float(batch.value[0]) == pytest.approx(1.2)


def test_direct_batch_with_quality_above_one_cannot_update_the_ensemble():
    env, params, estimator = _setup(E=16)
    prior = estimator.init(K(0), params)
    packet = ObservationRecord(0, 4.0, 0.0, 0.0, quality=1.0)
    valid_batch, _ = pack_records([packet], env.sensor_registry(), capacity=1)
    bad_batch = valid_batch._replace(quality=jnp.array([1.5], dtype=jnp.float32))
    update = jax.jit(estimator.update)
    posterior, stats = update(prior, bad_batch, K(1), params)
    assert int(stats["n_used"]) == 0
    for before, after in zip(jax.tree.leaves(prior), jax.tree.leaves(posterior), strict=True):
        np.testing.assert_array_equal(before, after)
    _, valid_stats = update(prior, valid_batch, K(1), params)
    assert int(valid_stats["n_used"]) == 1

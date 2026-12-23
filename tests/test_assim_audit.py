# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Faults found by an outside review of the shared estimators, each with the smallest case that shows it."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym import assim
from physical_gym.assim.ekf import EKF, psd_factor
from physical_gym.assim.enkf import EnKF
from physical_gym.assim.protocol import Field, TwinModel, dense_records, usable
from physical_gym.assim.variational import Variational
from physical_gym.core import make as make_core
from physical_gym.core.twin import ObsBatch, split_time


# ---- the check of a tuner covers functions that were imported before the check started
@pytest.mark.parametrize("mk", [make_core], ids=["core.make"])
def test_make_imported_early_is_sealed(mk):
    def by_state():
        env = mk("toy-tank-v1")
        s, o = env.reset(jax.random.PRNGKey(0), env.default_params())
        return {"sig": float(jnp.abs(jnp.ravel(s.level)[0] - jnp.ravel(o["level"])[0]))}
    by_state()
    with pytest.raises(AssertionError):
        assim.assert_blind_choice(by_state)
    with assim.no_plant_truth() as seen:
        assert isinstance(mk("toy-tank-v1"), assim.blind.BlindPlant)
    assert seen.sealed == 1
    assert not isinstance(mk("toy-tank-v1"), assim.blind.BlindPlant)


def test_named_maker_imported_early_is_sealed(tmp_path, monkeypatch):
    (tmp_path / "pg_early_maker.py").write_text("import physical_gym as pg\nfrom physical_gym.envs.toy_tank.plant import TankEnv\ndef build():\n    return TankEnv()\n")
    (tmp_path / "pg_early_user.py").write_text("from pg_early_maker import build\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    import pg_early_user as user
    with assim.no_plant_truth(makers=("pg_early_maker:build",)):
        assert isinstance(user.build(), assim.blind.BlindPlant)
    assert not isinstance(user.build(), assim.blind.BlindPlant)


# ---- records of the future
def _record(obs, arr, value=1.0):
    (o, ol), (a, al) = split_time(obs), split_time(arr)
    one = lambda v, d=jnp.float32: jnp.asarray([v], d)      # noqa: E731
    return ObsBatch(one(0, jnp.int32), one(0, jnp.int32), one(value), o[None], a[None], one(1.0), one(1.0), one(True, bool), ol[None], al[None])


@pytest.mark.parametrize("t0", [0.0, 1.8e9])
def test_no_record_before_its_arrival(t0):
    b = _record(t0 - 1.0 + 100.0, t0 + 1.0 + 100.0)
    ok, *_ = usable(b, split_time(t0 + 100.0), 1.0, 5, 1)
    assert not bool(ok[0])
    ok, lag, *_ = usable(b, split_time(t0 + 101.0), 1.0, 5, 1)
    assert bool(ok[0]) and int(lag[0]) == 2


def test_no_record_a_little_early():
    ok, *_ = usable(_record(9.0, 10.0005), 10.0, 1.0, 5, 1)
    assert not bool(ok[0])


def test_no_measurement_of_the_future():
    ok, *_ = usable(_record(10.4, 10.0), 10.0, 1.0, 5, 1)
    assert not bool(ok[0])


def _walk(n=1, S=1, prior=1.0, read=None):
    """Random walk of n variables, S sensors."""
    return TwinModel(init=lambda k, p, c: prior * jax.random.normal(k, (n,)), step=lambda x, a, w, p: x + 0.1 * w, vec=lambda x: x,
                     set=lambda x, v: v, sensors=read or (lambda x, p: x[:S]), n_w=n, n_sensors=S, fields=tuple(Field(f"x{i}") for i in range(n)),
                     mean_prior=lambda p, c: (jnp.zeros(n), prior ** 2 * jnp.eye(n)))


@pytest.mark.parametrize("build", [lambda m: EnKF(m, None, None, 1.0, members=8, max_lag=3), lambda m: EKF(m, None, None, 1.0, max_lag=3),
                                   lambda m: Variational(m, None, None, 1.0, window=3, action_example=jnp.zeros(1))], ids=["enkf", "ekf", "variational"])
def test_filters_keep_the_fine_part_of_the_clock(build):
    est, k, t0 = build(_walk()), jax.random.PRNGKey(0), 1.8e9
    b = est.predict(est.init(k, None), jnp.zeros(1), split_time(t0 + 5.0), k, None)
    early, late = _record(t0 + 5.0, t0 + 6.0), _record(t0 + 5.0, t0 + 5.0)
    assert int(est.update(b, early, k, None)[1]["n_used"]) == 0
    assert int(est.update(b, late, k, None)[1]["n_used"]) == 1


def test_dense_records_at_a_large_time():
    b = dense_records(jnp.ones(2), 1.0, True, split_time(1.8e9), jnp.asarray([0.0, 2.0]))
    ok, lag, *_ = usable(b, split_time(1.8e9), 1.0, 5, 2)
    assert np.asarray(ok).all() and np.asarray(lag).tolist() == [0, 2]


# ---- a sensor that is excluded for a variable does not move it, directly or through another sensor
@pytest.mark.parametrize("analysis", ["stochastic", "serial"])
@pytest.mark.parametrize("excluded", [0, 1])
def test_excluded_sensor_has_no_effect(analysis, excluded):
    """Two sensors read the same variable; one of them is excluded."""
    m = _walk(1, 2, read=lambda x, p: jnp.stack([x[0], x[0]]))
    est = EnKF(m, None, None, 1.0, members=64, max_lag=2, analysis=analysis, taper=[[float(s != excluded) for s in range(2)]])
    k = jax.random.split(jax.random.PRNGKey(1), 4)
    b = est.predict(est.init(k[0], None), jnp.zeros(1), 1.0, k[1], None)

    def run(shift):
        y = jnp.zeros(2).at[excluded].set(shift)
        b1, st = est.update(b, dense_records(y, 1.0, True, 1.0), k[2], None)
        assert int(st["n_used"]) == 2
        late = dense_records(jnp.asarray([0.3, 0.3]), 1.0, jnp.arange(2) != excluded, 2.0, 1.0)       # read at t = 1, arrives at t = 2
        b2, _ = est.update(est.predict(b1, jnp.zeros(1), 2.0, k[3], None), late, k[2], None)
        return np.concatenate([np.ravel(b1.ensemble), np.ravel(b2.ensemble)])
    np.testing.assert_allclose(run(3.0), run(0.0), atol=1e-5)
    assert abs(np.asarray(est.update(b, dense_records(jnp.full(2, 3.0), 1.0, True, 1.0), k[2], None)[0].ensemble).mean() - np.asarray(b.ensemble).mean()) > 0.5


@pytest.mark.parametrize("analysis", ["stochastic", "serial"])
def test_taper_of_ones_changes_nothing(analysis):
    m, k = _walk(3, 2), jax.random.split(jax.random.PRNGKey(2), 3)
    out = []
    for tap in (None, np.ones((3, 2))):
        est = EnKF(m, None, None, 1.0, members=32, max_lag=1, analysis=analysis, taper=tap)
        b = est.predict(est.init(k[0], None), jnp.zeros(1), 1.0, k[1], None)
        out.append(est.update(b, dense_records(jnp.asarray([0.5, -1.0]), 0.7, True, 1.0), k[2], None)[0])
    for u, v in zip(jax.tree.leaves(out[0]), jax.tree.leaves(out[1])):
        np.testing.assert_allclose(u, v, atol=1e-6)


# ---- a known quantity stays known
def test_zero_covariance_stays_zero():
    assert float(jnp.abs(psd_factor(jnp.zeros((2, 2)))).max()) == 0.0
    L = psd_factor(jnp.diag(jnp.asarray([4.0, 0.0])))
    np.testing.assert_allclose(L @ L.T, np.diag([4.0, 0.0]), atol=1e-4)
    assert float(jnp.abs(L[1]).max()) == 0.0 and float(jnp.abs(L[:, 1]).max()) == 0.0

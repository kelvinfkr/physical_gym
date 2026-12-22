# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Every generic estimator against the exact posterior of a linear-Gaussian problem with delayed,
out-of-order and missing records."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.assim import linear_gaussian as lg
from physical_gym.assim.ekf import EKF
from physical_gym.assim.enkf import EnKF
from physical_gym.assim.variational import Variational

T = 40


@pytest.fixture(autouse=True, scope="module")
def x64():
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", old)


def _enkf(p, **kw):
    return EnKF(lg.twin_model(p), None, None, 1.0, max_lag=4, **kw)


def test_serial_filter_is_exact_without_process_noise():
    """With deterministic linear dynamics the square-root filter is the Kalman filter started from the
    ensemble's own sample moments, to rounding error."""
    p = lg.default_problem(process_noise=0.0)
    d = lg.simulate(p, T, seed=1, delays=(0, 2), jitter=2)
    est = _enkf(p, members=16, analysis="serial")
    b0 = est.init(jax.random.PRNGKey(0), None)
    X = np.asarray(b0.ensemble)
    m, s = lg.run_filter(est, d, jax.random.PRNGKey(3), belief0=b0)
    me, Pe = lg.exact_posterior(p, d, X.mean(0), np.cov(X.T))
    np.testing.assert_allclose(m, me, atol=1e-8)
    np.testing.assert_allclose(s, np.sqrt(np.einsum("kii->ki", Pe)), atol=1e-8)


@pytest.mark.parametrize("analysis", ["stochastic", "serial"])
def test_converges_with_members(analysis):
    p = lg.default_problem()
    d = lg.simulate(p, T, seed=2, delays=(0, 2), jitter=2)
    me, Pe = lg.exact_posterior(p, d)
    sd = np.sqrt(np.einsum("kii->ki", Pe))
    err = []
    for E in (256, 16384):
        m, s = jax.vmap(lambda k: lg.run_filter(_enkf(p, members=E, analysis=analysis), d, k))(jax.random.split(jax.random.PRNGKey(E), 4))
        err.append(float(np.sqrt(np.mean(((m - me) / sd) ** 2))))
        if E == 16384:
            np.testing.assert_allclose(np.asarray(s).mean(0), sd, rtol=0.03)
    assert err[1] < 0.03
    assert 5.0 < err[0] / err[1] < 13.0         # 1/sqrt(E): expected factor 8


def test_both_linear_solvers_agree():
    """More records than members switches to the ensemble-space solve; the result must not change."""
    p = lg.default_problem()
    est = _enkf(p, members=8, analysis="stochastic")
    rng = np.random.default_rng(0)
    A = rng.standard_normal((8, 20)); A -= A.mean(0)
    cols, y, r = jnp.arange(5, 17), jnp.asarray(rng.standard_normal(12)), jnp.full(12, 0.3)
    ok = jnp.asarray(rng.random(12) > 0.3)
    k = jax.random.PRNGKey(0)
    zm = jnp.asarray(rng.standard_normal(20))
    a = est._stochastic(zm, jnp.asarray(A), cols, y, r, ok, k, None)
    b = est._stochastic(zm, jnp.asarray(A), cols, y, r, ok, k, jnp.ones((12, 20)))
    np.testing.assert_allclose(a, b, atol=1e-10)


def test_no_record_is_an_exact_no_op():
    p = lg.default_problem()
    d = lg.simulate(p, T, seed=3)
    est = _enkf(p, members=16)
    b = est.init(jax.random.PRNGKey(0), None)
    none = jax.tree.map(lambda v: v[0], d.batches)._replace(valid=jnp.zeros(d.batches.valid.shape[1], bool))
    b1, stats = est.update(b, none, jax.random.PRNGKey(1), None)
    assert all(np.array_equal(u, v) for u, v in zip(jax.tree.leaves(b), jax.tree.leaves(b1)))
    assert int(stats["n_used"]) == 0


@pytest.mark.parametrize("build", [
    lambda m: EKF(m, None, None, 1.0, max_lag=4),
    lambda m: Variational(m, None, None, 1.0, window=6, action_example=jnp.zeros(1), iterations=1),
    lambda m: Variational(m, None, None, 1.0, window=6, action_example=jnp.zeros(1), iterations=1, solver="adjoint")],
    ids=["ekf", "variational-dense", "variational-adjoint"])
def test_gaussian_methods_are_exact(build):
    p = lg.default_problem()
    d = lg.simulate(p, T, seed=4, delays=(0, 2), jitter=2)
    m, s = lg.run_filter(build(lg.twin_model(p)), d, jax.random.PRNGKey(0))
    me, Pe = lg.exact_posterior(p, d)
    np.testing.assert_allclose(m, me, atol=1e-6)
    np.testing.assert_allclose(s, np.sqrt(np.einsum("kii->ki", Pe)), atol=1e-6)

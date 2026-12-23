# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The ensemble of the filter without any reading: only the applied current drives it.

A very large observation error is not enough to switch the readings off, because `policies.filter_tick` also uses the measured voltage
in the heat source. Here the heat source uses the voltage of each member. Random numbers are drawn as in `filter_tick`.
"""
import jax
import jax.numpy as jnp

from . import policies as B
from .env import DT, M, _f, full_precision, make_ops
from .estimator import ChargeFilter, FilterBelief


def free_tick(S, A, key, i_dis, q_amb):
    """One step ahead. Returns S, A, key and the ensemble mean and variance of the voltage under i_dis and of the surface temperature [degC]
    at the end of the step."""
    v_pred = jax.vmap(lambda s, a: M.algebraic(B.member_params(a, s["Tc"]), s, i_dis)["V"])(S, A)

    def forecast(s, a):
        P = B.member_params(a, s["Tc"])
        return M.step(P, make_ops(P), s, i_dis, DT)[0]
    S = jax.vmap(forecast)(S, A)
    key, k1 = jax.random.split(key)
    A = A.at[:, :len(B._RW)].add(_f(B._RW).at[5].set(q_amb) * jax.random.normal(k1, (A.shape[0], len(B._RW))))
    return S, A, key, jnp.stack([v_pred.mean(), jnp.var(v_pred, ddof=1), S["Ts"].mean() - 273.15, jnp.var(S["Ts"], ddof=1)])


class FreeRun(ChargeFilter):
    """`ChargeFilter` that reads the temperature once, at the start of the charge, and the current; nothing else."""

    @full_precision
    def update(self, prior, observed, key, params):
        i, v, q = observed["current_A"], observed["voltage_V"], observed["charge_Ah"]
        start, stats = super().update(prior, observed, key, params)            # the first reading places the ensemble
        S1, A1, _, _ = free_tick(prior.S, prior.A, key, -i, self.q_amb)
        S, A = jax.tree.map(lambda a, b: jnp.where(prior.k == 0, a, b), (start.S, start.A), (S1, A1))
        return FilterBelief(S, A, prior.k, i, v, q), {k: jnp.zeros_like(x) for k, x in stats.items()}

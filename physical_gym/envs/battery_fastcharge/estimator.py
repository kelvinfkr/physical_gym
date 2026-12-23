# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""State reconstruction for `battery-fastcharge-v1`: `env.estimator()` and the quantities it reconstructs.

    from physical_gym import assim
    env = assim.make("battery-fastcharge-v1", obs="belief")

The filter is the scenario's own (written as batched functions in policies.py): 64 copies of the calibrated
model, each with its own contact resistance, LFP potential offset and rate, active fractions, ambient and surface thermal
resistance and, in version 1, graphite diffusivity, activation energy of diffusion and core-surface resistance. Every 4 s the copies are corrected with
the measured voltage and surface temperature and carried forward with the measured current. The version 0 filter leaves the
diffusion terms out and reads the thermocouple only once, at the start.

What it receives: current, voltage, surface temperature, coulomb counter, clock. What it never receives: anything of the
plant's state or parameters. The commanded action is not needed either, because the applied current is measured.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from physical_gym.assim import BeliefEstimator, Field

from . import policies as B
from .env import M, P_CAL, THETA, BatteryFastChargeEnv, Cell, FastChargeState, _f, full_precision, true_params

FIELDS = (
    Field("surface_temp_C", "degC"),
    Field("core_temp_C", "degC"),
    Field("plating_margin_V", "V", description="graphite potential at the separator under the last applied current; below 0 lithium plates"),
    Field("graphite_sto_mean", "1", low=0.0, high=1.0, description="average filling of the graphite"),
    Field("graphite_sto_surface", "1", low=0.0, high=1.0, description="filling of the outermost shell"),
    Field("lfp_sto_mean", "1", low=0.0, high=1.0),
    Field("contact_resistance_ohm", "ohm", "param"),
    Field("ambient_C", "degC", "param"),
    Field("surface_thermal_resistance", "K/W", "param", low=0.0),
    Field("graphite_active_fraction", "1", "param", low=0.0, high=1.0),
    Field("lfp_active_fraction", "1", "param", low=0.0, high=1.0),
)


def report(P, s, i_dis):
    """The quantities of FIELDS for model parameters P, state s and current i_dis (discharge positive)."""
    al = M.algebraic(P, s, i_dis)
    return jnp.stack([s["Ts"] - 273.15, s["Tc"] - 273.15, al["phi_sep"], al["x_avg"], s["cn"][-1] / P["cmax_n"], al["y_avg"],
                      P["R_contact"], P["T_amb"] - 273.15, P["R_sa"], P["eps_s_n"], P["eps_s_p"]])


@full_precision
def truth(state: FastChargeState):
    """FIELDS read off the plant's true state. For offline scoring only."""
    return report(true_params(state.cell, state.amb, state.s["Tc"]), state.s, -state.i)


class FilterBelief(NamedTuple):
    S: dict              # [members, ...] model states at the time of the last observation
    A: jax.Array         # [members, 7 or 12] parameters (policies.AUG, AUG_V1)
    k: jax.Array         # control steps since the start of the charge
    i: jax.Array         # A, last measured current (charge positive)
    v: jax.Array         # V, last measured voltage
    q: jax.Array         # Ah, coulomb counter


class ChargeFilter(BeliefEstimator):
    """64-member ensemble square-root filter; `members` changes the ensemble size.

    sig_v [V] and sig_T [K] are the errors the filter grants the model and the instrument together; sig_T=None ignores later
    temperature readings; q_amb [K] lets the ambient drift by that much per step. prior: see env.estimator_prior; None is the registered filter. sig_v, sig_T and the prior may be
    traced arrays if the filter is built inside the traced function, for example to use the result of an identification. The
    defaults of this class are the registered filter (version 0), whose 60 mV were tuned on real cells; env.estimator() of
    version 1 passes ESTIMATOR_V1.

    The voltage that arrives with an observation was measured at the start of the step that has just ended, so the
    correction acts on the state stored in the belief and the forecast to the present follows it (both in `update`)."""

    fields = FIELDS

    def __init__(self, params=None, members: int = B.N_MEMBERS, sig_v: float = B.SIG_V, sig_T: float | None = None,
                 prior: dict | None = None,
                 q_amb: float = B._TWIN["q_amb"]):
        twin = BatteryFastChargeEnv(role="twin")
        self.params = twin.default_params() if params is None else params
        self.dt_s, self.members = twin.dt_s, int(members)
        self.sig_v, self.sig_T, self.prior, self.q_amb = sig_v, sig_T, prior, q_amb

    def records(self, obs, t, params):
        return {k: _f(obs[k]) for k in ("current_A", "voltage_V", "surface_temp_C", "charge_Ah")}

    @full_precision
    def init(self, key, params, context=None):
        S, A = B.filter_prior(key, _f(298.15), self.members, self.prior)
        z = _f(0.0)
        return FilterBelief(S, A, jnp.int32(0), z, z, z)

    def predict(self, belief, applied_actions, t_next, key, params):
        return belief._replace(k=belief.k + 1)

    def project(self, state, params):
        s, a, i = state
        return M.algebraic(B.member_params(a, s["Tc"]), s, -i)["V"]

    @full_precision
    def update(self, prior, observed, key, params):
        i, v, q = observed["current_A"], observed["voltage_V"], observed["charge_Ah"]
        first = prior.k == 0
        # start of a charge: put the prior ensemble at the measured temperature
        shift = observed["surface_temp_C"] + 273.15 - 298.15
        S0 = dict(prior.S, Tc=prior.S["Tc"] + shift, Ts=prior.S["Ts"] + shift)
        A0 = prior.A.at[:, B.AUG.index("T_amb")].add(shift)
        S1, A1, _ = B.filter_tick(prior.S, prior.A, key, -i, v, observed["surface_temp_C"], self.sig_v, self.sig_T, self.q_amb)
        S, A = jax.tree.map(lambda a, b: jnp.where(first, a, b), (S0, A0), (S1, A1))
        used = ~first & (v > B.V_WINDOW[0]) & (v < B.V_WINDOW[1])
        v_pred = jax.vmap(lambda s, a: self.project((s, a, i), params))(prior.S, prior.A)
        var = jnp.var(v_pred, ddof=1) + self.sig_v ** 2
        stats = {"n_used": used.astype(jnp.int32), "nis": jnp.where(used, (v - v_pred.mean()) ** 2 / var, 0.0).astype(jnp.float32)}
        return FilterBelief(S, A, prior.k, i, v, q), stats

    @full_precision
    def summary(self, belief):
        x = jax.vmap(lambda s, a: report(B.member_params(a, s["Tc"]), s, -belief.i))(belief.S, belief.A)
        return {"mean": x.mean(0), "std": x.std(0, ddof=1), "ensemble": x}

    def ensemble(self, belief, key, n):
        """n states of the twin environment `battery-fastcharge-twin-v1` drawn from the belief."""
        idx = jnp.resize(jax.random.permutation(key, self.members), (n,))
        return jax.vmap(lambda s, a: twin_state(s, a, belief))(jax.tree.map(lambda x: x[idx], belief.S), belief.A[idx])

    def mean_state(self, belief):
        """The twin state at the ensemble mean, for planners that use a single starting point."""
        return twin_state(jax.tree.map(lambda x: x.mean(0), belief.S), belief.A.mean(0), belief)


def twin_state(s, a, belief) -> FastChargeState:
    c = dict.fromkeys(THETA, _f(0.0))
    c.update(R_contact=a[0] - P_CAL["R_contact"], dU_p=a[1] - P_CAL["dU_p"], m_p=a[2], eps_s_n=a[3], eps_s_p=a[4],
             T_amb=a[5] - P_CAL["T_amb"], R_sa=a[6], E_D=B.activation_energy(a),
             **(dict(D_n=a[7], R_cs=a[9], k_sei=a[10], i0_pl=a[11]) if a.shape[0] > len(B.AUG) else {}), excess=_f(0.0), amb_sd=_f(0.0))
    return FastChargeState(belief.k, Cell(**c), s, belief.q, _f(0.0), belief.i, belief.v)

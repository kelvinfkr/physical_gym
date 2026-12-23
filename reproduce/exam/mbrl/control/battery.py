# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Planning problem and state reconstruction for ``battery-fastcharge-v1``.

Model: the environment's own cell model (``battery_fastcharge``). The plan runs over the charge still to be delivered; the planner's
cost is the environment's cost with the two violation indicators replaced by sigmoids. Belief: the environment's own
reconstruction, ``env.estimator()``. Its prior (centre and spread of the cell parameters, size of the errors) is part of the
policy parameters: the registered one by default, fitted on plant data by ``sysid_mpc``.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .problem import Problem, register_problem

ENV, TWIN = "battery-fastcharge-v1", "battery-fastcharge-twin-v1"


def _load():
    from physical_gym.envs.battery_fastcharge import env
    return env


class BatteryPrior(NamedTuple):
    """Policy parameters: what the controller believes about cells before it has seen one."""
    centre: jax.Array      # [14] offsets / log-multipliers in the order of THETA, then log of the activation energy in J/mol
    sd: jax.Array          # [14]
    excess: jax.Array      # K, (mean, sd) of surface above ambient at the start
    sig_v: jax.Array       # V, sd of measured minus modelled voltage
    sig_t: jax.Array       # K
    margin: jax.Array = jnp.float32(1e-3)   # V, distance a plan keeps from the plating limit
    width: jax.Array = jnp.float32(1e-3)    # V, width of the sigmoid that replaces the plating indicator in a plan
    T_margin: jax.Array = jnp.float32(0.0)  # K, distance a plan keeps from the temperature limit


class PlanParams(NamedTuple):
    th: jax.Array
    margin: jax.Array
    width: jax.Array
    T_margin: jax.Array


class CellBelief(NamedTuple):
    s: dict                # model state
    th: jax.Array          # [14]
    q: jax.Array           # Ah
    t: jax.Array           # min since the start


def twin_prior(A) -> BatteryPrior:
    """The registered prior of the twin (``env.ESTIMATOR_V1``)."""
    d = A.ESTIMATOR_V1["prior"]
    e = [d.get(k, (0.0, 0.0)) for k in A.THETA] + [d["E_D"]]                # no entry for T_amb: it follows from the excess
    f = lambda x: jnp.asarray(x, jnp.float32)
    return BatteryPrior(f([x[0] for x in e]), f([x[1] for x in e]), f(d["excess"]), f(A.ESTIMATOR_V1["sig_v"]), f(A.ESTIMATOR_V1["sig_T"]))


def make_cell(A, th):
    kw = {k: th[i] for i, k in enumerate(A.THETA)}
    return A.Cell(**kw, E_D=jnp.exp(jnp.minimum(th[13], 11.5)), excess=jnp.zeros_like(th[0]), amb_sd=jnp.zeros_like(th[0]))


def theta_of(A, cell):
    return jnp.stack([getattr(cell, k) for k in A.THETA] + [jnp.log(jnp.maximum(cell.E_D, 1.0))])


def model_params(A, th, Tc):
    """Model parameters in force at core temperature ``Tc``."""
    return A.true_params(make_cell(A, th), 0.0, Tc)


def initial_model_state(A, th, Ts):
    P = A.cell_params(make_cell(A, th))
    s = A.M.init_state(P, P["x0"], P["y0"], Ts)
    return jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), dict(s, Tc=s["Tc"] + 0.3))


class CellFilter:
    """``env.estimator()`` as the belief source of the planner. Its prior is part of the policy parameters."""

    def __init__(self, A, **options):
        import physical_gym as pg
        self.A, self.env, self.options, self.params = A, pg.make(TWIN, obs="sensors")[0].core, options, twin_prior(A)

    def _filter(self, pr: BatteryPrior):
        prior = dict(self.A.ESTIMATOR_V1["prior"])
        prior.update({k: (pr.centre[i], pr.sd[i]) for i, k in enumerate(self.A.THETA) if k in prior})
        prior.update(E_D=(pr.centre[13], pr.sd[13]), excess=(pr.excess[0], pr.excess[1]))
        return self.env.estimator(None, **{**dict(prior=prior, sig_v=pr.sig_v, sig_T=pr.sig_t), **self.options})

    def blank(self):
        obs = {k: jnp.float32(0.0) for k in ("current_A", "voltage_V", "surface_temp_C", "charge_Ah", "time")}
        shape = jax.eval_shape(lambda: self._filter(self.params).start(jax.random.PRNGKey(0), obs)[0])
        return jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shape)

    def observe(self, belief, obs, first, key, pr: BatteryPrior):
        est = self._filter(pr)
        k1, k2 = jax.random.split(key)
        a, b = est.start(k1, obs)[0], est.advance(belief, None, obs, belief.k + 1, k2)[0]
        ok = jax.tree.reduce(lambda x, y: x & y, jax.tree.map(lambda x: jnp.all(jnp.isfinite(x)), b))
        return jax.tree.map(lambda x, y, old: jnp.where(first, x, jnp.where(ok, y, old)).astype(old.dtype), a, b, belief)

    def _cell(self, st):
        c = CellBelief(st.s, theta_of(self.A, st.cell), st.q, jnp.asarray(st.t, jnp.float32) * self.A.DT / 60.0)
        return jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), c)

    def mean_state(self, belief):
        return self._cell(self._filter(self.params).mean_state(belief))

    def ensemble(self, belief, key, m):
        return jax.vmap(self._cell)(self._filter(self.params).ensemble(belief, key, m))


I_MIN = 0.3        # A, slowest current a plan may ask for


class Charge(NamedTuple):
    """Planning state: model state, delivered charge, minutes since the start, charge per planning step."""
    s: dict
    q: jax.Array
    t: jax.Array
    dq: jax.Array


def charge_steps(A, steps, limiter_iters=8):
    """The plan runs over the charge still to be delivered (idea and cost terms of ``planner``): every step
    delivers the same charge, its duration follows from the current. -> (step, tick, rebase)."""
    M, C = A.M, A._COST

    def applied(P, s, u):
        i = A.limited_current(P, s, -jnp.maximum(0.5 * A.I_MAX * (u[0] + 1.0), I_MIN), A.V_MAX, iters=limiter_iters)
        return jnp.minimum(i, -0.05)

    def step(x, u, p):
        s, (th, margin, width, T_margin) = x.s, p
        with jax.default_matmul_precision("highest"):
            P = model_params(A, th, s["Tc"])
            i = applied(P, s, u)
            dt = x.dq * 3600.0 / -i
            s2, al = M.step(P, A.make_ops(P, None, dt), s, i, dt)
        m, phi = dt / 60.0, al["phi_sep"]
        lost = (s2["q_sei"] - s["q_sei"] + s2["q_pl"] - s["q_pl"]) * 1e6
        # far below the limit the indicator is flat; the linear term leads back
        plating = jax.nn.sigmoid((margin - phi) / width) + jax.nn.relu(margin - phi) / 0.01
        hot = jax.nn.sigmoid((s["Ts"] - 273.15 - C["T_lim"] + T_margin) / 0.1)
        return Charge(s2, x.q + x.dq, x.t + m, x.dq), m + C["c_viol"] * m * (plating + hot) + C["c_age"] * lost

    def tick(x, u, p):
        s, th = x.s, p.th
        with jax.default_matmul_precision("highest"):
            P = model_params(A, th, s["Tc"])
            i = applied(P, s, u)
            s2, _ = M.step(P, A.make_ops(P, None, A.DT), s, i, A.DT)
        return Charge(s2, x.q - i * A.DT / 3600.0, x.t + A.DT / 60.0, x.dq)

    def rebase(x):
        return x._replace(dq=jnp.maximum(A.Q_TARGET - x.q, 1e-3) / steps)
    return step, tick, rebase


def profile_action(A, plan="twin_v1"):
    """Actions at the 23 knots of the battery's current profile."""
    import json
    from physical_gym.envs.battery_fastcharge import planner as PL
    th = np.array(json.load(open(A.HERE / "data" / f"env_profile_{plan}.json"))["theta"])
    return np.asarray(PL.KNOTS), 2.0 * np.asarray(PL.current(jnp.asarray(th, jnp.float32), jnp.asarray(PL.KNOTS, jnp.float32))) / A.I_MAX - 1.0


def candidates(A, horizon):
    """Start from scaled copies of the twin profile and from constant currents."""
    q, u = profile_action(A)
    grid = (np.arange(horizon) + 0.5) / horizon * A.Q_TARGET
    i = 0.5 * (np.interp(grid, q, u) + 1.0)
    out = [2.0 * np.clip(f * i, 0.0, 1.0) - 1.0 for f in (0.7, 0.85, 1.0, 1.15)] + [np.full(horizon, x) for x in (-0.4, 0.0, 0.4)]
    return jnp.asarray(np.stack(out)[..., None], jnp.float32)


def battery_problem(pair, horizon: int = 20, hold: int = 4, filter: dict | None = None, **cost) -> Problem:
    A = _load()
    est = CellFilter(A, **(filter or {}))
    step, tick, rebase = charge_steps(A, horizon * hold, **cost)
    return Problem(1, step, lambda x, p: 3.0 * jax.nn.relu(x.t - 21.5), planning_state, est, None, est.params,
                   candidates(A, horizon), tick, lambda x: x.q, lambda x: x.dq, rebase, lambda obs: obs["time"] == 0.0,
                   lambda obs: obs["charge_Ah"] >= A.Q_TARGET)


def planning_state(b, p, key):
    return Charge(b.s, b.q, b.t, jnp.float32(1e-2)), PlanParams(b.th, p.margin, p.width, p.T_margin)


register_problem(ENV, battery_problem)

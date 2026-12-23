# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Planning in the charge domain: the plan is the current as a function of the charge already delivered.

A plan over a fixed number of 4 s steps has no usable gradient of the charging time: the end of the charge falls on one
step or the next. Here the horizon is the charge still to be delivered, cut into equal pieces; the duration of a piece is
its charge divided by the current, so time is a smooth function of the plan and the end is always exactly at 80 %.
The model is the same model.py; its implicit step accepts any duration.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core.rollout import Policy

from . import policies as B
from .env import (DT, I_MAX, M, Q_TARGET, V_MAX, _COST, Cell, _f, full_precision, initial_state, limited_current, make_ops,
                         true_params)

N_KNOTS = 23                                      # 0.04 Ah apart
KNOTS = np.linspace(0.0, Q_TARGET, N_KNOTS)
I_MIN = 0.3                                       # A, slowest current a plan may ask for


def current(theta, q):
    """Planned current [A] at delivered charge q [Ah]."""
    return I_MIN + (I_MAX - I_MIN) * jax.nn.sigmoid(jnp.interp(q, _f(KNOTS), theta))


def to_theta(current_A):
    x = jnp.clip((_f(current_A) - I_MIN) / (I_MAX - I_MIN), 2e-3, 1 - 2e-3)
    return jnp.log(x / (1 - x))


def plan_cost(theta, s, params_at, q0, *, pieces=80, t0=0.0, width=1e-3, margin=1e-3, v_max=V_MAX, T_margin=0.0, parts=False):
    """Minutes + ageing + constraint cost from state s and delivered charge q0 to 80 %.

    params_at(s, t) -> model parameters at state s and time t (temperature-dependent diffusion, ambient drift).
    width, margin [V]: smoothing of the plating indicator and its safety distance."""
    dq = (Q_TARGET - q0) / pieces

    def body(c, k):
        s, t = c
        P = params_at(s, t)
        i = limited_current(P, s, -current(theta, q0 + (k + 0.5) * dq), v_max, iters=8)
        i = jnp.minimum(i, -0.05)
        dt = dq * 3600.0 / -i
        s2, al = M.step(P, make_ops(P, s, dt), s, i, dt)
        m = dt / 60.0
        # the indicator has no gradient far inside the forbidden region; the linear term (1 per 10 mV) leads out of it
        pl = m * (jax.nn.sigmoid((margin - al["phi_sep"]) / width) + jax.nn.relu(margin - al["phi_sep"]) / 0.01)
        hot = m * jax.nn.sigmoid((s["Ts"] - (_COST["T_lim"] + 273.15 - T_margin)) / 0.1)
        return (s2, t + dt), jnp.stack([m, _COST["c_viol"] * pl, _COST["c_viol"] * hot])
    (sN, tN), run = jax.lax.scan(jax.checkpoint(body), (s, _f(t0)), _f(jnp.arange(pieces)))
    lost = (sN["q_sei"] - s["q_sei"] + sN["q_pl"] - s["q_pl"]) * 1e6
    late = 3.0 * jax.nn.relu(tN / 60.0 - 21.5)                 # the deadline is at 22 min
    J = run.sum() + _COST["c_age"] * lost + late
    return (J, (run.sum(0), _COST["c_age"] * lost)) if parts else J


def descend(cost, theta, n, lr, *, anneal=None):
    """n Adam steps with a cosine step size; returns (cost, plan) of the best iterate. anneal(t in [0, 1]) -> keyword
    arguments of `cost` at that point of the descent; the best iterate is judged with the final ones."""
    final = {} if anneal is None else anneal(1.0)

    def body(c, k):
        th, m, v, best, bth = c
        J = cost(th, **final)
        good = jnp.isfinite(J) & (J < best)
        best, bth = jnp.where(good, J, best), jnp.where(good, th, bth)
        g = jnp.nan_to_num(jax.grad(cost)(th, **({} if anneal is None else anneal(k / n))))
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g * g
        a = lr * (0.05 + 0.475 * (1 + jnp.cos(jnp.pi * k / n)))
        th = jnp.clip(th - a * (m / (1 - 0.9 ** (k + 1))) / (jnp.sqrt(v / (1 - 0.99 ** (k + 1))) + 1e-8), -6.2, 6.2)
        return (th, m, v, best, bth), J
    z = jnp.zeros_like(theta)
    (th, _, _, best, bth), hist = jax.lax.scan(body, (theta, z, z, _f(jnp.inf), theta), _f(jnp.arange(n)))
    J = cost(th, **final)
    good = jnp.isfinite(J) & (J < best)
    return jnp.where(good, J, best), jnp.where(good, th, bth), hist


# --------------------------------------------------------------------------------------------- policies
def _to_action(current_A):
    return (2.0 * jnp.clip(current_A, 0.0, I_MAX) / I_MAX - 1.0).astype(jnp.float32)[:, None]


def profile(theta) -> Policy:
    """Open-loop rule: the same current-over-charge profile for every cell."""
    return Policy(lambda pp, c, obs, done, key: (_to_action(current(_f(theta if pp is None else pp), _f(obs["charge_Ah"]))), c), lambda n: ())


def oracle(iters=400) -> Policy:
    """Reference (sees the true state) for obs_level="full": at the start of a charge it reads the true cell, optimises that cell's own current
    profile through the same equations as the environment, and plays it. It does not know the future ambient drift, so it is
    slightly worse than the clairvoyant profiles in docs/envs/battery_fastcharge/env_headroom.json, and neither is a proof of optimality."""
    r = B._result("env_profile_plant.json")

    def plan(x):
        cell = Cell(*_f(x))

        def params_at(s, t):
            return true_params(cell, 0.0, s["Tc"])
        s0 = initial_state(cell)
        cost = lambda th, width: plan_cost(th, s0, params_at, _f(0.0), pieces=100, width=width, margin=1e-3)
        return descend(cost, _f(np.array(r["theta"])), iters, 0.15, anneal=lambda x: {"width": 4e-3 * 0.125 ** x})[1]

    @full_precision
    def apply(pp, theta, obs, done, key):
        first = obs["time"] == 0
        theta = jax.lax.cond(jnp.any(first), lambda: jnp.where(first[:, None], jax.vmap(plan)(obs["cell"]), theta), lambda: theta)
        return _to_action(jax.vmap(current)(theta, _f(obs["charge_Ah"]))), theta
    return Policy(apply, lambda n: jnp.zeros((n, N_KNOTS), _f(0.0).dtype))


def margin_rule(K, set_V, z=0.0, n_state=2) -> Policy:
    """Rule on the reconstructed state: raise or lower the current so that the estimated plating margin, less z standard
    deviations, stays at set_V. Reads `belief_mean` / `belief_std` (obs="belief")."""
    def apply(pp, last, obs, done, key):
        K_, set_, z_ = (K, set_V, z) if pp is None else pp
        margin = obs["belief_mean"][:, n_state] - z_ * obs["belief_std"][:, n_state]
        i = jnp.where(obs["time"] == 0, I_MAX, last * jnp.exp(jnp.clip(K_ * (margin - set_), -0.5, 0.5)))
        i = jnp.clip(i, 0.5, I_MAX)
        return _to_action(i), i
    return Policy(apply, lambda n: jnp.full(n, I_MAX, jnp.float32))


MPC_DEFAULT = {"margin": 0.0, "width": 2e-3, "lr": 0.1, "iters": 6, "every": 10, "plan_members": 8, "gain": 1.0}


class PlanCarry(NamedTuple):
    theta: jax.Array
    k: jax.Array


def belief_planner(theta0, cfg=None, theta_play=None) -> Policy:
    """Replans the current profile through the calibrated model, starting from the reconstructed state and parameters.

    Called as apply(pp, carry, (obs, belief), done, key), i.e. with `assim.belief_policy(..., use_belief=True)`. The plan
    minimises the mean cost over `plan_members` ensemble members (0: the ensemble mean as one cell). theta0 is the plan
    every charge starts from.

    theta_play corrects a known bias of the model: if theta0 is the best single profile according to the model and theta_play
    the best single profile on the device, the policy plays theta_play + gain (plan - theta0), so the model only decides how
    this cell differs from the average cell."""
    mc = dict(MPC_DEFAULT, **(cfg or {}))

    def check_period(every):
        if jnp.ndim(every) or not jnp.issubdtype(jnp.result_type(every), jnp.integer):
            raise ValueError("every must be a positive integer")
        if isinstance(every, jax.core.Tracer):
            jax.lax.cond(every < 1, lambda: jax.debug.callback(check_period, every), lambda: None)
        elif int(every) < 1:
            raise ValueError("every must be a positive integer")

    check_period(mc["every"])
    theta0 = np.asarray(theta0)
    base = theta0 if theta_play is None else np.asarray(theta_play)

    def plan(theta, b, q, mc):
        m = mc["plan_members"]
        if m:
            S, Am = jax.tree.map(lambda x: x[:m], b.S), b.A[:m]
        else:
            S, Am = jax.tree.map(lambda x: x.mean(0, keepdims=True), b.S), b.A.mean(0, keepdims=True)

        def cost(th):
            def one(s, a):
                return plan_cost(th, s, lambda s, t: B.member_params(a, s["Tc"]), q, pieces=60, t0=b.k * DT, width=mc["width"], margin=mc["margin"], v_max=V_MAX)
            return jax.vmap(one)(S, Am).mean()
        return descend(cost, theta, mc["iters"], mc["lr"])[1]

    @full_precision
    def apply(pp, c, obs_belief, done, key):
        obs, b = obs_belief
        m = mc if pp is None else dict(mc, **pp)
        q, k = _f(obs["charge_Ah"]), b.k
        first = obs["time"] == 0
        th = jnp.where(first[:, None], _f(theta0), c.theta)
        if pp is not None and "every" in pp:
            check_period(m["every"])
        go = (k % m["every"] == 0) & ~(done & ~first)
        th = jax.lax.cond(jnp.any(go), lambda: jnp.where(go[:, None], jax.vmap(lambda t, b, q: plan(t, b, q, m))(th, b, q), th), lambda: th)
        return _to_action(jax.vmap(current)(_f(base) + m["gain"] * (th - _f(theta0)), q)), PlanCarry(th, k)
    return Policy(apply, lambda n: PlanCarry(jnp.broadcast_to(_f(theta0), (n, N_KNOTS)), jnp.full(n, -1, jnp.int32)))


# ------------------------------------------------------------------------------- feedback network on the readings
_X0 = np.array([0.44, 4.4, 3.5, 34.0, 28.0])           # charge, current, voltage, surface temperature, first temperature
_XS = np.array([0.26, 2.5, 0.05, 2.5, 1.0])
_MEM = 0.1                                             # Ah, memory of the running averages


def feedback_init(key, hidden=32):
    k1, k2 = jax.random.split(key)
    return {"w1": _f(jax.random.normal(k1, (8, hidden)) / np.sqrt(8)), "b1": jnp.zeros(hidden), "w2": _f(jax.random.normal(k2, (hidden, hidden)) / np.sqrt(hidden)),
            "b2": jnp.zeros(hidden), "w3": jnp.zeros((hidden, 1)), "b3": jnp.zeros(1)}


def _feedback_current(w, x, avg, blind):
    """x: [5] readings (see _X0); avg: [3] running averages of current, voltage, surface temperature."""
    z = (x - _f(_X0)) / _f(_XS)
    za = (avg - _f(_X0[1:4])) / _f(_XS[1:4])
    if blind:
        z, za = z * _f(np.array([1.0, 1, 0, 0, 0])), za * _f(np.array([1.0, 0, 0]))
    h = jnp.concatenate([z, za])
    h = jnp.tanh(h @ w["w1"] + w["b1"])
    h = jnp.tanh(h @ w["w2"] + w["b2"])
    th = jnp.interp(x[0], _f(KNOTS), w["theta"]) + (h @ w["w3"] + w["b3"])[0]
    return I_MIN + (I_MAX - I_MIN) * jax.nn.sigmoid(jnp.clip(th, -6.2, 6.2))


def _average(avg, x, dq):
    r = jnp.exp(-dq / _MEM)
    return r * avg + (1 - r) * x[1:4]


def feedback_cost(w, st, noise, amb, T_first, width, blind=False):
    """Cost of one charge under the network, integrated in the charge domain on the true cell st.cell."""
    n = noise.shape[0]
    dq = Q_TARGET / n
    x0 = _f(jnp.stack([st.q, 0.0 * st.v, st.v, T_first, T_first]))

    def body(c, k):
        s, x, avg, t = c
        P = true_params(st.cell, amb[k], s["Tc"])
        i = jnp.minimum(limited_current(P, s, -_feedback_current(w, x, avg, blind), V_MAX, iters=8), -0.05)
        dt = dq * 3600.0 / -i
        s2, al = M.step(P, make_ops(P, s, dt), s, i, dt)
        m, phi = dt / 60.0, al["phi_sep"]
        J = m + _COST["c_viol"] * m * (jax.nn.sigmoid((0.5 * width - phi) / width) + jax.nn.relu(0.5 * width - phi) / 0.01
                                       + jax.nn.sigmoid((s["Ts"] - (_COST["T_lim"] + 273.15)) / 0.1))
        x2 = jnp.stack([(k + 1) * dq, -i, al["V"] + noise[k, 0], s2["Ts"] - 273.15 + noise[k, 1], T_first])
        return (s2, x2, _average(avg, x2, dq), t + m), J
    (sN, _, _, t), J = jax.lax.scan(jax.checkpoint(body), (st.s, x0, x0[1:4], _f(0.0)), jnp.arange(n))
    lost = (sN["q_sei"] - st.s["q_sei"] + sN["q_pl"] - st.s["q_pl"]) * 1e6
    return J.sum() + _COST["c_age"] * lost + 3.0 * jax.nn.relu(t - 21.5)


def feedback(w, blind=False) -> Policy:
    """The network as a policy on the readings (obs_level "sensors")."""
    w = {k: np.asarray(v) for k, v in w.items()}

    def one(pp, c, obs, first):
        T1 = jnp.where(first, obs["surface_temp_C"], c["T1"])
        x = _f(jnp.stack([obs["charge_Ah"], obs["current_A"], obs["voltage_V"], obs["surface_temp_C"], T1]))
        avg = jnp.where(first, x[1:4], _average(c["avg"], x, x[0] - c["q"]))
        return _feedback_current(jax.tree.map(_f, pp), x, avg, blind), {"T1": T1, "avg": avg, "q": x[0]}

    @full_precision
    def apply(pp, c, obs, done, key):
        i, c = jax.vmap(lambda c, o, f: one(w if pp is None else pp, c, o, f))(c, obs, obs["time"] == 0)
        return _to_action(i), c
    return Policy(apply, lambda n: {"T1": jnp.zeros(n), "avg": jnp.zeros((n, 3)), "q": jnp.zeros(n)})

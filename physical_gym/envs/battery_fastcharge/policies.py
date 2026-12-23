# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Baseline policies of `battery-fastcharge`: random, tuned charging rules and the twin MPC.

All of them see observations only. The MPC is the scenario's controller (a
64-member ensemble square-root filter on current and voltage, and gradient descent on a 20-segment current plan through
the calibrated model) written as pure functions, so that it runs in batches inside `physical_gym.core.rollout`.
It was compared with the original scripts cell by cell (docs/envs/battery_fastcharge/env_port_check.json).
"""
from __future__ import annotations

import json
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core.rollout import Policy, random_policy

from .env import (_TWIN, DT, HERE, I_MAX, M, N_MAX, P_CAL, Q_NOM, Q_TARGET, V_MAX, _COST, _f, full_precision,
                         limited_current, make_ops)

SEG, N_SEG = 10, 20                    # plan: 20 segments of 40 s
RESULTS = HERE / "data"
MPC_CFG = json.load(open(RESULTS / "control_tuning.json"))["mpc_cfg"]
BEST_DATASET_POLICY = (5.6, 36.0, 4.3)      # data/control_tuning.json: best_dataset_policy, "5.6C(36%)-4.3C"


# --------------------------------------------------------------------------------------------------- rules
def _to_action(current_A):
    return (2.0 * current_A / I_MAX - 1.0).astype(jnp.float32)[:, None]


def two_step(c1, q1, c2) -> Policy:
    """Dataset protocol 'C1(Q1%)-C2': C1 until Q1 % of nominal capacity, then C2 (rates in C = 1.1 A)."""
    def apply(pp, carry, obs, done, key):
        c = jnp.where(obs["charge_Ah"] < q1 / 100.0 * Q_NOM, c1, c2)
        return _to_action(c * Q_NOM), carry
    return Policy(apply, lambda n: ())


def hold_then_taper(c1=None, q1=None, c_end=None) -> Policy:
    """C1 until Q1 % of nominal capacity, then falling linearly in delivered charge to C_end at 80 % (rates in C). The three numbers can also
    be passed as policy parameters."""
    def apply(pp, carry, obs, done, key):
        a, q, b = (c1, q1, c_end) if pp is None else pp
        x = jnp.clip((obs["charge_Ah"] - q / 100.0 * Q_NOM) / (Q_TARGET - q / 100.0 * Q_NOM), 0.0, 1.0)
        return _to_action((a + (b - a) * x) * Q_NOM), carry
    return Policy(apply, lambda n: ())


def taper(knots_C, k_T=0.0) -> Policy:
    """Multi-stage rule: C-rate linear between equidistant knots in delivered charge (0 to 80 %), scaled by
    1 + k_T (T_surface - 33 degC)."""
    knots_C = np.asarray(knots_C, float)
    grid = np.linspace(0.0, Q_TARGET, len(knots_C))

    def apply(pp, carry, obs, done, key):
        c = jnp.interp(obs["charge_Ah"], _f(grid), _f(knots_C)) * (1.0 + k_T * (obs["surface_temp_C"] - 33.0))
        return _to_action(jnp.clip(c * Q_NOM, 0.0, I_MAX)), carry
    return Policy(apply, lambda n: ())


# ------------------------------------------------------------------------------------- twin: ensemble filter
AUG = ("R_contact", "dU_p", "lm_p", "le_n", "le_p", "T_amb", "lR_sa")        # parameters of the registered filter
AUG_V1 = AUG + ("lD_n", "ln_E_D", "lR_cs", "lk_sei", "li0_pl")              # the version 1 filter
NX_STATE = 2 * M.NR + M.NX + 2


def member_params(a, T_core):
    """Model parameters of one member; a: AUG or AUG_V1. With the latter the diffusivities follow the member's own
    activation energy at the core temperature."""
    P = P_CAL
    P = dict(P, R_contact=a[0], dU_p=a[1], m_p=P["m_p"] * jnp.exp(a[2]), eps_s_n=P["eps_s_n"] * jnp.exp(a[3]),
             eps_s_p=P["eps_s_p"] * jnp.exp(a[4]), T_amb=a[5], R_sa=P["R_sa"] * jnp.exp(a[6]))
    if a.shape[0] == len(AUG_V1):
        f = M.arrh(activation_energy(a), T_core)
        P.update(D_n=P["D_n"] * jnp.exp(a[7]) * f, D_p=P["D_p"] * f, D_e=P["D_e"] * f, R_cs=P["R_cs"] * jnp.exp(a[9]),
                 k_sei=P["k_sei"] * jnp.exp(a[10]), i0_pl=P["i0_pl"] * jnp.exp(a[11]))
    return P


def activation_energy(a):
    return jnp.exp(jnp.minimum(a[8], math.log(1e5))) if a.shape[0] == len(AUG_V1) else _f(0.0)


def _pack(s, a):
    P = P_CAL
    return jnp.concatenate([s["cn"] / P["cmax_n"], s["cp"] / P["cmax_p"], s["ce"] / P["c_e0"], s["Tc"][None], s["Ts"][None], a])


def _unpack(z, s):
    P, nr, nx = P_CAL, M.NR, M.NX
    cn = jnp.clip(z[:nr], 2e-3, 1 - 2e-3) * P["cmax_n"]
    cp = jnp.clip(z[nr:2 * nr], 2e-3, 1 - 2e-3) * P["cmax_p"]
    ce = jnp.maximum(z[2 * nr:2 * nr + nx], 0.05) * P["c_e0"]
    return dict(s, cn=cn, cp=cp, ce=ce, Tc=z[2 * nr + nx], Ts=z[2 * nr + nx + 1]), z[2 * nr + nx + 2:]


def ensrf(Z, v_pred, v_obs, r, loc):
    """Scalar-observation ensemble square-root update; Z [members, D]."""
    n = Z.shape[0]
    zm, vm = Z.mean(0), v_pred.mean()
    dz, dv = Z - zm, v_pred - vm
    c_zv = dz.T @ dv / (n - 1)
    c_vv = dv @ dv / (n - 1)
    K = loc * c_zv / (c_vv + r)
    alpha = 1.0 / (1.0 + jnp.sqrt(r / (c_vv + r)))
    return zm + K * (v_obs - vm) + dz - alpha * dv[:, None] * K[None, :]


N_MEMBERS, SIG_V, V_WINDOW = _TWIN["n_ens"], _TWIN["sig_v"], (_TWIN["v_lo"], _TWIN["v_hi"])


def filter_prior(key, T0_K, n=N_MEMBERS, prior=None):
    """Ensemble at the start of a charge from one surface-temperature reading. prior=None: the registered filter. Otherwise the
    version 1 filter with a prior as env.estimator_prior() returns it; its sample mean is the prior mean exactly."""
    sd, P = _TWIN["sd0"], P_CAL
    if prior is None:
        z = jax.random.normal(key, (10, n))
        A = [P["R_contact"] + sd["R_contact"] * z[0], P["dU_p"] + sd["dU_p"] * z[1], sd["lm_p"] * z[2], sd["le_n"] * z[3],
             sd["le_p"] * z[4], T0_K - (3.0 + _TWIN["delta_bias"] + _TWIN["delta_sd"] * z[5]), sd["lR_sa"] * z[6]]
        x0, y0, dT = sd["x0"] * z[7], sd["y0"] * z[8], sd["Tc"] * z[9]
    else:
        z = jax.random.normal(key, (len(prior), n))
        z = z - z.mean(1, keepdims=True)
        d = {k: prior[k][0] + prior[k][1] * z[j] for j, k in enumerate(sorted(prior))}
        A = [P["R_contact"] + d["R_contact"], P["dU_p"] + d["dU_p"], d["m_p"], d["eps_s_n"], d["eps_s_p"], T0_K - d["excess"], d["R_sa"],
             d["D_n"], d["E_D"], d["R_cs"], d["k_sei"], d["i0_pl"]]
        x0, y0, dT = d["x0"], d["y0"], d["Tc"]
    x0, y0 = jnp.clip(P["x0"] + x0, 0.005, 0.2), jnp.clip(P["y0"] + y0, 0.3, 0.95)
    S = {"cn": x0[:, None] * P["cmax_n"] * jnp.ones((n, M.NR)), "cp": y0[:, None] * P["cmax_p"] * jnp.ones((n, M.NR)),
         "ce": P["c_e0"] * jnp.ones((n, M.NX)), "Tc": T0_K + dT, "Ts": T0_K * jnp.ones(n),
         "q_sei": jnp.zeros(n), "q_pl": jnp.zeros(n)}
    return jax.tree.map(_f, S), _f(jnp.stack(A, 1))


_THERMAL = np.r_[NX_STATE - 2:NX_STATE, NX_STATE + 5, NX_STATE + 6]      # core, surface, ambient, surface resistance


def _localisation(nz):
    """Weights of the voltage and of the temperature correction on each component."""
    v, t = np.ones(nz), np.zeros(nz)
    th = np.r_[_THERMAL, NX_STATE + 9] if nz > NX_STATE + len(AUG) else _THERMAL
    v[th], t[th] = _TWIN["loc_T"], 1.0
    return _f(v), _f(t)


_RW = np.array([_TWIN["rw"][k] for k in ("R_contact", "dU_p", "lm_p", "le_n", "le_p")] + [_TWIN["q_amb"], _TWIN["rw"]["lR_sa"]])


def filter_tick(S, A, key, i_dis, v, T_C=None, sig_v=SIG_V, sig_T=None, q_amb=_TWIN["q_amb"], stats=False):
    """Analysis on the voltage of the finished step, then forecast to the next step. With sig_T [K] the surface temperature read
    at the end of the step corrects the thermal states and parameters (the filter of version 1 does; without it the readings of the temperature are not used). q_amb [K] is the
    random walk of the ambient per step. stats=True also returns the ensemble mean and variance of both readings before they are used."""
    upd = (v > V_WINDOW[0]) & (v < V_WINDOW[1])
    v_pred = jax.vmap(lambda s, a: M.algebraic(member_params(a, s["Tc"]), s, i_dis)["V"])(S, A)
    Z = jax.vmap(_pack)(S, A)
    loc_v, loc_T = _localisation(Z.shape[1])
    Z = jnp.where(upd, ensrf(Z, v_pred, v, sig_v ** 2, loc_v), Z)
    S, A = jax.vmap(_unpack)(Z, S)

    def forecast(s, a):
        P = member_params(a, s["Tc"])
        return M.step(P, make_ops(P), s, i_dis, DT, v_heat=v)[0]
    S = jax.vmap(forecast)(S, A)
    key, k1 = jax.random.split(key)
    A = A.at[:, :len(_RW)].add(_f(_RW).at[5].set(q_amb) * jax.random.normal(k1, (A.shape[0], len(_RW))))
    T_pred = S["Ts"]
    if sig_T is not None:
        S, A = jax.vmap(_unpack)(ensrf(jax.vmap(_pack)(S, A), S["Ts"], T_C + 273.15, sig_T ** 2, loc_T), S)
    if stats:
        return S, A, key, jnp.stack([v_pred.mean(), jnp.var(v_pred, ddof=1), T_pred.mean() - 273.15, jnp.var(T_pred, ddof=1), upd])
    return S, A, key


# ------------------------------------------------------------------------------------------------- planner
def plan_cost(theta, s, a, q0, mc):
    """Cost of a current plan simulated through the calibrated model (original control experiment)."""
    P = member_params(a, None)
    op = make_ops(P)
    c_age, c_viol, T_lim = _COST["c_age"], _COST["c_viol"], _COST["T_lim"]
    u = I_MAX * jax.nn.sigmoid(jnp.repeat(theta, SEG))

    def body(carry, uk):
        s, q = carry
        g = jax.nn.sigmoid((Q_TARGET - q) / 0.004)
        i = limited_current(P, s, -uk * g, V_MAX - mc["v_margin"], iters=5)
        s2, al = M.step(P, op, s, i, DT)
        run = (g * DT / 60.0 + c_viol * DT / 60.0 * (jax.nn.sigmoid((mc["phi_margin"] - al["phi_sep"]) / 0.004) * g
                                                     + jax.nn.sigmoid((s["Ts"] - (T_lim + 273.15 - mc["T_margin"])) / 0.3)))
        return (s2, q - i * DT / 3600.0), run
    (sN, qN), run = jax.lax.scan(body, (s, q0), u)
    side = (sN["q_sei"] - s["q_sei"] + sN["q_pl"] - s["q_pl"]) * 1e6
    short = jax.nn.relu(Q_TARGET - qN) / (I_MAX * 0.5) * 60.0
    return jnp.sum(run) + c_age * side + 3.0 * short


def start_candidates():
    """Constant and two-level starting plans of the first solve (original control experiment)."""
    rates = (3.0, 3.6, 4.4, 4.8, 5.2, 5.6, 6.0, 7.0, 7.9)

    def lg(c):
        return float(np.log(c / (I_MAX / Q_NOM - c)))
    out = [np.full(N_SEG, lg(c)) for c in rates]
    for c1 in rates:
        for c2 in rates:
            for n1 in (2, 4, 6, 8, 10, 12) if c1 != c2 else ():
                th = np.full(N_SEG, lg(c2))
                th[:n1] = lg(c1)
                out.append(th)
    return np.stack(out)


_CANDS = start_candidates()


def descend(theta, s, a, q, mc, n):
    """n Adam steps on the plan; returns the best (cost, plan) seen, including the starting plan."""
    vg = jax.value_and_grad(plan_cost)

    def body(c, t):
        th, m, v, best, best_th = c
        val, g = vg(th, s, a, q, mc)
        better = jnp.isfinite(val) & (val < best)
        best, best_th = jnp.where(better, val, best), jnp.where(better, th, best_th)
        g = jnp.nan_to_num(g)
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g * g
        th = jnp.clip(th - mc["lr"] * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.99 ** t)) + 1e-8), -6.0, 6.0)
        return (th, m, v, best, best_th), None
    z = jnp.zeros(N_SEG, theta.dtype)
    (_, _, _, best, best_th), _ = jax.lax.scan(body, (theta, z, z, _f(jnp.inf), theta), _f(jnp.arange(1, n + 2)))
    return best, best_th


def first_plan(s, a, q, mc):
    c = jax.vmap(lambda th: plan_cost(th, s, a, q, mc))(_f(_CANDS))
    _, top = jax.lax.top_k(-jnp.where(jnp.isfinite(c), c, jnp.inf), mc["n_starts"])
    J, th = jax.vmap(lambda th: descend(th, s, a, q, mc, mc["iters_first"]))(_f(_CANDS)[top])
    return th[jnp.argmin(J)]


def next_plan(theta, s, a, q, mc):
    return descend(jnp.concatenate([theta[1:], theta[-1:]]), s, a, q, mc, mc["iters"])[1]


class MPCCarry(NamedTuple):
    S: dict              # [N, members, ...] ensemble of model states
    A: jax.Array         # [N, members, 7] parameters (AUG)
    key: jax.Array       # [N, 2] filter noise
    theta: jax.Array     # [N, 20] current plan (logits)
    k: jax.Array         # [N] step index of the last processed observation


def _mean(S, A):
    return jax.tree.map(lambda x: x.mean(0), S), A.mean(0)


def _pick(c, a, b):
    return jax.tree.map(lambda x, y: jnp.where(c.reshape(c.shape + (1,) * (x.ndim - 1)), x, y), a, b)


def mpc_update(carry: MPCCarry, obs, prior, mc=MPC_CFG, done=False):
    """Filter and plan for one observation batch; `prior` = (S, A, keys) used where the episode starts."""
    k = jnp.round(obs["time"] * N_MAX).astype(jnp.int32)
    first = k == 0
    # `done` marks the first observation of an episode; with k > 0 it is a finished, frozen episode: nothing to do
    new = (k != carry.k) & ~(jnp.asarray(done) & ~first)
    i_dis, v, q = -_f(obs["current_A"]), _f(obs["voltage_V"]), _f(obs["charge_Ah"])
    held = (carry.S, carry.A, carry.key)
    f = _pick(new & ~first, jax.vmap(filter_tick)(*held, i_dis, v), held)
    S, A, key = _pick(first, prior, f)
    s, a = jax.vmap(_mean)(S, A)
    replan = new & ~first & (k % SEG == 0)
    th = carry.theta
    th = jax.lax.cond(jnp.any(first), lambda: _pick(first, jax.vmap(lambda *x: first_plan(*x, mc))(s, a, q), th), lambda: th)
    th = jax.lax.cond(jnp.any(replan), lambda: _pick(replan, jax.vmap(lambda *x: next_plan(*x, mc))(th, s, a, q), th), lambda: th)
    return MPCCarry(S, A, key, th, k), I_MAX * jax.nn.sigmoid(th[:, 0])


def twin_mpc(cfg=None) -> Policy:
    """Twin MPC. `cfg` overrides entries of the scenario's registered controller settings (MPC_CFG)."""
    mc = dict(MPC_CFG, **(cfg or {}))

    @full_precision
    def apply(pp, carry, obs, done, key):
        n = obs["time"].shape[0]
        k1, k2 = jax.random.split(key)
        S, A = jax.vmap(filter_prior)(jax.random.split(k1, n), _f(obs["surface_temp_C"]) + 273.15)
        carry, current = mpc_update(carry, obs, (S, A, jax.random.split(k2, n)), mc if pp is None else dict(mc, **pp), done)
        return _to_action(current), carry

    def init_carry(n):
        m, z = _TWIN["n_ens"], lambda *s: _f(jnp.zeros((n,) + s))
        S = {"cn": z(m, M.NR), "cp": z(m, M.NR), "ce": z(m, M.NX), "Tc": z(m), "Ts": z(m), "q_sei": z(m), "q_pl": z(m)}
        return MPCCarry(S, z(m, len(AUG)), jnp.zeros((n, 2), jnp.uint32), z(N_SEG), jnp.full(n, -1, jnp.int32))
    return Policy(apply, init_carry)


# ------------------------------------------------------------------------------------------------ registry
def _result(name):
    return json.load(open(RESULTS / name))


def tuned_taper() -> Policy:
    """Six knots and a temperature gain, tuned on the plant by random search."""
    r = _result("env_rule_tuning.json")["rule"]
    return taper(r["knots_C"], r["k_T"])


def rule_36() -> Policy:
    """hold_then_taper, best of 36 settings on the plant."""
    return hold_then_taper(*_result("env_rule_36_tuning.json")["cfg"])


def tuned_rule() -> Policy:
    """The best single current-over-charge profile: 23 knots, tuned on the plant."""
    from . import planner
    return planner.profile(_result("env_profile_plant.json")["theta"])


def tuned_mpc() -> Policy:
    """Twin MPC with the settings tuned for the environment."""
    return twin_mpc(_result("env_mpc_tuning.json")["cfg"])




CAUTIOUS_DEV_STEPS = 158_362      # the development run of twin_mpc on the device that led to twin_mpc_cautious


def belief_mpc(env, cfg=None, start="env_profile_twin_v1.json", **estimator_options) -> Policy:
    """The version 1 MPC: env.estimator() for state and parameters, then descent on the 23-knot current profile through the twin.
    It starts every charge from the profile that is best on the twin, and `cfg` was chosen on the twin, so
    the device contributes nothing but the readings behind the filter's error levels."""
    from physical_gym import assim
    from . import planner
    pol = planner.belief_planner(_result(start)["theta"], _result("env_mpc_v1_tuning.json")["cfg"] if cfg is None else cfg)
    return assim.belief_policy(env.estimator(**estimator_options), pol, env, env.default_params(), use_belief=True)


_INFO = {
    "random": {"trials": 0, "plant_steps": 0, "twin_steps": 0, "note": "uniform current"},
    "rule": {"trials": 36, "twin_steps": 0, "label": "rule within 36 settings", "note": "constant current, then a linear taper; three numbers, a fixed grid of 36 settings x 256 charges"},
    "rule_over_cap": {"trials": 600, "over_cap": True, "twin_steps": 0, "label": "best single profile (over the tuning budget)",
             "note": "23 knots of current over delivered charge (data/env_profile_plant.json), gradient descent through the plant "
                     "simulator: 600 iterations x 256 cells x 80 pieces of a charge, started from rule_taper_over_cap, whose steps are included"},
    "rule_taper_over_cap": {"trials": 7680, "over_cap": True, "twin_steps": 0, "note": "6 knots, cross-entropy method, 3 restarts"},
    "rule_dataset": {"trials": 0, "plant_steps": 0, "twin_steps": 0, "note": "best protocol of the public dataset, chosen in the original experiment"},
    "rule_8C": {"trials": 0, "plant_steps": 0, "twin_steps": 0, "note": "constant 8 C"},
    "twin_mpc_script": {"trials": 0, "plant_steps": 0, "twin_steps": 0, "note": "settings of the original experiment"},
    "oracle": {"trials": 0, "plant_steps": 0, "twin_steps": 0, "label": "oracle: true cell known, future ambient drift unknown",
               "note": "needs obs_level='full'. Each cell's own profile, optimised through the plant model; not an absolute bound"},
}


def info(env) -> dict:
    """How each baseline was made. "plant_steps" counts every device step behind it, also those of the rule a search started from;
    "filter_plant_steps" (where the reconstruction is used) the part of them that only served to set the filter's error levels."""
    d = {k: dict(v) for k, v in _INFO.items()}
    d["rule"]["plant_steps"] = _result("env_rule_36_tuning.json")["plant_steps_used"]
    d["rule_taper_over_cap"]["plant_steps"] = _result("env_rule_tuning.json")["plant_steps_used"]
    d["rule_over_cap"]["plant_steps"] = d["rule_taper_over_cap"]["plant_steps"] + _result("env_profile_plant.json")["model_steps"]
    d["oracle"]["plant_steps"] = d["rule_over_cap"]["plant_steps"]           # it starts from that profile
    if env.version:
        t, n = _result("env_mpc_v1_tuning.json"), _result("env_error_levels.json")["plant_steps"]
        d["twin_mpc"] = {"trials": t["settings_tried"], "plant_steps": n, "filter_plant_steps": n,
                         "twin_steps": _result("env_profile_twin_v1.json")["model_steps"] + _result("env_rule_twin_tuning.json")["twin_steps_used"] + t["twin_steps_as_device"],
                         "note": "settings and starting profile chosen on the twin. Plant steps: readings of 256 charges that set the filter's error levels "
                                 ". Twin steps leave out the filter's and planner's own model steps"}
        d["twin_mpc_cautious"] = dict(d["twin_mpc"], plant_steps=n + CAUTIOUS_DEV_STEPS, note="as twin_mpc, but the setting may plate in a third as many charges of the twin. "
                                      "Added after twin_mpc had been seen on the device's development cells; the steps of that run are included")
    return d


def baselines(env) -> dict:
    """random; rule (three numbers, best of 36 settings); twin_mpc and twin_mpc_cautious, a setting that plates less often. Tuned far
    beyond the budget of 36 settings, as the strongest opponents: rule_over_cap (the best single profile, 23 knots) and rule_taper_over_cap (6
    knots). For reference: rule_dataset (best protocol of the dataset on the scenario's tuning cells), rule_8C, twin_mpc_script (the
    scenario's registered MPC). With obs_level="full" oracle takes the place of twin_mpc."""
    out = {"random": random_policy(env, env.default_params()), "rule": rule_36(), "rule_over_cap": tuned_rule(), "rule_taper_over_cap": tuned_taper(), "rule_dataset": two_step(*BEST_DATASET_POLICY), "rule_8C": two_step(8.0, 80.0, 8.0), "twin_mpc_script": twin_mpc()}
    if env.obs_level == "full":                  # the estimator refuses an environment that shows the true state
        from . import planner
        out["oracle"] = planner.oracle()
    else:
        out["twin_mpc"] = belief_mpc(env) if env.version else tuned_mpc()
        if env.version:
            out["twin_mpc_cautious"] = belief_mpc(env, _result("env_mpc_v1_tuning.json")["cautious"]["cfg"])
    return out

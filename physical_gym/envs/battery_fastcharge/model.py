# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Single-particle model with electrolyte (SPMe), two-node thermal model and SEI / lithium-plating side
reactions for an LFP/graphite cylindrical cell, written in JAX.

Sign convention: ``i_dis`` [A] is positive on discharge (the convention of Marquis et al. 2019 and PyBaMM).
The dataset logs charge-positive current.

Equations (sources in data/params_base.json and docs/envs/battery_fastcharge.md):
  particles     dc/dt = D/r^2 d/dr(r^2 dc/dr),  -D dc/dr|R = j            (Fick, one particle per electrode)
  electrolyte   eps dc_e/dt = d/dx(D_e eps^b dc_e/dx) + (1-t+) a j           (x-averaged reaction source)
  voltage       V = U_p - U_n + eta_p - eta_n + eta_conc + dphi_e + dphi_s - i (R_contact + R_film)
  thermal       C_c dT_c/dt = Q - (T_c-T_s)/R_cs ;  C_s dT_s/dt = (T_c-T_s)/R_cs - (T_s-T_amb)/R_sa
  SEI           mixed kinetic / solvent-diffusion limited (Safari et al. 2009)
  plating       irreversible cathodic Tafel current on the graphite surface at the separator side

State is a flat dict of arrays so that it can be vmapped (ensemble) and scanned (time).
"""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp

F = 96485.33212
RG = 8.314462618
NR = 16            # radial shells per particle
NN, NS, NP = 6, 4, 8   # electrolyte cells: negative / separator / positive
NX = NN + NS + NP
T_REF = 298.15

HERE = Path(__file__).resolve().parent


def load_base():
    """Base parameter set (floats).  Every entry carries its source in data/params_base.json."""
    raw = json.load(open(HERE / "data" / "params_base.json"))
    return {k: float(v["value"]) for k, v in raw["parameters"].items()}


def load_calibrated():
    """Base set with the multipliers fitted on the calibration batch."""
    return apply_theta(load_base(), json.load(open(HERE / "data" / "params_env.json"))["theta"])


# Calibration acts through log-multipliers (theta = 0 is the base set) on these entries, or offsets where noted.
THETA_MULT = ("A_cell", "D_n", "D_p", "m_n", "m_p", "D_e", "C_core", "C_surf", "R_cs", "R_sa",
              "k_sei", "D_sei", "i0_pl", "eps_s_n", "eps_s_p")
THETA_ADD = ("x0", "y0", "T_amb", "T_off", "R_contact", "dU_p", "r_off")


def apply_theta(P, theta):
    P = dict(P)
    for k, v in theta.items():
        if k in THETA_MULT:
            P[k] = P[k] * jnp.exp(v)
        elif k in THETA_ADD:
            P[k] = P[k] + v
        else:
            raise KeyError(k)
    return P


# ---------------------------------------------------------------------------------------------------------------
# open-circuit potentials
def U_n(x):
    """Graphite OCP [V] vs stoichiometry (Chen et al. 2020, eq. 9; the function PyBaMM's Prada2013 set uses)."""
    return (1.9793 * jnp.exp(-39.3631 * x) + 0.2482 - 0.0909 * jnp.tanh(29.8538 * (x - 0.1234))
            - 0.04478 * jnp.tanh(14.9159 * (x - 0.2769)) - 0.0205 * jnp.tanh(30.4444 * (x - 0.6103)))


def U_p(y):
    """LFP OCP [V] vs stoichiometry (Afshar et al. 2017 fit as shipped with PyBaMM's Prada2013 set)."""
    return 3.4077 - 0.020269 * y + 0.5 * jnp.exp(-150.0 * y) - 0.9 * jnp.exp(-30.0 * (1.0 - y))


def kappa_e(c):
    """Electrolyte conductivity [S/m] of LiPF6 in EC:EMC 3:7 at 298 K, c in mol/m3 (polynomial of Prada et al. 2013
    as shipped in PyBaMM's Prada2013 set; no temperature dependence is given there and none is applied)."""
    x = c / 1e6
    return (4.1253e-4 + 5.007 * x - 4721.2 * x ** 2 + 1.5094e6 * x ** 3 - 1.6018e8 * x ** 4) * 1e3


def arrh(E, T):
    return jnp.exp(E / RG * (1.0 / T_REF - 1.0 / T))


# ---------------------------------------------------------------------------------------------------------------
# discretisation (normalised radius rho in [0, 1], equal-width shells; finite volumes)
def _particle_matrices():
    import numpy as np
    dr = 1.0 / NR
    rf = np.arange(NR + 1) * dr
    vol = (rf[1:] ** 3 - rf[:-1] ** 3) / 3.0
    A = np.zeros((NR, NR))
    for i in range(NR - 1):
        g = rf[i + 1] ** 2 / dr
        A[i, i] -= g / vol[i]
        A[i, i + 1] += g / vol[i]
        A[i + 1, i + 1] -= g / vol[i + 1]
        A[i + 1, i] += g / vol[i + 1]
    b = np.zeros(NR)
    b[-1] = -1.0 / vol[-1]
    return jnp.asarray(A), jnp.asarray(b), jnp.asarray(3.0 * vol), dr


PA, PB, PW, DRHO = _particle_matrices()      # PW: volume weights summing to 1
EYE_R = jnp.eye(NR)
EYE_X = jnp.eye(NX)
RHO_C = (jnp.arange(NR) + 0.5) * DRHO        # shell centres (normalised radius)


def particle_op(D, Rp, dt):
    """Backward-Euler operator of one particle: c_new = Minv @ (c + dt * PB * j / Rp), j [mol/m2/s] leaving the surface.
    Solid diffusivity does not depend on temperature in this model, so the operator is built once per rollout."""
    return jnp.linalg.inv(EYE_R - dt * D / Rp ** 2 * PA)


def surface_conc(c, j, D, Rp):
    """Surface concentration from the two outer shells and the known surface gradient (second order)."""
    g = -j * Rp / D
    return c[-1] + 0.375 * g * DRHO + 0.125 * (c[-1] - c[-2])


def _x_grid(P):
    dx = jnp.concatenate([jnp.full(NN, P["L_n"] / NN), jnp.full(NS, P["L_s"] / NS), jnp.full(NP, P["L_p"] / NP)])
    return dx


def electrolyte_op(P, eps_n, dt):
    """Backward-Euler operator of the electrolyte salt balance (constant D_e) and the source per ampere:
    ce_new = Einv @ (ce + dt * src1 * i_dis). Built once per rollout with the porosity at its start."""
    dx = _x_grid(P)
    eps = jnp.concatenate([jnp.full(NN, 1.0) * eps_n, jnp.full(NS, P["eps_s"]), jnp.full(NP, P["eps_p"])])
    De = P["D_e"] * eps ** P["brug"]
    g = 1.0 / (0.5 * dx[:-1] / De[:-1] + 0.5 * dx[1:] / De[1:])      # face conductance between cell centres
    L = jnp.zeros((NX, NX))
    idx = jnp.arange(NX - 1)
    L = L.at[idx, idx].add(-g).at[idx, idx + 1].add(g).at[idx + 1, idx + 1].add(-g).at[idx + 1, idx].add(g)
    L = L / (eps * dx)[:, None]
    k = (1 - P["t_plus"]) / (F * P["A_cell"])
    src1 = jnp.concatenate([jnp.full(NN, k / P["L_n"]), jnp.zeros(NS), jnp.full(NP, -k / P["L_p"])]) / eps
    return jnp.linalg.inv(EYE_X - dt * L), src1


def make_ops(P, s, dt):
    _, _, eps_n = film(P, s)
    Einv, src1 = electrolyte_op(P, eps_n, dt)
    return {"Mn": particle_op(P["D_n"], P["R_n"], dt), "Mp": particle_op(P["D_p"], P["R_p"], dt), "Me": Einv, "src1": src1}


# ---------------------------------------------------------------------------------------------------------------
def init_state(P, x0=None, y0=None, T0=None):
    """Uniform particles at stoichiometries (x0, y0), rested electrolyte, both thermal nodes at T0."""
    x0 = P["x0"] if x0 is None else x0
    y0 = P["y0"] if y0 is None else y0
    T0 = P["T_amb"] if T0 is None else T0
    one = jnp.ones(())
    return {"cn": jnp.full(NR, 1.0) * x0 * P["cmax_n"], "cp": jnp.full(NR, 1.0) * y0 * P["cmax_p"],
            "ce": jnp.full(NX, 1.0) * P["c_e0"], "Tc": one * T0, "Ts": one * T0,
            "q_sei": one * 0.0, "q_pl": one * 0.0}


def _areas(P):
    a_n = 3.0 * P["eps_s_n"] / P["R_n"]
    a_p = 3.0 * P["eps_s_p"] / P["R_p"]
    return a_n, a_p, a_n * P["L_n"] * P["A_cell"], a_p * P["L_p"] * P["A_cell"]


def film(P, s):
    """SEI + plated-lithium film: thickness [m], area resistance [Ohm m2], negative porosity."""
    a_n, _, S_n, _ = _areas(P)
    L_sei = P["L_sei0"] + s["q_sei"] * 3600.0 / F * P["V_sei"] / 2.0 / S_n
    L_pl = s["q_pl"] * 3600.0 / F * P["V_li"] / S_n
    eps_n = jnp.maximum(P["eps_n"] - a_n * (L_sei - P["L_sei0"] + L_pl), 0.05)   # numerical floor, never reached in runs
    return L_sei, L_sei * P["rho_sei"], eps_n


def algebraic(P, s, i_dis):
    """Terminal voltage and all algebraic internals at state s under current i_dis."""
    T = jnp.clip(s["Tc"], 250.0, 400.0)      # numerical guard for the optimiser; logged range is 299-316 K
    a_n, a_p, S_n, S_p = _areas(P)
    L_sei, R_film, eps_n = film(P, s)
    Dn, Dp = P["D_n"], P["D_p"]
    i_n = i_dis / S_n                       # interfacial current density, + = de-intercalation [A/m2]
    i_p = -i_dis / S_p
    cs_n = jnp.clip(surface_conc(s["cn"], i_n / F, Dn, P["R_n"]), 1e-3 * P["cmax_n"], (1 - 1e-3) * P["cmax_n"])
    cs_p = jnp.clip(surface_conc(s["cp"], i_p / F, Dp, P["R_p"]), 1e-3 * P["cmax_p"], (1 - 1e-3) * P["cmax_p"])
    ce = jnp.maximum(s["ce"], 1.0)
    ce_n, ce_s, ce_p = ce[:NN].mean(), ce[NN:NN + NS].mean(), ce[NN + NS:].mean()
    i0_n = P["m_n"] * arrh(P["E_kn"], T) * jnp.sqrt(ce_n * cs_n * (P["cmax_n"] - cs_n))
    i0_p = P["m_p"] * arrh(P["E_kp"], T) * jnp.sqrt(ce_p * cs_p * (P["cmax_p"] - cs_p))
    eta_n = 2 * RG * T / F * jnp.arcsinh(i_n / (2 * i0_n))
    eta_p = 2 * RG * T / F * jnp.arcsinh(i_p / (2 * i0_p))
    un, up = U_n(cs_n / P["cmax_n"]), U_p(cs_p / P["cmax_p"]) + P["dU_p"]
    ia = i_dis / P["A_cell"]
    kn = kappa_e(ce_n) * eps_n ** P["brug"]
    ks = kappa_e(ce_s) * P["eps_s"] ** P["brug"]
    kp = kappa_e(ce_p) * P["eps_p"] ** P["brug"]
    eta_conc = 2 * (1 - P["t_plus"]) * RG * T / F * jnp.log(ce_p / ce_n)
    dphi_e = -ia * (P["L_n"] / (3 * kn) + P["L_s"] / ks + P["L_p"] / (3 * kp))
    # effective solid conductivities: Bruggeman on the solid volume fraction 1 - porosity (PyBaMM's convention)
    sig_n = P["sigma_n"] * (1.0 - P["eps_n"]) ** P["brug"]
    sig_p = P["sigma_p"] * (1.0 - P["eps_p"]) ** P["brug"]
    dphi_s = -ia / 3.0 * (P["L_n"] / sig_n + P["L_p"] / sig_p)
    r_ser = P["R_contact"] + R_film / S_n
    V = up - un + eta_p - eta_n + eta_conc + dphi_e + dphi_s - i_dis * r_ser
    # graphite surface potential against the electrolyte at the separator side (lowest on charge)
    ce_if = 0.5 * (ce[NN - 1] + ce[NN])
    phi_sep = (un + eta_n + i_n * R_film - (-ia) * P["L_n"] / (3 * kn)
               - 2 * (1 - P["t_plus"]) * RG * T / F * jnp.log(ce_if / ce_n))
    phi_avg = un + eta_n + i_n * R_film
    # side reactions (currents <= 0: cathodic, consume lithium that would otherwise intercalate)
    ks_ = P["k_sei"] * arrh(P["E_sei"], T) * jnp.exp(-0.5 * F * (phi_avg - P["U_sei"]) / (RG * T))
    i_sei = -F * P["c_sol"] * ks_ / (1.0 + ks_ * L_sei * arrh(-P["E_sei"], T) / P["D_sei"])   # this form stays finite under 32-bit gradients
    i_pl = -P["i0_pl"] * jnp.exp(-0.5 * F * phi_sep / (RG * T))
    x_avg = jnp.dot(PW, s["cn"]) / P["cmax_n"]
    y_avg = jnp.dot(PW, s["cp"]) / P["cmax_p"]
    ocv_bulk = U_p(y_avg) + P["dU_p"] - U_n(x_avg)
    q_gen = i_dis * (ocv_bulk - V)          # irreversible + mixing heat [W]; entropic heat not included
    r_ohm = (r_ser + (P["L_n"] / (3 * kn) + P["L_s"] / ks + P["L_p"] / (3 * kp)) / P["A_cell"]
             + (P["L_n"] / sig_n + P["L_p"] / sig_p) / (3 * P["A_cell"]))
    r_ct = (RG * T / F) * (1.0 / (i0_n * S_n) + 1.0 / (i0_p * S_p))     # linearised charge transfer at zero current
    r_pulse = r_ohm + P["r_off"]                # readout of the 30 ms pulse resistance (see params_base.json: r_off)
    return {"V": V, "cs_n": cs_n, "cs_p": cs_p, "eta_n": eta_n, "eta_p": eta_p, "phi_sep": phi_sep,
            "i_sei": i_sei, "i_pl": i_pl, "q_gen": q_gen, "x_avg": x_avg, "y_avg": y_avg, "ocv_bulk": ocv_bulk,
            "eps_n": eps_n, "r_pulse": r_pulse, "r_ohm": r_ohm, "r_ct": r_ct, "Dn": Dn, "Dp": Dp, "S_n": S_n, "S_p": S_p,
            "ce_n": ce_n, "ce_p": ce_p, "i_n": i_n, "i_p": i_p, "R_film": R_film}


def step(P, ops, s, i_dis, dt, v_heat=None):
    """One time step: algebraic quantities at the old state, then implicit diffusion and thermal updates.
    v_heat: if given, the heat source uses this (measured) terminal voltage instead of the model voltage."""
    a = algebraic(P, s, i_dis)
    if v_heat is not None:
        a = dict(a, q_gen=i_dis * (a["ocv_bulk"] - v_heat))
    i_side = a["i_sei"] + a["i_pl"]                       # <= 0
    j_n = (a["i_n"] - i_side) / F                         # intercalation flux only
    j_p = a["i_p"] / F
    cn = ops["Mn"] @ (s["cn"] + dt * PB * j_n / P["R_n"])
    cp = ops["Mp"] @ (s["cp"] + dt * PB * j_p / P["R_p"])
    ce = ops["Me"] @ (s["ce"] + dt * ops["src1"] * i_dis)
    # two-node thermal network, backward Euler (2x2 solved in closed form)
    a11 = P["C_core"] / dt + 1.0 / P["R_cs"]
    a12 = -1.0 / P["R_cs"]
    a22 = P["C_surf"] / dt + 1.0 / P["R_cs"] + 1.0 / P["R_sa"]
    b1 = P["C_core"] / dt * s["Tc"] + a["q_gen"]
    b2 = P["C_surf"] / dt * s["Ts"] + P["T_amb"] / P["R_sa"]
    det = a11 * a22 - a12 * a12
    Tc = (b1 * a22 - a12 * b2) / det
    Ts = (a11 * b2 - a12 * b1) / det
    q_sei = s["q_sei"] - a["i_sei"] * a["S_n"] * dt / 3600.0
    q_pl = s["q_pl"] - a["i_pl"] * a["S_n"] * dt / 3600.0
    new = {"cn": cn, "cp": cp, "ce": ce, "Tc": Tc, "Ts": Ts, "q_sei": q_sei, "q_pl": q_pl}
    return new, a


OUT_KEYS = ("V", "phi_sep", "q_gen", "x_avg", "y_avg", "cs_n", "cs_p", "i_sei", "i_pl", "r_pulse", "r_ohm", "r_ct")


def rollout(P, s0, i_dis, dt):
    """Current-driven rollout. i_dis: [n] A. Returns final state and per-step outputs (V at the step start)."""
    ops = make_ops(P, s0, dt)

    def f(s, i):
        s2, a = step(P, ops, s, i, dt)
        out = {k: a[k] for k in OUT_KEYS}
        out["Ts"] = s["Ts"]
        out["Tc"] = s["Tc"]
        return s2, out
    return jax.lax.scan(f, s0, i_dis)


def limited_current(P, s, i_cmd, v_max, iters=6):
    """Charging current actually applied when the charger holds V <= v_max: the commanded (negative) current if
    it keeps the terminal voltage below v_max, otherwise the current that puts the terminal at v_max
    (constant-voltage operation). Safeguarded secant iterations on the monotone map i -> V(i); differentiable."""
    v_cmd = algebraic(P, s, i_cmd)["V"]
    lo, hi = i_cmd, jnp.zeros_like(i_cmd)       # V(lo) may exceed v_max, V(0) is the relaxed voltage

    def body(c, _):
        lo, hi = c
        mid = 0.5 * (lo + hi)
        v = algebraic(P, s, mid)["V"]
        over = v > v_max
        return (jnp.where(over, mid, lo), jnp.where(over, hi, mid)), None
    (lo, hi), _ = jax.lax.scan(body, (lo, hi), None, length=iters)
    # one linear interpolation between the bracket ends keeps a useful gradient
    v_lo, v_hi = algebraic(P, s, lo)["V"], algebraic(P, s, hi)["V"]
    w = jnp.clip((v_max - v_hi) / jnp.where(jnp.abs(v_lo - v_hi) > 1e-9, v_lo - v_hi, 1e-9), 0.0, 1.0)
    i_cv = hi + w * (lo - hi)
    return jnp.where(v_cmd > v_max, i_cv, i_cmd)


def capacity_ah(P):
    """Electrode capacities [Ah]: negative, positive."""
    qn = F * P["eps_s_n"] * P["L_n"] * P["A_cell"] * P["cmax_n"] / 3600.0
    qp = F * P["eps_s_p"] * P["L_p"] * P["A_cell"] * P["cmax_p"] / 3600.0
    return qn, qp

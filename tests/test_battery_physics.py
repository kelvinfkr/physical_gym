# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Balances, limits and the comparison with PyBaMM, in 64 bit."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.envs.battery_fastcharge.env import M
from physical_gym.envs.classic.parity import x64

RES = Path(__file__).resolve().parents[1] / "docs/envs/battery_fastcharge"


@pytest.fixture(autouse=True)
def _double_precision():
    with x64(True):
        yield


def _p():
    return M.apply_theta(M.load_base(), {"A_cell": float(np.log(1.1 / 2.3)), "R_contact": 0.008, "D_n": 2.0})


def test_lithium_is_conserved_without_side_reactions():
    P = dict(_p(), k_sei=1e-30, i0_pl=0.0)
    i = jnp.concatenate([jnp.full(100, -4.4), jnp.zeros(20), jnp.full(80, 4.4)])
    s0 = M.init_state(P)
    s, out = M.rollout(P, s0, i, 4.0)
    qn, qp = M.capacity_ah(P)
    dq = float(-i.sum() * 4.0 / 3600.0)                 # Ah charged
    dn = float(jnp.dot(M.PW, s["cn"] - s0["cn"]) / P["cmax_n"] * qn)
    dp = float(jnp.dot(M.PW, s["cp"] - s0["cp"]) / P["cmax_p"] * qp)
    assert abs(dn - dq) < 1e-9 and abs(dp + dq) < 1e-9
    # electrolyte salt: total amount unchanged
    dx = np.asarray(M._x_grid(P))
    eps = np.concatenate([np.full(M.NN, P["eps_n"]), np.full(M.NS, P["eps_s"]), np.full(M.NP, P["eps_p"])])
    assert abs(float(np.sum(eps * dx * np.asarray(s["ce"] - s0["ce"]))) / float(np.sum(eps * dx * P["c_e0"]))) < 1e-10


def test_side_reaction_charge_is_taken_from_the_graphite():
    P = _p()
    i = jnp.full(150, -6.6)
    s0 = M.init_state(P)
    s, _ = M.rollout(P, s0, i, 4.0)
    qn, _ = M.capacity_ah(P)
    dq = float(-i.sum() * 4.0 / 3600.0)
    dn = float(jnp.dot(M.PW, s["cn"] - s0["cn"]) / P["cmax_n"] * qn)
    lost = float(s["q_sei"] + s["q_pl"])
    assert lost > 0 and abs(dq - dn - lost) < 1e-9


def test_energy_balance_of_thermal_nodes():
    P = _p()
    i = jnp.full(200, -4.4)
    s0 = M.init_state(P)
    s, out = M.rollout(P, s0, i, 4.0)
    stored = P["C_core"] * float(s["Tc"] - s0["Tc"]) + P["C_surf"] * float(s["Ts"] - s0["Ts"])
    gen = float(out["q_gen"].sum() * 4.0)
    # backward Euler: heat leaving is evaluated at the new surface temperature
    ts_new = np.concatenate([np.asarray(out["Ts"])[1:], [float(s["Ts"])]])
    lost = float(np.sum((ts_new - P["T_amb"]) / P["R_sa"]) * 4.0)
    assert abs(stored - (gen - lost)) < 1e-6 * max(gen, 1.0)


def test_voltage_limited_current_holds_the_limit():
    P = _p()
    s0 = M.init_state(P, x0=0.7, y0=0.1)
    i = M.limited_current(P, s0, jnp.asarray(-30.0), 3.6, iters=12)
    v = float(M.algebraic(P, s0, i)["V"])
    assert -30.0 < float(i) < 0 and abs(v - 3.6) < 2e-3
    i2 = M.limited_current(P, M.init_state(P, x0=0.2, y0=0.6), jnp.asarray(-1.1), 3.6)
    assert float(i2) == -1.1


def test_jit_vmap_grad():
    P = _p()
    i = jnp.full(50, -4.4)

    def f(th):
        Q = M.apply_theta(P, {"D_n": th})
        return M.rollout(Q, M.init_state(Q), i, 4.0)[1]["V"][-1]
    g = jax.jit(jax.vmap(jax.grad(f)))(jnp.array([0.0, 0.3]))
    assert np.all(np.isfinite(np.asarray(g))) and np.all(np.asarray(g) != 0)


def test_base_parameters_equal_pybamm_prada2013():
    f = RES / "pybamm_prada2013_params.json"
    if not f.exists():
        import pytest
        pytest.skip("reference dump not generated")
    ref = json.load(open(f))
    v, P = ref["values"], M.load_base()
    pairs = {"L_n": "Negative electrode thickness [m]", "L_s": "Separator thickness [m]", "L_p": "Positive electrode thickness [m]",
             "cmax_n": "Maximum concentration in negative electrode [mol.m-3]", "cmax_p": "Maximum concentration in positive electrode [mol.m-3]",
             "R_n": "Negative particle radius [m]", "R_p": "Positive particle radius [m]",
             "eps_n": "Negative electrode porosity", "eps_s": "Separator porosity", "eps_p": "Positive electrode porosity",
             "eps_s_n": "Negative electrode active material volume fraction", "eps_s_p": "Positive electrode active material volume fraction",
             "sigma_n": "Negative electrode conductivity [S.m-1]", "sigma_p": "Positive electrode conductivity [S.m-1]",
             "c_e0": "Initial concentration in electrolyte [mol.m-3]", "t_plus": "Cation transference number"}
    for k, name in pairs.items():
        assert abs(P[k] - v[name]) <= 1e-9 * abs(v[name]), k
    assert abs(P["A_cell"] - v["Electrode height [m]"] * v["Electrode width [m]"]) < 1e-12
    s = ref["samples"]
    sto = np.asarray(s["sto"])
    assert np.max(np.abs(np.asarray(M.U_n(sto)) - np.asarray(s["U_n"]))) < 1e-9
    assert np.max(np.abs(np.asarray(M.U_p(sto)) - np.asarray(s["U_p"]))) < 1e-9
    assert np.max(np.abs(np.asarray(M.kappa_e(np.asarray(s["c_e"]))) - np.asarray(s["kappa_e"]))) < 1e-9
    if isinstance(s["j0_n"], list):
        i0 = P["m_n"] * np.sqrt(1000.0 * sto * P["cmax_n"] * (1 - sto) * P["cmax_n"]) * np.exp(P["E_kn"] / M.RG * (1 / 298.15 - 1 / 298.15))
        assert np.max(np.abs(i0 / np.asarray(s["j0_n"]) - 1)) < 1e-9


def test_matches_pybamm_spme_within_tolerance():
    f = RES / "v2_pybamm.json"
    if not f.exists():
        import pytest
        pytest.skip("comparison not generated")
    r = json.load(open(f))
    assert r["spme_n_pass"] == len(r["spme_pass"]) >= 3

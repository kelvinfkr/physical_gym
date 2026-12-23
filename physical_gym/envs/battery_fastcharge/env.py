# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""`battery-fastcharge-v1` (plant) and `battery-fastcharge-twin-v1` (mechanistic twin).

Decision: every 4 s the charger sets the charging current (0 to 8 C) of one 1.1 Ah LFP/graphite 18650 cell. An
episode is one charge from the discharged state to 80 % of nominal capacity. The hardware never lets the terminal
exceed 3.6 V (it lowers the current: constant-voltage operation).

Physics: `model.py` (single-particle model with electrolyte, two-node thermal model, SEI growth and lithium
plating), called unchanged. In the plant every cell has its own activation energy of diffusion, shifted and scattered
parameters and a drifting ambient. The twin has the same equations, parameters fitted to real cells, a literature prior for
the temperature dependence of diffusion and a constant ambient (see MISMATCH).

Conventions of the plant/twin pair:
  * the instance (here: the cell) is part of the STATE. With `default_params()` every reset draws a new instance
    from the role's distribution; `sample_params(key)` pins one drawn instance; `nominal_params()` pins the centre;
  * observations never contain the instance, the hidden state or anything computed from them;
  * info["costs"] sums to -reward; info["violations"] holds booleans; info["diagnostics"] is privileged
    (offline scoring only).
"""
from __future__ import annotations

import functools
import importlib.util
import json
import math
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core import spaces as S
from physical_gym.core.env import Env

HERE = Path(__file__).resolve().parent


def _load_model():
    """Private instance of model.py whose constant matrices are built in 64 bit and kept as NumPy arrays. JAX's
    global precision flag is not touched. The environment then runs in JAX's default precision: 32 bit, or 64 bit if the user
    enables x64."""
    if hasattr(jax, "enable_x64"):
        from jax import enable_x64
    else:
        from jax.experimental import enable_x64
    spec = importlib.util.spec_from_file_location(f"{__package__}._model_for_env", HERE / "model.py")
    mod = importlib.util.module_from_spec(spec)
    with enable_x64(True):
        spec.loader.exec_module(mod)
        for k in ("PA", "PB", "PW", "EYE_R", "EYE_X", "RHO_C"):
            setattr(mod, k, np.asarray(getattr(mod, k), np.float64))
    return mod


M = _load_model()
# Fitted parameters: params_env.json (thermal model held to published values). 
P_CAL = {k: float(v) for k, v in M.load_base().items()}
for _k, _v in json.load(open(HERE / "data" / "params_env.json"))["theta"].items():
    P_CAL[_k] = P_CAL[_k] * math.exp(_v) if _k in M.THETA_MULT else P_CAL[_k] + _v

Q_NOM = 1.1                  # Ah, nominal capacity; "C" = 1.1 A
DT = 4.0                     # s
Q_TARGET = 0.8 * Q_NOM       # Ah
I_MAX = 8.0 * Q_NOM          # A, largest current among the dataset's charging policies
V_MAX = 3.6                  # V, charger limit
N_MAX = 330                  # steps (22 min)
AMB_TAU = 600.0              # s, correlation time of the ambient drift
_COST = json.load(open(HERE / "data" / "control_config.json"))
_TWIN = json.load(open(HERE / "data" / "twin_tuning.json"))["cfg"]


# ------------------------------------------------------------------------------------------------ instance
class Cell(NamedTuple):
    """One cell and its surroundings. The first 13 entries act on the calibrated parameter set exactly as
    `model.apply_theta` does (log-multipliers, or offsets for R_contact, dU_p, x0, y0, T_amb)."""
    R_contact: jax.Array   # ohm, offset
    m_p: jax.Array         # log-multiplier, LFP reaction rate
    D_n: jax.Array         # log-multiplier, graphite solid diffusivity
    eps_s_n: jax.Array     # log-multiplier, graphite active fraction
    eps_s_p: jax.Array     # log-multiplier, LFP active fraction
    R_sa: jax.Array        # log-multiplier, surface-ambient thermal resistance
    R_cs: jax.Array        # log-multiplier, core-surface thermal resistance
    k_sei: jax.Array       # log-multiplier, SEI rate
    i0_pl: jax.Array       # log-multiplier, plating exchange current
    dU_p: jax.Array        # V, offset
    x0: jax.Array          # offset, initial graphite stoichiometry
    y0: jax.Array          # offset, initial LFP stoichiometry
    T_amb: jax.Array       # K, offset of the ambient temperature
    E_D: jax.Array         # J/mol, activation energy of solid and electrolyte diffusion
    excess: jax.Array      # K, surface temperature above ambient at the start
    amb_sd: jax.Array      # K, stationary sd of the ambient drift (AR(1))


THETA = Cell._fields[:13]

# (mean, sd) of normal draws; E_D is uniform. Plant: fixed before the original control experiment. Twin: prior of the scenario's ensemble filter (data/twin_tuning.json: cfg.sd0, delta_bias,
# delta_sd), zero where the filter carries no uncertainty.
PLANT_DIST = {"R_contact": (0.8e-3, 0.8e-3), "m_p": (0.15, 0.25), "D_n": (-0.3, 0.3), "eps_s_n": (-0.02, 0.02),
              "eps_s_p": (-0.01, 0.02), "R_sa": (0.1, 0.15), "R_cs": (0.0, 0.15), "k_sei": (0.0, 0.3),
              "i0_pl": (0.3, 0.5), "dU_p": (0.004, 0.006), "x0": (0.004, 0.005), "y0": (-0.005, 0.008),
              "T_amb": (0.3, 0.7), "excess": (3.0, 0.5)}
PLANT_ED = (15e3, 45e3)
PLANT_AMB_SD = 0.4
_SD0 = _TWIN["sd0"]
TWIN_DIST = {"R_contact": (0.0, _SD0["R_contact"]), "m_p": (0.0, _SD0["lm_p"]), "D_n": (0.0, 0.0),
             "eps_s_n": (0.0, _SD0["le_n"]), "eps_s_p": (0.0, _SD0["le_p"]), "R_sa": (0.0, _SD0["lR_sa"]),
             "R_cs": (0.0, 0.0), "k_sei": (0.0, 0.0), "i0_pl": (0.0, 0.0), "dU_p": (0.0, _SD0["dU_p"]),
             "x0": (0.0, _SD0["x0"]), "y0": (0.0, _SD0["y0"]), "T_amb": (0.0, 1.0),
             "excess": (3.0 + _TWIN["delta_bias"], _TWIN["delta_sd"])}

# What the version 1 twin and its filter assume about diffusion, chosen without looking at the plant.
# E_D [J/mol], log-normal with this mean and sd: the five different values that the parameter sets of PyBaMM 25.1.1 use for
# graphite are 30.3 (Ecker2015), 42.77 (Marquis2019, also Ramadass2004 and Mohtat2020), 17.4 (ORegan2022), 5 (Ai2020) and
# 4 kJ/mol (NCA_Kim2011); mean 20, sd 17. Read from the parameter files, not from the papers they cite.
# D_n, sd of the log-multiplier on the fitted graphite diffusivity: a factor of two. A choice; no published cell-to-cell
# figure was found.
DIFFUSION_PRIOR = {"E_D": (20e3, 17e3), "D_n": 0.69}
# R_cs, core (volume mean) to surface. Centre, for device and twin alike: 3.06 K/W from the radial conductivity 0.20 W/m/K measured on an 18650
# LiFePO4 cell by electric heating in vacuum (Drake et al. 2014). The prior is therefore centred on the device's mean; a user of a real cell
# has no such luck. Width of the twin: log sd 0.35, so that 90 % of the cells lie in 1.7-5.4 K/W. Published values: 1.94 K/W for an A123 26650 (Lin et al.
# 2014, fitted to surface temperature; their core is "the temperature of the lumped electrode assembly", the same quantity as here); 0.15 W/m/K = 4.1 K/W for another 26650 (Drake et al.);
# 0.12 W/m/K = 5.1 K/W for the least conducting 18650 surrogate (abstract at digitalcommons.unl.edu/usnavyresearch/104). The device's spread, log sd 0.15,
# is the assumption of control.py.
# excess: 2 +- 2 K, chosen by hand, from a rested cell to one just used.
TWIN_DIST_V1 = {"D_n": (0.0, DIFFUSION_PRIOR["D_n"]), "R_cs": (0.0, 0.35), "excess": (2.0, 2.0)}


def lognormal(mean, sd):
    """(mean, sd) of the logarithm of a log-normal quantity with the given mean and sd."""
    v = math.log1p((sd / mean) ** 2)
    return math.log(mean) - 0.5 * v, math.sqrt(v)



def estimator_prior(E_D=DIFFUSION_PRIOR["E_D"], **override):
    """Prior of the version 1 filter: name -> (mean, sd), in the units of Cell (log-multipliers or offsets on the fitted values).
    "E_D" is the logarithm of the activation energy in J/mol (this function takes its plain mean and sd), "excess" the surface
    temperature above ambient at the start, "Tc" the core minus the surface temperature. The numbers are those of the twin's cells. Pass
    entries by name to replace them, for example after an identification: they may be traced arrays."""
    d = {k: TWIN_DIST_V1.get(k, TWIN_DIST[k]) for k in ("R_contact", "dU_p", "m_p", "eps_s_n", "eps_s_p", "R_sa", "D_n", "R_cs", "excess")}
    d.update(E_D=lognormal(*E_D), k_sei=TWIN_DIST["k_sei"], i0_pl=TWIN_DIST["i0_pl"], x0=TWIN_DIST["x0"],
             y0=TWIN_DIST["y0"], Tc=(0.0, _SD0["Tc"]))
    assert set(override) <= set(d), sorted(set(override) - set(d))
    return {**d, **override}


# default options of the version 1 reconstruction (estimator.ChargeFilter)
# error levels: from the readings alone. The instruments have 2 mV and 0.2 K
_LEVELS = HERE / "data" / "env_error_levels.json"
_LEVELS = json.load(open(_LEVELS))["best"]
ESTIMATOR_V1 = {**{k: _LEVELS[k] for k in ("sig_v", "sig_T", "q_amb")}, "prior": estimator_prior()}


MISMATCH = {
    "diffusion_temperature": {
        "kind": "parameters",
        "plant": "activation energy of solid and electrolyte diffusion uniform in 15-45 kJ/mol",
        "twin": "the same Arrhenius law, activation energy log-normal with mean 20 and sd 17 kJ/mol",
        "source": "plant: original control experiment assumption, not a measured value for this cell. Twin: DIFFUSION_PRIOR, "
                  "graphite values of the PyBaMM 25.1.1 parameter sets"},
    "ambient_drift": {
        "kind": "structure", "plant": "AR(1), sd 0.4 K, correlation time 600 s", "twin": "constant during a charge",
        "source": "original control experiment"},
    "parameter_centres": {
        "kind": "parameters",
        "plant": "contact resistance +0.8 mohm, LFP rate x1.16, graphite diffusivity x0.74, active fractions x0.98 / x0.99, "
                 "surface thermal resistance x1.11, plating rate x1.35, LFP potential +4 mV, initial stoichiometries "
                 "+0.004 / -0.005, ambient +0.3 K",
        "twin": "calibration-batch fit (data/params_env.json)", "source": "original control experiment"},
    "parameters_without_prior": {
        "kind": "parameters",
        "plant": " SEI rate and plating rate vary from cell to cell",
        "twin": "fixed at the calibrated value, no uncertainty",
        "source": "policies.py:AUG (the filter does not estimate them)"},
    "parameter_spread": {
        "kind": "parameters", "plant": "PLANT_DIST",
        "twin": "TWIN_DIST: prior sd of the scenario's ensemble filter; graphite diffusivity log sd 0.69 around the fit; the ambient sd of 1 K is a choice (the test "
                "chamber drifts by about 2 K between batches)",
        "source": "data/twin_tuning.json cfg.sd0, delta_bias, delta_sd; seen on the calibration data"},
}
MISMATCH_V0 = dict(MISMATCH, diffusion_temperature={
    "kind": "structure", "plant": "Arrhenius law, activation energy uniform in 15-45 kJ/mol", "twin": "no temperature dependence",
    "source": "original control experiment; registered before the evaluation"},
    parameters_without_prior=dict(MISMATCH["parameters_without_prior"], plant="graphite diffusivity, core-surface resistance, " + MISMATCH["parameters_without_prior"]["plant"]),
    parameter_centres=dict(MISMATCH["parameter_centres"], twin="calibration-batch fit (params_calib.json)"),
    parameter_spread=dict(MISMATCH["parameter_spread"], twin="TWIN_DIST: prior sd of the scenario's ensemble filter; the ambient sd of 1 K is a choice (the test chamber drifts "
                          "by about 2 K between batches)"))


class FastChargeParams(NamedTuple):
    cell: Cell             # used when `resample` is False
    resample: jax.Array    # True: every reset draws a new cell from the role's distribution
    c_age: jax.Array       # 1/uAh, weight of lithium lost to SEI and plating
    c_viol: jax.Array      # 1/min, weight of time beyond a limit
    T_lim_C: jax.Array     # degC, surface temperature limit
    fail_cost: jax.Array   # charged once if 80 % is not reached within the horizon
    v_noise: jax.Array     # V, sd of the voltage reading
    T_noise: jax.Array     # K, sd of the surface thermocouple
    horizon: jax.Array     # steps


class FastChargeState(NamedTuple):
    t: jax.Array
    cell: Cell
    s: dict                # model state: cn, cp, ce, Tc, Ts, q_sei, q_pl
    q: jax.Array           # Ah, coulomb counter
    amb: jax.Array         # K, ambient drift
    i: jax.Array           # A, current applied during the last step (charge positive)
    v: jax.Array           # V, terminal voltage at the start of the last step under that current


def full_precision(fn):
    """Trace `fn` with full-precision matrix products whatever the global setting (recent GPUs otherwise use a reduced
    32 bit format for them), so results do not depend on `jax_default_matmul_precision`."""
    @functools.wraps(fn)
    def wrapped(*a, **k):
        with jax.default_matmul_precision("float32"):      # same as "highest", which older JAX versions do not know
            return fn(*a, **k)
    return wrapped


def _f(x):
    return jnp.asarray(x, jnp.result_type(float))


# ------------------------------------------------------------------------------------------------- physics
class Modes:
    """(I - r L)^-1 for a diffusion matrix L with constant geometry, applied with `@` in the eigenbasis of L.

    A finite-volume diffusion matrix is symmetric after scaling with the square roots of the cell volumes, so
    L = U diag(mu) W with constant U and W, and (I - r L)^-1 = U diag(1 / (1 - r mu)) W for every r = dt D / R^2. The same two
    products therefore serve a constant diffusivity (twin), one that changes with temperature every step (plant) and any
    step length (planner). The volume mean belongs to mu = 0 and is conserved."""

    def __init__(self, U, mu, W, r):
        self.U, self.W, self.d = _f(U), _f(W), 1.0 / (1.0 - r * _f(mu))

    def __matmul__(self, x):
        return self.U @ (self.d * (self.W @ x))


def _modes(L, vol):
    h = np.sqrt(vol)
    B = h[:, None] * L / h[None, :]
    mu, Q = np.linalg.eigh(0.5 * (B + B.T))
    mu[np.argmax(mu)] = 0.0
    return Q / h[:, None], mu, Q.T * h[None, :]


def _electrolyte():
    """Salt diffusion matrix per unit relative diffusivity and the source per ampere, at the porosity without film. The film
    of one charge fills about 1e-5 of the pores; `make_ops` leaves that out."""
    P = P_CAL
    n = (M.NN, M.NS, M.NP)
    dx = np.repeat([P["L_n"] / M.NN, P["L_s"] / M.NS, P["L_p"] / M.NP], n)
    eps = np.repeat([P["eps_n"], P["eps_s"], P["eps_p"]], n)
    De = P["D_e"] * eps ** P["brug"]
    g = 1.0 / (0.5 * dx[:-1] / De[:-1] + 0.5 * dx[1:] / De[1:])
    L = np.diag(-np.r_[g, 0.0] - np.r_[0.0, g]) + np.diag(g, 1) + np.diag(g, -1)
    k = (1 - P["t_plus"]) / (M.F * P["A_cell"])
    src = np.repeat([k / P["L_n"], 0.0, -k / P["L_p"]], n) / eps
    return _modes(L / (eps * dx)[:, None], eps * dx), src


_PARTICLE = _modes(np.asarray(M.PA), np.asarray(M.PW))
_SALT, _SALT_SOURCE = _electrolyte()


def make_ops(P, s=None, dt=DT):
    """Counterpart of model.make_ops for any diffusivities and step length."""
    return {"Mn": Modes(*_PARTICLE, dt * P["D_n"] / P["R_n"] ** 2), "Mp": Modes(*_PARTICLE, dt * P["D_p"] / P["R_p"] ** 2),
            "Me": Modes(*_SALT, dt * P["D_e"] / P_CAL["D_e"]), "src1": _f(_SALT_SOURCE)}


def limited_current(P, s, i_cmd, v_max, iters):
    """The commanded current i_cmd <= 0 (charging), or the one that puts the terminal at v_max if the command would exceed it.
    Same map as model.limited_current. The root is bracketed without tracking derivatives; one Newton step then
    polishes it and carries the derivative of the implicit equation V(i) = v_max."""
    def volt(P, s, i):
        return M.algebraic(P, s, i)["V"]
    P_, s_, i_ = jax.lax.stop_gradient((P, s, i_cmd))
    lo, hi = i_, jnp.zeros_like(i_)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        over = volt(P_, s_, mid) > v_max
        lo, hi = jnp.where(over, mid, lo), jnp.where(over, hi, mid)
    i0 = 0.5 * (lo + hi)
    _, slope = jax.jvp(lambda i: volt(P_, s_, i), (i0,), (jnp.ones_like(i0),))
    root = i0 - (volt(P, s, i0) - v_max) / jax.lax.stop_gradient(jnp.minimum(slope, -1e-4))       # dV/di <= -resistance
    return jnp.where(volt(P, s, i_cmd) > v_max, jnp.clip(root, i_cmd, 0.0), i_cmd)


def cell_params(cell: Cell, amb=0.0):
    """Model parameters of one instance (temperature dependence of diffusion is applied in `advance`)."""
    P = M.apply_theta(P_CAL, {k: getattr(cell, k) for k in THETA})
    return dict(P, T_amb=P["T_amb"] + amb)


def true_params(cell, amb, T_core):
    """Model parameters in force at core temperature T_core: cell_params with the cell's Arrhenius factor on every diffusivity."""
    P, f = cell_params(cell, amb), M.arrh(cell.E_D, T_core)
    return dict(P, D_n=P["D_n"] * f, D_p=P["D_p"] * f, D_e=P["D_e"] * f)


def advance(cell, s, i_cmd, amb):
    """One 4 s step of the cell under the commanded charging current i_cmd >= 0 [A]. Returns the new model state, the
    applied current (discharge positive) and the algebraic quantities at the start of the step."""
    P = true_params(cell, amb, s["Tc"])
    i = limited_current(P, s, -i_cmd, V_MAX, iters=10)
    s2, al = M.step(P, make_ops(P, s), s, i, DT)
    return s2, i, al


def initial_state(cell):
    P = cell_params(cell)
    s = M.init_state(P, P["x0"], P["y0"], P["T_amb"] + cell.excess)
    return jax.tree.map(_f, dict(s, Tc=s["Tc"] + 0.3))


def cell_from_script_seed(seed: int) -> Cell:
    """The synthetic cell `seed` of the scenario's control experiment (same NumPy draws as draw_plant)."""
    r = np.random.default_rng(seed)
    d = {k: PLANT_DIST[k][0] + PLANT_DIST[k][1] * r.standard_normal() for k in THETA}
    d["E_D"] = r.uniform(*PLANT_ED)
    d["excess"] = PLANT_DIST["excess"][0] + PLANT_DIST["excess"][1] * r.standard_normal()
    d["amb_sd"] = PLANT_AMB_SD
    return Cell(**{k: _f(v) for k, v in d.items()})


# ----------------------------------------------------------------------------------------------- environment
class BatteryFastChargeEnv(Env):
    """One fast charge of one cell. role="plant" is the device, role="twin" the mechanistic model a controller may use
    freely. smooth=True is for policy gradients through the simulator: the indicator costs become the sigmoids of the
    scenario's planner and the deadline penalty becomes proportional to the missing charge. It is off by default and
    never used for scoring. version=0 is the first release (see the module docstring)."""

    obs_levels = ("full", "sensors_ideal", "sensors")
    dt_s = DT
    differentiable = True
    gamma, gamma_alternative = 0.999, 0.997      # discounts for learners; the score is undiscounted
    gamma_reason = ("episodes last 90-330 steps and end with a cost of 30 if the cell is not charged; at 0.995 that cost counts 5.8 "
                    "at the start and never charging looks almost as good as charging (docs/envs/battery_fastcharge/env_discount.json)")

    def __init__(self, obs_level: str = "sensors", role: str = "plant", smooth: bool = False, version: int = 1):
        if obs_level not in self.obs_levels:
            raise ValueError(f"obs_level must be one of {self.obs_levels}")
        if role not in ("plant", "twin"):
            raise ValueError("role must be 'plant' or 'twin'")
        self.obs_level, self.role, self.smooth = obs_level, role, bool(smooth)
        if version != 1:
            raise ValueError("version must be 1")
        self.version = version
        self.name = f"battery-fastcharge-{'' if role == 'plant' else 'twin-'}v{version}"
        self.mismatch = MISMATCH if version else MISMATCH_V0
        self.dist = PLANT_DIST if role == "plant" else dict(TWIN_DIST, **(TWIN_DIST_V1 if version else {}))

    @property
    def changes_reward(self):
        """The leaderboard refuses to score an environment that says so. Follows `smooth`, which callers switch on a copy."""
        return self.smooth

    # ---- instances
    def _centre(self) -> Cell:
        plant = self.role == "plant"
        c = {k: v[0] for k, v in self.dist.items()}
        c.update(E_D=0.5 * sum(PLANT_ED) if plant else DIFFUSION_PRIOR["E_D"][0] if self.version else 0.0, amb_sd=PLANT_AMB_SD if plant else 0.0)
        return Cell(**{k: _f(v) for k, v in c.items()})

    def _draw(self, key) -> Cell:
        plant = self.role == "plant"
        k1, k2 = jax.random.split(key)
        z = jax.random.normal(k1, (len(self.dist),))
        c = {k: m + sd * z[j] for j, (k, (m, sd)) in enumerate(self.dist.items())}
        c["x0"] = jnp.maximum(c["x0"], 0.002 - P_CAL["x0"])      # a stoichiometry stays positive (a draw beyond 2-3 sd)
        if plant:
            E_D = jax.random.uniform(k2, minval=PLANT_ED[0], maxval=PLANT_ED[1])
        elif self.version:
            m, sd = lognormal(*DIFFUSION_PRIOR["E_D"])
            E_D = jnp.exp(m + sd * jax.random.normal(k2))
        else:
            E_D = 0.0
        c.update(E_D=E_D, amb_sd=PLANT_AMB_SD if plant else 0.0)
        return Cell(**{k: _f(v) for k, v in c.items()})

    def _params(self, cell, resample) -> FastChargeParams:
        return FastChargeParams(cell=cell, resample=jnp.asarray(resample), c_age=_f(_COST["c_age"]), c_viol=_f(_COST["c_viol"]),
                                T_lim_C=_f(_COST["T_lim"]), fail_cost=_f(30.0), v_noise=_f(0.002), T_noise=_f(0.2),
                                horizon=jnp.asarray(N_MAX, jnp.int32))

    def default_params(self):
        """Every reset draws a new cell."""
        return self._params(self._centre(), True)

    def nominal_params(self):
        """One fixed cell: the centre of the role's distribution."""
        return self._params(self._centre(), False)

    def sample_params(self, key):
        """One fixed cell drawn from the role's distribution."""
        return self._params(self._draw(key), False)

    # ---- spaces
    def action_space(self, params):
        return S.Box(-1.0, 1.0, (1,), unit="1", names=["current"], description="charging current: 0 A at -1, 8 C (8.8 A) at +1",
                     meta={"to_physical": "I = 4.4 A * (a + 1)", "unit_physical": "A", "low_physical": 0.0, "high_physical": I_MAX})

    def observation_space(self, params):
        sp = {
            "current_A": S.Box(0.0, 10.0, (), unit="A", description="current applied during the last step (after the voltage limit)"),
            "voltage_V": S.Box(0.5, 4.5, (), unit="V", description="terminal voltage under that current"),
            "surface_temp_C": S.Box(-20.0, 120.0, (), unit="degC", description="surface thermocouple"),
            "charge_Ah": S.Box(0.0, 1.2, (), unit="Ah", description="coulomb counter since the start of the charge"),
            "time": S.Box(0.0, 1.0, (), unit="1", description="step / horizon"),
        }
        if self.obs_level == "full":
            h = {"role": "hidden_state"}
            sp.update({
                "core_temp_C": S.Box(-20.0, 150.0, (), unit="degC", meta=h),
                "plating_margin_V": S.Box(-3.0, 3.0, (), unit="V", meta=h, description="graphite potential at the separator under the last current"),
                "graphite_sto": S.Box(-0.1, 1.1, (M.NR,), unit="1", meta=h, description="radial shells, centre to surface"),
                "lfp_sto": S.Box(-0.1, 1.1, (M.NR,), unit="1", meta=h),
                "electrolyte": S.Box(-1.0, 10.0, (M.NX,), unit="1", meta=h, description="salt concentration / initial value"),
                "lost_lithium_uAh": S.Box(0.0, 1e4, (), unit="uAh", meta=h),
                "cell": S.Box(-1e6, 1e6, (len(Cell._fields),), unit="mixed", names=list(Cell._fields), meta={"role": "hidden_param"}),
            })
        return S.Dict(sp)

    # ---- API
    @full_precision
    def reset(self, key, params):
        k_cell, k_obs = jax.random.split(key)
        cell = jax.tree.map(lambda a, b: jnp.where(params.resample, a, b), self._draw(k_cell), params.cell)
        s, z = initial_state(cell), _f(0.0)
        st = FastChargeState(jnp.int32(0), cell, s, z, z, z, _f(M.algebraic(cell_params(cell), s, z)["V"]))
        return st, self.observe(st, params, k_obs)

    @full_precision
    def transition(self, state, action, w_amb, params):
        """Deterministic part of `step`, given the standard-normal ambient innovation w_amb."""
        a = jnp.clip(jnp.reshape(_f(action), ()), -1.0, 1.0)
        rho = math.exp(-DT / AMB_TAU)
        amb = rho * state.amb + math.sqrt(1.0 - rho ** 2) * state.cell.amb_sd * w_amb
        s = state.s
        s2, i, al = advance(state.cell, s, 0.5 * I_MAX * (a + 1.0), amb)
        t = state.t + 1
        q = state.q - i * DT / 3600.0
        ns = FastChargeState(t, state.cell, s2, q, amb, -i, al["V"])
        reached = q >= Q_TARGET
        late = (t >= params.horizon) & ~reached
        plating, hot = al["phi_sep"] < 0.0, s["Ts"] - 273.15 > params.T_lim_C
        m = DT / 60.0
        lost = (s2["q_sei"] - s["q_sei"] + s2["q_pl"] - s["q_pl"]) * 1e6
        if self.smooth:       # widths: original control experiment
            g = jax.nn.sigmoid((Q_TARGET - state.q) / 0.004)
            c_time, c_pl = m * g, m * g * jax.nn.sigmoid(-al["phi_sep"] / 0.004)
            c_hot = m * jax.nn.sigmoid((s["Ts"] - 273.15 - params.T_lim_C) / 0.3)
            # the deadline penalty in proportion to the missing charge; as a yes/no cost it has no gradient at all
            missed = late * jnp.clip((Q_TARGET - q) / Q_TARGET, 0.0, 1.0)
        else:
            c_time, c_pl, c_hot, missed = _f(m), m * plating, m * hot, late
        costs = {"time": c_time, "lithium_loss": params.c_age * lost, "plating_margin": params.c_viol * c_pl,
                 "overtemperature": params.c_viol * c_hot, "not_charged": params.fail_cost * missed}
        costs = {k: v.astype(jnp.float32) for k, v in costs.items()}
        reward = -sum(costs.values())
        info = {"costs": costs, "violations": {"plating_margin": plating, "overtemperature": hot, "not_charged": late},
                # Missing the deadline is charged in the reward and the clock is observed, so the deadline is a real
                # end of the task and must not be bootstrapped: truncated is always False.
                "truncated": jnp.bool_(False), "converged": jnp.bool_(True), "success": reached,
                "diagnostics": {"plating_margin_V": al["phi_sep"].astype(jnp.float32),
                                "lost_lithium_uAh": lost.astype(jnp.float32),
                                "core_temp_C": (s2["Tc"] - 273.15).astype(jnp.float32)}}
        return ns, reward, reached | late, info

    @full_precision
    def step(self, state, action, key, params):
        k_amb, k_obs = jax.random.split(key)
        ns, reward, done, info = self.transition(state, action, jax.random.normal(k_amb), params)
        return ns, self.observe(ns, params, k_obs), reward, done, info

    @full_precision
    def observe(self, state, params, key):
        n = jax.random.normal(key, (2,)) * (1.0 if self.obs_level == "sensors" else 0.0)
        o = {"current_A": state.i, "voltage_V": state.v + params.v_noise * n[0],
             "surface_temp_C": state.s["Ts"] - 273.15 + params.T_noise * n[1], "charge_Ah": state.q,
             "time": state.t / params.horizon}
        if self.obs_level == "full":
            h = self.privileged(state, params)
            o.update({k: v for k, v in h.items() if k != "cell"}, cell=jnp.stack(list(state.cell)))
        return {k: jnp.asarray(v, jnp.float32) for k, v in o.items()}

    # ---- training aid
    def training_potential(self, state, params=None):
        """Potential Phi(s) for shaping the TRAINING reward: F = gamma Phi(s') - Phi(s), with Phi = 0 once the episode has
        ended (Ng, Harada, Russell 1999: the optimal policy does not change). Phi is the deadline penalty in proportion to the
        charge still missing, so the penalty is felt with every ampere-second instead of only after 330 steps. Scores never
        contain F."""
        return self._potential(state.q, params)

    def training_potential_obs(self, obs, params=None):
        """The same from an observation: the coulomb counter is an instrument, so nothing hidden is used."""
        return self._potential(obs["charge_Ah"], params)

    def _potential(self, q, params):
        c = 30.0 if params is None else params.fail_cost
        return jnp.asarray(-c * jnp.clip((Q_TARGET - q) / Q_TARGET, 0.0, 1.0), jnp.float32)

    @staticmethod
    def training_shaping(phi, phi_next, done, gamma):
        """F to add to the reward of a step, from the potentials before and after it; `done` is the step's own done flag and
        gamma the learner's discount. Discounted over an episode, F sums to -Phi(s0)."""
        return gamma * jnp.where(done, 0.0, phi_next) - phi

    # ---- what a planner in the twin uses
    def limits(self, state, params):
        """Above 0 is a violation. Lithium plating starts when the graphite potential at the separator falls below 0 V (unit here: 50 mV);
        the surface temperature relative to its limit in degrees Celsius."""
        phi = M.algebraic(true_params(state.cell, state.amb, state.s["Tc"]), state.s, -state.i)["phi_sep"]
        return jnp.stack([-phi / 0.05, (state.s["Ts"] - 273.15) / params.T_lim_C - 1.0]).astype(jnp.float32)

    def step_limits(self, before, after, params):
        """The limits as `step` judges them: potential and temperature at its start, under the current that was applied."""
        return self.limits(after._replace(s=before.s), params)

    def terminal_cost(self, state, params):
        """Missing charge at the end of a plan, priced at three times the minutes it takes at half the largest current."""
        return (3.0 * 60.0 * jax.nn.relu(Q_TARGET - state.q) / (0.5 * I_MAX)).astype(jnp.float32)

    def progress(self, state, params):
        return jnp.asarray(state.q / Q_TARGET, jnp.float32)

    # ---- information
    @full_precision
    def privileged(self, state, params):
        s, P = state.s, true_params(state.cell, state.amb, state.s["Tc"])
        return {"core_temp_C": s["Tc"] - 273.15, "plating_margin_V": M.algebraic(P, s, -state.i)["phi_sep"],
                "graphite_sto": s["cn"] / P["cmax_n"], "lfp_sto": s["cp"] / P["cmax_p"], "electrolyte": s["ce"] / P["c_e0"],
                "lost_lithium_uAh": (s["q_sei"] + s["q_pl"]) * 1e6, "cell": state.cell}

    @full_precision
    def log_likelihood(self, obs, state, params):
        """log p(voltage, surface temperature | state). The twin uses the filter's tuned observation-plus-model sd (60 mV,
        0.8 K, data/twin_tuning.json), the plant its instrument noise."""
        sv, sT = (_TWIN["sig_v"], _TWIN["r_T"]) if self.role == "twin" else (params.v_noise, params.T_noise)
        ev = (obs["voltage_V"] - state.v) / sv
        eT = (obs["surface_temp_C"] - (state.s["Ts"] - 273.15)) / sT
        return (-0.5 * (ev ** 2 + eT ** 2) - jnp.log(sv) - jnp.log(sT) - math.log(2 * math.pi)).astype(jnp.float32)

    # ---- state reconstruction (docs/state_reconstruction.md)
    fixed_estimator_prior = True

    def estimator(self, params=None, **options):
        """Reconstruction from the instruments with the calibrated model; see estimator. The same for both roles: it never
        depends on this object's cell or role. `params`: parameters of the TWIN environment (None: its defaults)."""
        from .estimator import ChargeFilter
        return ChargeFilter(params, **{**(ESTIMATOR_V1 if self.version else {}), **options})

    def belief_truth(self, state, params):
        """True values of the reconstructed quantities, in the order of `estimator().fields`. Offline scoring only."""
        from .estimator import truth
        return truth(state)

    def belief_hold(self, obs):
        """Latest direct reading of each reconstructed quantity (NaN: no instrument reads it)."""
        from .estimator import FIELDS
        x = jnp.full(len(FIELDS), jnp.nan, jnp.float32)
        return x.at[0].set(obs["surface_temp_C"])

    def baselines(self):
        """Name -> physical_gym.core.Policy: "random", "rule", "twin_mpc" and reference protocols, all reading instruments only.
        With obs_level="full", "oracle" takes the place of "twin_mpc": reference (sees the true state), not ranked."""
        from . import policies
        return policies.baselines(self)

    def baseline_info(self):
        """How each baseline was tuned: trials, plant steps and twin steps spent, and a note."""
        from . import policies
        return policies.info(self)

    # ---- rendering
    def render_spec(self, params):
        return {"scenario": self.name, "dt_s": DT, "geometry": {"type": "cell_18650"},
                "variables": {"graphite_sto": {"unit": "1", "range": [0, 1]}, "lfp_sto": {"unit": "1", "range": [0, 1]},
                              "core_temp_C": {"unit": "degC"}, "surface_temp_C": {"unit": "degC"}},
                "events": [], "series": {"reward": {"unit": "1"}, "info/costs/lithium_loss": {"unit": "1"}}}

    def frame(self, state, params):
        s = state.s
        return {"graphite_sto": s["cn"] / P_CAL["cmax_n"], "lfp_sto": s["cp"] / P_CAL["cmax_p"],
                "core_temp_C": s["Tc"][None] - 273.15, "surface_temp_C": s["Ts"][None] - 273.15}


def make_env(role: str = "plant", obs_level: str = "sensors", **kw) -> BatteryFastChargeEnv:
    return BatteryFastChargeEnv(obs_level=obs_level, role=role, **kw)

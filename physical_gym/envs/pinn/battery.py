# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""One time step of the battery twin by a network trained on its equations (single-particle model with electrolyte).

One network maps (state, commanded current, cell parameters) to the state 4 s later. It is a *time
stepper*, not a coordinate network: nothing is retrained for a new cell, a new charge or a new action.

What the network has to replace. The twin's step contains two implicit parts: the current the
charger really applies (a root of the voltage equation when the 3.6 V limit binds) and three
backward-Euler diffusion solves. Everything else is a closed-form expression.

Residual loss (needs no solver and no twin step). For a predicted successor we insert it into the
twin's own discretised equations and penalise what is left over:

    particles      c' - c - dt D(T)/R^2 A c' - dt b j(i') / R       = 0      (backward Euler)
    electrolyte    c_e' - c_e - dt L c_e' - dt s i'                 = 0
    thermal        two-node energy balance at the new temperatures  = 0
    charger        min((V_max - V(i')) / R0, i_cmd - i')            = 0      (complementarity)
    algebra        V', phi_sep', side currents - closed form at i'  = 0

Hard constraints (``structure=True``), satisfied for any weights:

    charge / lithium   volume mean of each electrode changes by exactly the charge passed,
                       minus the side-reaction charge for graphite;
    salt               total electrolyte salt is constant;
    charger            0 <= i' <= i_cmd;   side currents have the sign of a loss.

The backward-Euler matrices are M-matrices with unit row sums, so ||M^-1||_inf <= 1 and the largest
particle or electrolyte residual bounds the largest error of the one-step solve given i'. The residual
is therefore also a run-time trust signal that costs no solve (``Residual.bound``).
"""
from __future__ import annotations

import functools
from functools import lru_cache
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...mbrl.common import mlp_apply, mlp_init

THETA_KEYS = ("R_contact", "m_p", "eps_s_n", "eps_s_p", "R_sa", "dU_p", "D_n", "R_cs", "E_D", "T_amb")
"""Cell parameters the twin (version 1) draws at random and that act on the step (x0, y0, excess act on the start only). In
the vector ``theta`` the activation energy of diffusion E_D is the logarithm of its value in J/mol."""


def exact(fn):
    """Full 32 bit matrix products whatever the global setting: recent GPUs otherwise multiply in a reduced format,
    whose 1e-3 relative error is larger than the residuals we want to drive to zero."""
    @functools.wraps(fn)
    def wrapped(*a, **k):
        with jax.default_matmul_precision("float32"):
            return fn(*a, **k)
    return wrapped


@lru_cache(None)
def adapter():
    """The module of the battery environment."""
    with jax.ensure_compile_time_eval():       # the first call may come from inside a jit
        from ..battery_fastcharge import env
    return env


@lru_cache(None)
def constants():
    """Numbers of the twin's discretisation as NumPy arrays (nominal porosity; the film changes it by < 1e-3)."""
    A = adapter()
    M, P = A.M, A.P_CAL
    dx = np.r_[np.full(M.NN, P["L_n"] / M.NN), np.full(M.NS, P["L_s"] / M.NS), np.full(M.NP, P["L_p"] / M.NP)]
    eps = np.r_[np.full(M.NN, P["eps_n"]), np.full(M.NS, P["eps_s"]), np.full(M.NP, P["eps_p"])]
    De = P["D_e"] * eps ** P["brug"]
    g = 1.0 / (0.5 * dx[:-1] / De[:-1] + 0.5 * dx[1:] / De[1:])
    L = np.diag(-np.r_[g, 0.0] - np.r_[0.0, g]) + np.diag(g, 1) + np.diag(g, -1)
    L = L / (eps * dx)[:, None]
    k = (1 - P["t_plus"]) / (M.F * P["A_cell"])
    src = np.r_[np.full(M.NN, k / P["L_n"]), np.zeros(M.NS), np.full(M.NP, -k / P["L_p"])] / eps
    w = eps * dx
    return SimpleNamespace(
        nr=M.NR, nx=M.NX, dt=A.DT, i_max=A.I_MAX, v_max=A.V_MAX, F=M.F,
        lam_n=A.DT * P["D_n"] / P["R_n"] ** 2, lam_p=A.DT * P["D_p"] / P["R_p"] ** 2,
        PA=np.asarray(M.PA), PB=np.asarray(M.PB), PW=np.asarray(M.PW),
        Le=A.DT * L, src=A.DT * src / P["c_e0"], salt=w / w.sum(), P=P,
        inv_n=np.linalg.inv(np.eye(M.NR) - A.DT * P["D_n"] / P["R_n"] ** 2 * np.asarray(M.PA, float)),
        inv_p=np.linalg.inv(np.eye(M.NR) - A.DT * P["D_p"] / P["R_p"] ** 2 * np.asarray(M.PA, float)),
        inv_e=np.linalg.inv(np.eye(len(eps)) - A.DT * L))


class Sizes(NamedTuple):
    hidden: tuple = (128, 128)
    structure: bool = True
    act: str = "silu"             # silu, tanh, gelu
    output: str = "change"        # what the network gives: the "change" of the state in this step, the new "state", or a "correction" of the
                                  # step's linear part (implicit diffusion with the calibrated coefficients, a product with a fixed matrix)


# ---- state <-> network coordinates ------------------------------------------------------------------
def cell_theta(cell):
    return jnp.stack([jnp.log(cell.E_D) if k == "E_D" else getattr(cell, k) for k in THETA_KEYS])


def with_theta(cell, theta):
    """``cell`` with the parameters of ``theta``."""
    return cell._replace(**{k: jnp.exp(theta[j]) if k == "E_D" else theta[j] for j, k in enumerate(THETA_KEYS)})


def prior():
    """Mean and standard deviation of the twin's cells, name -> (m, sd); E_D as its logarithm."""
    A = adapter()
    return dict(A.TWIN_DIST, **A.TWIN_DIST_V1, E_D=A.lognormal(*A.DIFFUSION_PRIOR["E_D"]))


def diffusivity(theta, T_core):
    """Solid diffusivities (graphite, LFP) and salt diffusivity relative to the calibrated ones."""
    f = adapter().M.arrh(jnp.exp(theta[THETA_KEYS.index("E_D")]), T_core)
    return f * jnp.exp(theta[THETA_KEYS.index("D_n")]), f, f


# centre and half width of the training box of each parameter: 2.5 prior standard deviations of the twin
def theta_box():
    d = prior()
    return (np.array([d[k][0] for k in THETA_KEYS], np.float32),
            np.array([2.5 * d[k][1] for k in THETA_KEYS], np.float32))


def _features(s, i_cmd, theta):
    c, A = constants(), adapter()
    P = A.P_CAL
    xn, xp, ce = s["cn"] / P["cmax_n"], s["cp"] / P["cmax_p"], s["ce"] / P["c_e0"]
    mn, mp = c.PW @ xn, c.PW @ xp
    lo, hw = theta_box()
    # open-circuit potentials at the surface, at rest and under the commanded current: closed form, and the only
    # places where the step is sharply nonlinear
    M = A.M
    a_n = 3.0 * P["eps_s_n"] * jnp.exp(theta[2]) / P["R_n"] * P["L_n"] * P["A_cell"]
    a_p = 3.0 * P["eps_s_p"] * jnp.exp(theta[3]) / P["R_p"] * P["L_p"] * P["A_cell"]
    x0 = xn[-1] + 0.125 * (xn[-1] - xn[-2])
    y0 = xp[-1] + 0.125 * (xp[-1] - xp[-2])
    fn, fp, _ = diffusivity(theta, s["Tc"])
    dx = 0.375 * M.DRHO * i_cmd / a_n / c.F * P["R_n"] / (P["D_n"] * fn) / P["cmax_n"]
    dy = 0.375 * M.DRHO * i_cmd / a_p / c.F * P["R_p"] / (P["D_p"] * fp) / P["cmax_p"]
    lim = lambda v: jnp.clip(v, 1e-3, 1.0 - 1e-3)
    ocp = jnp.stack([(M.U_n(lim(x0)) - 0.15) * 5.0, (M.U_n(lim(x0 + dx)) - 0.15) * 5.0,
                     (M.U_p(lim(y0)) - 3.4) * 10.0, (M.U_p(lim(y0 - dy)) - 3.4) * 10.0])
    return jnp.concatenate([ocp, (xn - mn) * 20.0, (xp - mp) * 20.0, (ce - 1.0) * 5.0,
                            jnp.stack([(mn - 0.4) * 3.0, (mp - 0.5) * 3.0, (s["Tc"] - 306.0) / 5.0,
                                       (s["Ts"] - 305.0) / 5.0, 2.0 * i_cmd / c.i_max - 1.0, jnp.log(fn), jnp.log(fp)]),
                            (theta - lo) / hw]).astype(jnp.float32)


def in_dim():
    c = constants()
    return 2 * c.nr + c.nx + 11 + len(THETA_KEYS)


def out_dim():
    c = constants()
    return 2 * c.nr + c.nx + 7            # shapes, Tc, Ts, i, log i_sei, log i_pl, V, phi


class Prediction(NamedTuple):
    s: dict              # next model state, same keys and units as the twin's
    i: jax.Array         # A, applied charging current (>= 0)
    V: jax.Array
    phi: jax.Array       # V, graphite potential at the separator (plating margin)
    sei: jax.Array       # A/m2 magnitude
    pl: jax.Array


def init(key, sizes: Sizes = Sizes()):
    k1, _ = jax.random.split(key)
    d = out_dim()
    return {"mlp": mlp_init(k1, (in_dim(), *sizes.hidden, d), out_scale=0.01),
            "lin": jnp.zeros((in_dim(), d), jnp.float32),       # linear skip: diffusion is linear in the state
            "bi": jnp.zeros((d,), jnp.float32)}                 # response to the applied current


SEI0, PL0 = 1.0e-5, 1.0e-3     # A/m2, reference magnitudes of the logarithmic outputs


ACTS = {"silu": jax.nn.silu, "tanh": jnp.tanh, "gelu": jax.nn.gelu}


@exact
def apply(net, s, i_cmd, theta, how: Sizes | bool = True) -> Prediction:
    """One step. ``i_cmd`` >= 0 is the commanded charging current [A]. ``how``: the form of the network, or only its ``structure``."""
    how = how if isinstance(how, Sizes) else Sizes(structure=how)
    structure = how.structure
    c, A = constants(), adapter()
    P, nr, nx = A.P_CAL, c.nr, c.nx
    f = _features(s, i_cmd, theta)
    o = mlp_apply(net["mlp"], f, ACTS[how.act]) + f @ net["lin"]
    # applied current: a bounded fraction of the command (structure) or a free output
    i = i_cmd * jax.nn.sigmoid(4.0 + 4.0 * o[2 * nr + nx + 2]) if structure else 0.5 * c.i_max * (1.0 + o[2 * nr + nx + 2])
    o = o + net["bi"] * (i / c.i_max)
    dn, dp, de = o[:nr] * 0.02, o[nr:2 * nr] * 0.02, o[2 * nr:2 * nr + nx] * 0.1
    dT = 0.5 * o[2 * nr + nx:2 * nr + nx + 2]
    sei = SEI0 * jnp.exp(jnp.clip(o[2 * nr + nx + 3], -12.0, 12.0))
    pl = PL0 * jnp.exp(jnp.clip(4.0 * o[2 * nr + nx + 4], -20.0, 12.0))
    a_n = 3.0 * P["eps_s_n"] * jnp.exp(theta[2]) / P["R_n"]
    a_p = 3.0 * P["eps_s_p"] * jnp.exp(theta[3]) / P["R_p"]
    jn = (-i / (a_n * P["L_n"] * P["A_cell"]) + sei + pl) / c.F            # leaving the particle
    jp = i / (a_p * P["L_p"] * P["A_cell"]) / c.F
    x, y, e = s["cn"] / P["cmax_n"], s["cp"] / P["cmax_p"], s["ce"] / P["c_e0"]
    if how.output == "state":
        dn, dp, de = 0.5 + 25.0 * dn - x, 0.5 + 25.0 * dp - y, 1.0 + 10.0 * de - e
        dT = jnp.stack([306.0 + 20.0 * dT[0] - s["Tc"], 305.0 + 20.0 * dT[1] - s["Ts"]])
    elif how.output == "correction":
        In, Ip, Ie, PB, src = (jnp.asarray(m, x.dtype) for m in (c.inv_n, c.inv_p, c.inv_e, c.PB, c.src))
        dn = dn + In @ (x + c.dt * PB * jn / (P["R_n"] * P["cmax_n"])) - x
        dp = dp + Ip @ (y + c.dt * PB * jp / (P["R_p"] * P["cmax_p"])) - y
        de = de + Ie @ (e - src * i) - e
    elif how.output != "change":
        raise ValueError(how.output)
    if structure:
        dn = dn - c.PW @ dn - 3.0 * c.dt * jn / (P["R_n"] * P["cmax_n"])
        dp = dp - c.PW @ dp - 3.0 * c.dt * jp / (P["R_p"] * P["cmax_p"])
        de = de - c.salt @ de
    S_n = 3.0 * P["eps_s_n"] * jnp.exp(theta[2]) / P["R_n"] * P["L_n"] * P["A_cell"]
    h = c.dt / 3600.0
    new = {"cn": s["cn"] + dn * P["cmax_n"], "cp": s["cp"] + dp * P["cmax_p"], "ce": s["ce"] + de * P["c_e0"],
           "Tc": s["Tc"] + dT[0], "Ts": s["Ts"] + dT[1], "q_sei": s["q_sei"] + sei * S_n * h, "q_pl": s["q_pl"] + pl * S_n * h}
    return Prediction(new, i, 3.4 + 0.2 * o[2 * nr + nx + 5], 0.05 + 0.1 * o[2 * nr + nx + 6], sei, pl)


# ---- residuals of the twin's equations ----------------------------------------------------------------
class Residual(NamedTuple):
    """Dimensionless groups; each is scaled so that 1 means "as large as the accuracy we care about"."""
    cn: jax.Array
    cp: jax.Array
    ce: jax.Array
    T: jax.Array
    i: jax.Array
    alg: jax.Array       # V, phi
    side: jax.Array      # log side currents

    @property
    def bound(self):
        """Largest diffusion residual as a stoichiometry or relative-salt error."""
        return jnp.maximum(jnp.maximum(jnp.max(jnp.abs(self.cn)), jnp.max(jnp.abs(self.cp))) * TOL_X,
                           jnp.max(jnp.abs(self.ce)) * TOL_E)


TOL_X, TOL_E, TOL_T, TOL_I, TOL_V, TOL_S = 1e-3, 3e-3, 0.02, 0.01, 0.005, 0.1
R0 = 0.025      # ohm, slope of voltage against current, puts the charger equation in ampere


def _lg(x, ref):
    """log with a floor at 1 % of the reference magnitude: currents below it consume no lithium that matters."""
    return jnp.log(x + 0.01 * ref)


def _cell(theta):
    A = adapter()
    z = jnp.zeros((), jnp.result_type(float))
    d = {k: z for k in A.Cell._fields}
    return with_theta(A.Cell(**d), theta)


@exact
def residual(s, i_cmd, theta, pr: Prediction) -> Residual:
    """Insert a predicted step into the twin's equations. One algebraic evaluation, no solve."""
    c, A = constants(), adapter()
    P0 = A.P_CAL
    P = A.true_params(_cell(theta), 0.0, s["Tc"])
    fn, fp, fe = diffusivity(theta, s["Tc"])
    al = A.M.algebraic(P, s, -pr.i)
    side = al["i_sei"] + al["i_pl"]
    # every equation is written at the predicted applied current; the side currents have their own residual
    jn, jp = (al["i_n"] - side) / c.F, al["i_p"] / c.F
    dn, dp, de = ((pr.s[k] - s[k]) / m for k, m in (("cn", P0["cmax_n"]), ("cp", P0["cmax_p"]), ("ce", P0["c_e0"])))
    x, y, e = s["cn"] / P0["cmax_n"], s["cp"] / P0["cmax_p"], s["ce"] / P0["c_e0"]
    # explicit precision: JAX may reuse the 32-bit copy of a NumPy constant after a switch to 64 bit in the same process
    PA, PB, Le, src = (jnp.asarray(m, x.dtype) for m in (c.PA, c.PB, c.Le, c.src))
    r_n = dn - c.lam_n * fn * (PA @ (x + dn)) - c.dt * PB * jn / (P["R_n"] * P["cmax_n"])
    r_p = dp - c.lam_p * fp * (PA @ (y + dp)) - c.dt * PB * jp / (P["R_p"] * P["cmax_p"])
    r_e = de - fe * (Le @ (e + de)) - src * (-pr.i)
    Tc, Ts = pr.s["Tc"], pr.s["Ts"]
    cond = (Tc - Ts) / P["R_cs"]
    r_T = jnp.stack([Tc - s["Tc"] - c.dt / P["C_core"] * (al["q_gen"] - cond),
                     Ts - s["Ts"] - c.dt / P["C_surf"] * (cond - (Ts - P["T_amb"]) / P["R_sa"])])
    r_i = jnp.minimum((c.v_max - al["V"]) / R0, i_cmd - pr.i) / c.i_max
    r_s = jnp.stack([_lg(pr.sei, SEI0) - _lg(-al["i_sei"], SEI0), _lg(pr.pl, PL0) - _lg(-al["i_pl"], PL0)])
    return Residual(r_n / TOL_X, r_p / TOL_X, r_e / TOL_E, r_T / TOL_T, r_i / TOL_I,
                    jnp.stack([pr.V - al["V"], pr.phi - al["phi_sep"]]) / TOL_V, r_s / TOL_S)


def huber(r, d=3.0):
    a = jnp.abs(r)
    return jnp.where(a < d, 0.5 * r * r, d * (a - 0.5 * d))


# ---- the twin, for comparison ----------------------------------------------------------------------------
@exact
def twin_step(s, i_cmd, theta) -> Prediction:
    """The twin itself, in the format of the network (one twin step)."""
    A = adapter()
    s2, i, al = A.advance(_cell(theta), s, i_cmd, 0.0)
    return Prediction(s2, -i, al["V"], al["phi_sep"], -al["i_sei"], -al["i_pl"])


# ---- where to evaluate the equations (no twin steps) -------------------------------------------------------
def sample_theta(key):
    lo, hw = theta_box()
    return lo + hw * jax.random.uniform(key, lo.shape, minval=-1.0, maxval=1.0)


def sample_start(key):
    """Rested cell at the start of a charge, wider than the twin's prior."""
    A = adapter()
    k1, k2 = jax.random.split(key)
    th = sample_theta(k1)
    u = jax.random.uniform(k2, (3,), minval=-1.0, maxval=1.0)
    P = A.cell_params(_cell(th))
    s = A.M.init_state(P, jnp.maximum(P["x0"] + 0.015 * u[0], 0.002), P["y0"] + 0.025 * u[1], P["T_amb"] + 3.2 + 1.5 * u[2])
    return jax.tree.map(lambda x: jnp.asarray(x, jnp.result_type(float)), dict(s, Tc=s["Tc"] + 0.3)), th


@exact
def sample_state(key):
    """A state anywhere in a charge, written down without simulating: mean stoichiometries tied by the charge passed,
    parabolic (quasi-steady) profiles of random size plus slower remnants, the steady electrolyte profile likewise."""
    c, A = constants(), adapter()
    P0 = A.P_CAL
    k0, k1 = jax.random.split(key)
    s, th = sample_start(k0)
    u = jax.random.uniform(k1, (8,))
    s = dict(s, Ts=s["Ts"] + 8.0 * u[5] * u[1])
    s = dict(s, Tc=s["Ts"] + 6.0 * u[6])
    fn, fp, fe = diffusivity(th, s["Tc"])
    q = u[0] * 0.95                                                    # Ah
    P = A.cell_params(_cell(th))
    qn, qp = A.M.capacity_ah(P)
    i = u[1] * c.i_max
    a_n = 3.0 * P["eps_s_n"] / P["R_n"] * P["L_n"] * P["A_cell"]
    a_p = 3.0 * P["eps_s_p"] / P["R_p"] * P["L_p"] * P["A_cell"]
    par = 0.5 * (np.asarray(A.M.RHO_C) ** 2 - c.PW @ np.asarray(A.M.RHO_C) ** 2)
    quart = np.asarray(A.M.RHO_C) ** 4 - c.PW @ np.asarray(A.M.RHO_C) ** 4
    gn = c.dt * i / a_n / c.F / (P["R_n"] * P["cmax_n"]) / (c.lam_n * fn)      # flux / (D/R) in stoichiometry
    gp = c.dt * i / a_p / c.F / (P["R_p"] * P["cmax_p"]) / (c.lam_p * fp)
    xn = s["cn"] / P0["cmax_n"] + q / qn + gn * (u[2] * par + 0.15 * (u[3] - 0.5) * quart)
    xp = s["cp"] / P0["cmax_p"] - q / qp - gp * (u[2] * par + 0.15 * (u[3] - 0.5) * quart)
    e = 1.0 + _steady_salt() / fe * i * u[4] * 1.1
    s = dict(s, cn=jnp.clip(xn, 0.003, 0.997) * P0["cmax_n"], cp=jnp.clip(xp, 0.003, 0.997) * P0["cmax_p"],
             ce=jnp.maximum(e, 0.02) * P0["c_e0"])
    return s, th


@lru_cache(None)
def _steady_salt():
    """Relative salt profile per ampere of charging current at steady state."""
    c = constants()
    K = np.vstack([c.Le, c.salt[None] * abs(c.Le).max()])
    return np.linalg.lstsq(K, np.r_[c.src, 0.0], rcond=None)[0].astype(np.float32)


def sane(s):
    """False where a self-generated state has left the region in which the equations make sense."""
    P = adapter().P_CAL
    xn, xp, ce = s["cn"] / P["cmax_n"], s["cp"] / P["cmax_p"], s["ce"] / P["c_e0"]
    ok = (jnp.all((xn > 0.001) & (xn < 0.999)) & jnp.all((xp > 0.001) & (xp < 0.999)) & jnp.all((ce > 0.02) & (ce < 4.0))
          & (s["Tc"] > 285.0) & (s["Tc"] < 340.0) & (s["Ts"] > 285.0) & (s["Ts"] < 335.0))
    return ok

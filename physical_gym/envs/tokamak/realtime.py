# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Linear real-time equilibrium reconstruction from the magnetics, on which the controllers in policies.py and lqg.py and the state
estimate in estimator.py build. Everything here comes from the TWIN (its matrices, its priors, its simulated discharges); a plant is
only ever seen through the observation passed to a policy.

1. Conductor observer (`Controller.predict`). The 82 circuit equations are integrated with the applied voltages and the measured
   plasma current (current distribution frozen at the reference); the 18 coil entries are corrected towards the measured coil
   currents. Gives low-noise coil currents and the vessel eddy currents.
2. State reconstruction (`Controller.update`, `Controller.equilibrium`; estimator.py adds an observer). Unknown z = [plasma
   current density minus the reference distribution at the measured Ip, error of the observed conductor currents, profile
   quantities (beta0, alpha_n, beta_p, l_i), conductor currents, Ip], z = z0 + L q with q ~ N(0, 1) a priori. L, and the
   one-period transition q' = A q + w, w ~ N(0, Q), are the principal components and the linear regression of simulated
   twin discharges, so the joint statistics carry the force balance between the plasma and the field of the conductors
   (this is what separates beta_p from l_i; the external magnetics alone hardly do). The readings are linear in z, y = y0
   + H q + noise, with H from the Green's functions of the 38 probes and 38 flux loops and unit rows for the currents, so
   the assimilation is a steady-state Kalman filter with a fixed gain: the statistical form of a linear real-time
   equilibrium reconstruction, with memory. The flux map, the boundary flux (limiter or X-point) and the control-point
   gaps then follow from the same formulas as the simulator's. The plasma resistance comes from a second, two-state filter
   on the current-weighted flux.

The statistics are shipped in data/realtime_*.npz, one file per plasma shape, for the grid 33x65.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import pathlib
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import core, design
from .machine import Machine

DATA = pathlib.Path(__file__).resolve().parent / "data"


class Gains(NamedTuple):
    """Gains of the rule controllers (policies.py). The defaults are the starting values of the search."""
    tau_c: float = 0.01          # s, coil-current loops
    tau_ip: float = 0.01         # s, plasma-current loop
    kp: float = -3.0e4           # V/turn per m, fast vertical loop on the G coil
    kd: float = -10.0            # V/turn per m/s
    kR: float = 0.3              # T per m of radial error
    tau_G: float = 0.05          # s, offload of the fast vertical coil
    tau_off: float = 0.02        # s, the shaping coils take over the radial field the G coil is making
    tau_f: float = 0.0           # s, low-pass on the height of the current centroid
    kRi: float = 10.0            # T per m s
    Rp_nom: float = 4.0e-6       # ohm, the twin's prior median
    ki_ip: float = 0.0           # ohm per (A s) of Ip error: integral action on the plasma-resistance feedforward
    ks_p: float = 0.0            # shape loop, proportional (1)
    ks_i: float = 0.0            # shape loop, integral (1/s)
    cut: float = 0.1             # damping of the pseudo-inverse relative to the largest singular value
    tau_s: float = 5e-4          # s, low-pass on the reconstructed gaps
    max_off: float = 6000.0      # At, limit of the shape-loop reference offsets


PROFILE = ("beta0", "alpha_n", "beta_p", "li3")


class Recon(NamedTuple):
    z0J: jax.Array   # (P,) mean of the current-density deviation
    LJ: jax.Array    # (P, r)
    v0: jax.Array    # (C,) error of the conductor observer, coils and vessel bands
    LV: jax.Array    # (C, r)
    p0: jax.Array    # (4,) PROFILE
    LP: jax.Array    # (4, r)
    y0: jax.Array    # (m,) m = 2 n_probe + C + 1: compensated magnetics, conductor currents, plasma current
    H: jax.Array     # (m, r)
    G: jax.Array     # (r, m) gain of the first record (prior N(0, 1))
    A: jax.Array     # (r, r) one-period transition
    Kf: jax.Array    # (r, m) steady-state gain
    S: jax.Array     # (r, r) Cholesky factor of the steady-state posterior covariance
    psi_err: jax.Array  # (3,) error of the reconstructed current-weighted flux on the twin, AR(1) plus white:
                        # standard deviation (Wb), one-period correlation, white part (Wb)
    U: jax.Array     # response matrix d gap (m) / d reference (At) = U diag(s) Vt
    s: jax.Array
    Vt: jax.Array


class Belief(NamedTuple):
    """State of the estimator: the plasma and the conductors at the time of the last magnetics (one period old)."""
    k: jax.Array         # records received this episode
    I: jax.Array         # (C,) conductor currents
    Ip: jax.Array        # measured plasma current
    v_prev: jax.Array    # action that leads to the state the next record describes
    q: jax.Array         # (r,) reconstruction coefficients
    axis: jax.Array      # (2,) magnetic axis, search seed of the next reconstruction
    psi_R: jax.Array     # (3,) current-weighted flux (Wb), plasma resistance (micro-ohm), slow flux error (Wb)
    P: jax.Array         # (3, 3) their covariance


class Carry(NamedTuple):
    est: Belief
    z: jax.Array         # filtered height
    I_oh: jax.Array
    r_int: jax.Array
    ip_int: jax.Array    # A s
    g_f: jax.Array       # filtered gaps
    g_int: jax.Array     # m s


def loop_constants(env) -> dict:
    """Constants of the position, current and shape loops, from the matrices of the twin."""
    m, d = env.mats, env.ref
    nc = env.ncoil
    iOH = env.coil_names.index("OH")
    w = d["w"]
    M_pOH = float(w @ m["M_gc"][m["P"], iOH])   # flux at the plasma per OH ampere-turn
    L_p = float(w @ m["M_pp"] @ w)
    # J-weighted vertical field at the plasma per ampere-turn of each coil (from the flux map)
    nz, nr = m["pmask"].shape
    psi = m["M_gc"][:, :nc].reshape(nz, nr, nc)
    Bz = np.gradient(psi, m["dR"], axis=1) / (2 * np.pi * m["R"][None, :, None])
    b = (w[:, None] * Bz.reshape(-1, nc)[m["P"]]).sum(0)
    isF = np.array([n.startswith("F") for n in env.coil_names])
    bF = np.where(isF, b, 0.0)
    uF = bF / (bF @ bF)                         # ampere-turns per tesla of uniform-ish Bz
    BR = -np.gradient(psi, m["dZ"], axis=0) / (2 * np.pi * m["R"][None, :, None])
    bR = (w[:, None] * BR.reshape(-1, nc)[m["P"]]).sum(0)
    isEF = np.array([n[0] in "EF" for n in env.coil_names])
    bEF = np.where(isEF, bR, 0.0)
    uR = bEF / (bEF @ bEF)                      # ampere-turns per tesla of radial field (up-down antisymmetric)
    return dict(Mblk=jnp.asarray(m["M_cc"][:nc, :nc], jnp.float32), Rhat=jnp.asarray(m["Rhat"][:nc], jnp.float32),
                Iref=jnp.asarray(d["I"][:nc], jnp.float32), iOH=iOH, M_pOH=M_pOH, L_p=L_p,
                vmax=env.v_max, iG=env.iG, uF=jnp.asarray(uF, jnp.float32), bOH=float(b[iOH]),
                R_ref=float(d["axis"][0]), z_ref=float(d["axis"][1]), uR=jnp.asarray(uR, jnp.float32), bR_G=float(bR[env.iG]))


class Controller:
    """Constants and pure functions for one twin environment (role="twin", obs_level="sensors")."""

    def __init__(self, twin, L_coil: float = 0.15):
        self.env = env = twin
        m = env.mats
        self.nc, self.nC, self.nP = env.ncoil, env.nC, len(m["P"])
        self.L_coil = L_coil
        f = lambda x: jnp.asarray(x, jnp.float32)
        w = np.asarray(env.ref["w"])
        self.w0 = f(w)
        self.Rp_, self.Zp_ = f(m["Rp"]), f(m["Zp"])
        c = loop_constants(env)
        # the loops act on the current centroid, not on the magnetic axis: it is linear in the plasma current
        self.c = {**c, "R_ref": float(w @ m["Rp"]), "z_ref": float(w @ m["Zp"])}
        self.vol = f(m["v_max"])
        self.idx = np.array([i for i, n in enumerate(env.coil_names) if n[0] in "EF"])
        self.M_gp, self.M_gc, self.Lp, self.Lc = f(m["M_gp"]), f(m["M_gc"]), f(m["Lp"]), f(m["Lc"])
        self.shp = m["pmask"].shape
        self.Hp = np.vstack([m["Bt_p"], m["FLp"]])
        self.Hc = np.vstack([m["Bt_c"], m["FLc"]])
        self.Hw0, self.Hcj = f(self.Hp @ w), f(self.Hc)
        self.Mcw = f(m["M_cp"] @ w)

        self.reduced_for = self.reduced = None

    def reduce(self, rc):
        """Prepare `equilibrium` for one calibration: the flux map becomes a product with a (2145, 100) matrix instead of
        (2145, 1897), so that a control period fits into the time a real controller has."""
        f = lambda x: jnp.asarray(x, jnp.float32)
        n = lambda x: np.asarray(x, np.float64)
        self.reduced = tuple((f(n(Gp) @ n(rc.z0J) + n(Gc) @ n(rc.v0)), f(n(Gp) @ n(self.w0)), f(n(Gp) @ n(rc.LJ) + n(Gc) @ n(rc.LV)), Gc)
                             for Gp, Gc in ((self.M_gp, self.M_gc), (self.Lp, self.Lc)))
        self.reduced_for = rc
        return rc

    # ---------------------------------------------------------------- estimation
    def split(self, mag):
        n = 2 * self.env.n_probe
        return mag[:n], mag[n: n + self.nc], mag[-1]

    def belief0(self, r, Rp_uohm=4.0, sd_log=0.5):
        e = self.env
        return Belief(k=jnp.int32(0), I=e.I_ref, Ip=jnp.float32(e.Ip0), v_prev=jnp.zeros(self.nc), q=jnp.zeros(r), axis=e.axis0,
                      psi_R=jnp.array([e.Psi0, Rp_uohm, 0.0], jnp.float32), P=jnp.diag(jnp.array([1e-6, (sd_log * Rp_uohm) ** 2, 0.0], jnp.float32)))

    def predict(self, rc, b, action):
        """One period: circuits with the applied voltage, statistical transition of q, flux decay by resistance.
        `action` is the one issued now; the state the next record describes was driven by the action before it. The first
        two records of an episode both describe the initial state, so nothing moves before the third."""
        st, dt = self.env.st, self.env.dt_s
        v = jnp.zeros(self.nC).at[: self.nc].set(b.v_prev * self.vol)
        go = b.k >= 2
        I = jnp.where(go, st.Ainv @ (st.M_cc @ b.I + dt * v), b.I)
        F = jnp.eye(3).at[0, 1].set(-1e-6 * b.Ip * dt).at[2, 2].set(rc.psi_err[1])
        Q = jnp.zeros((3, 3)).at[2, 2].set(rc.psi_err[0] ** 2 * (1.0 - rc.psi_err[1] ** 2))
        return b._replace(I=I, v_prev=action, q=jnp.where(go, rc.A @ b.q, b.q), psi_R=jnp.where(go, F @ b.psi_R, b.psi_R),
                          P=jnp.where(go, F @ b.P @ F.T + Q, b.P))

    def features(self, y, I, Ip):
        """Probes and loops without the reference plasma at the measured Ip and the observed conductors; the conductor
        currents and Ip relative to the reference."""
        return jnp.concatenate([y - self.Hcj @ I - self.Hw0 * Ip, I - self.env.I_ref, jnp.array([Ip - self.env.Ip0])])

    def update(self, rc, b, mag, mask=None):
        """Assimilate one record. mask (n_meas,) of booleans marks the channels that arrived."""
        y, I_meas, Ip = self.split(mag)
        n = 2 * self.env.n_probe
        ok = jnp.ones(mag.shape[0], bool) if mask is None else mask
        Ip = jnp.where(ok[-1], Ip, b.Ip)
        first = b.k == 0
        I = b.I - jnp.where(first, 0.0, Ip - b.Ip) * (self.env.st.Ainv @ self.Mcw)
        L = jnp.where(first, (jnp.arange(self.nc) == self.env.iG).astype(jnp.float32), self.L_coil)
        I = I.at[: self.nc].add(jnp.where(ok[n: n + self.nc], L * (I_meas - I[: self.nc]), 0.0))
        r = self.features(y, I, Ip) - rc.y0
        use = jnp.concatenate([ok[:n], jnp.ones(self.nC, bool), ok[-1:]])
        q = jnp.where(first, rc.G @ jnp.where(use, r, 0.0), b.q + rc.Kf @ jnp.where(use, r - rc.H @ b.q, 0.0))
        b = b._replace(k=b.k + 1, I=I, Ip=Ip, q=q)
        eq = self.equilibrium(rc, b)
        P0 = jnp.where(first, b.P.at[2, 2].set(rc.psi_err[0] ** 2), b.P)
        h = jnp.array([1.0, 0.0, 1.0])
        Ph = P0 @ h
        K = Ph / (h @ Ph + rc.psi_err[2] ** 2)
        x = b.psi_R + K * (eq["pl"].Psi - h @ b.psi_R)
        P = P0 - jnp.outer(K, Ph)
        return b._replace(axis=eq["pl"].axis, psi_R=x.at[1].set(jnp.clip(x[1], 0.3, 30.0)), P=0.5 * (P + P.T)), eq

    def equilibrium(self, rc, b, dq=None, dI=0.0, dIp=0.0):
        """Everything derived from a belief: plasma (current density, Ip, flux, axis), flux map, boundary, gaps, current
        centroid, profile quantities."""
        q = b.q if dq is None else b.q + dq
        Ip = b.Ip + dIp
        J = self.w0 * Ip + rc.z0J + rc.LJ @ q
        I = b.I + dI + rc.v0 + rc.LV @ q
        if rc is self.reduced_for:                                # same sums, the large Green's matrix multiplied out beforehand
            psi, psi_l = (c + w * Ip + L @ q + M @ (b.I + dI) for c, w, L, M in self.reduced)
        else:
            psi, psi_l = self.M_gp @ J + self.M_gc @ I, self.Lp @ J + self.Lc @ I
        bd = core.boundary(psi.reshape(self.shp), psi_l, b.axis, self.env.st)
        tot = J.sum()
        w = J / tot
        pl = core.Plasma(I=I, w=w, Ip=tot, Psi=w @ psi[self.env.st.Pidx], axis=jnp.stack([bd["ra"], bd["za"]]))
        return dict(pl=pl, gaps=self.env._gaps(pl, bd["psib"]), rz=jnp.stack([w @ self.Rp_, w @ self.Zp_]), prof=rc.p0 + rc.LP @ q,
                    psi=psi.reshape(self.shp), psib=bd["psib"], diverted=bd["diverted"])

    # ---------------------------------------------------------------- control
    def shape_offsets(self, g, rc, g_f, g_int):
        e = g.ks_p * g_f + g.ks_i * g_int
        d = rc.s / (rc.s**2 + (g.cut * rc.s[0]) ** 2)
        return jnp.clip(-(rc.Vt.T @ (d * (rc.U.T @ e))), -g.max_off, g.max_off)

    def carry0(self, rc):
        e, z = self.env, jnp.float32(0.0)
        return Carry(est=self.belief0(rc.LJ.shape[1]), z=z, I_oh=self.c["Iref"][self.c["iOH"]], r_int=jnp.zeros(2), ip_int=z,
                     g_f=jnp.zeros(e.n_gap), g_int=jnp.zeros(e.n_gap))


CALIBRATION_VERSION = 2     # format of the shipped files


def fingerprint(env) -> str:
    """Digest of the inputs a calibration depends on: machine description, target, profile, grid, time step, and the format
    of the calibration (version and field names). No computed number enters, so it is the same on every computer."""
    def plain(x):
        if isinstance(x, (float, np.floating)):
            return f"{float(x):.6g}"
        if isinstance(x, dict):
            return {k: plain(v) for k, v in sorted(x.items())}
        return [plain(v) for v in x] if isinstance(x, (list, tuple)) else x
    nr, nz = map(int, env.grid.split("x"))
    target = design.LSN_TARGET if env.config == "lsn" else design.DEFAULT_TARGET
    d = plain(dict(machine=dataclasses.asdict(Machine(grid_nr=nr, grid_nz=nz)), config=env.config, target=target, profile=design.DEFAULT_PROFILE,
                   Ip=float(env.Ip0), dt=env.dt_s, version=CALIBRATION_VERSION, fields=Recon._fields))
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def loadz(path) -> dict:
    """Arrays of a shipped file. The bytes of floating-point numbers are stored grouped by significance, which compresses better."""
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    return {k: np.moveaxis(v, 0, -1).copy().view(f"f{len(v)}")[..., 0] if v.dtype == np.uint8 else v for k, v in d.items()}


def data_file(env) -> pathlib.Path:
    return DATA / f"realtime_{env.config}_{env.grid}.npz"


def calibration_problem(env, path) -> str:
    """Why this calibration file cannot serve this environment; empty if it can."""
    if not path.exists():
        return "there is no such file"
    z = loadz(path)
    differ = sorted(set(Recon._fields) ^ (set(z) - {"fingerprint", "version"}))
    if differ:
        return f"its fields differ from this code: {', '.join(differ)}"
    version = int(z["version"]) if "version" in z else 1
    if version != CALIBRATION_VERSION:
        return f"it was written by calibration version {version}, this code has version {CALIBRATION_VERSION}"
    if str(z["fingerprint"]) != fingerprint(env):
        return "it belongs to another machine description, target or time step"
    return ""


def load_recon(ctl):
    """The shipped calibration. One that does not fit is an error."""
    path = data_file(ctl.env)
    why = calibration_problem(ctl.env, path)
    if why:
        raise RuntimeError(f"no usable calibration of the equilibrium reconstruction for config {ctl.env.config!r}, grid {ctl.env.grid} ({path.name}: {why}). "
                           "Controllers and estimator are shipped for the grid 33x65 at 0.1 ms; the environment itself runs on other grids too.")
    z = loadz(path)
    return Recon(**{k: jnp.asarray(z[k], jnp.float32) for k in Recon._fields})


@functools.lru_cache(maxsize=4)
def _controller(config, grid, dt):
    """Built on the twin with the solver the calibration files were made with."""
    from .env import TokamakEnv
    ctl = Controller(TokamakEnv("twin", config=config, grid=grid, dt=dt, solver="picard"))
    return ctl, ctl.reduce(load_recon(ctl))


def controller_for(env):
    return _controller(env.config, env.grid, env.dt_s)


def recon_tag(env) -> str:
    """Digest of the shipped calibration file's contents: errors measured with one calibration do not describe another."""
    h, z = hashlib.sha256(), loadz(data_file(env))
    for k in sorted(z):
        h.update(k.encode())
        h.update(z[k].tobytes())
    return h.hexdigest()[:16]


def outside_jit(f):
    """Runs f with concrete arrays although a caller traces: the controllers are built once and kept, whoever asks first."""
    @functools.wraps(f)
    def g(*a, **k):
        with jax.ensure_compile_time_eval():
            return f(*a, **k)
    return g

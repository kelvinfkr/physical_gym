# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Linear-quadratic and predictive control of the tokamak from the magnetics.

One time step of the evolutive equilibrium has 83 dynamic states: the fluxes linked with the 82 conductors and with the
plasma,
    Phi = M_cc I + M_cp J,  Phi' = Phi + dt (V a - R I'),     Psi' = Psi - dt R_p Ip',
and the currents, the plasma current and the gaps at its end are functions of (Phi + dt V a, Psi, profile). data/linear_*.npz
holds that function of the TWIN at the design equilibrium and its derivatives (double precision, converged iteration). The state of
the controllers is
    z = [Phi - Phi0 (82), Psi - Psi0, beta0 - b0, alpha_n - a0, dR_p (micro-ohm), d_gap (cm), d_ip (%), 1]
with constant output errors d, reconstructed minus linear-model output (offset-free tracking), and AR(1) profile drifts.

`Observer`  z from the magnetics: the reconstruction of realtime.py and the raw readings correct a prediction with the known
            voltages; the linear model then bridges the one-period measurement delay.
"lqg"       a = -K z, K from a finite-horizon Riccati recursion.
"twin_mpc"  the environment's own reward (absolute errors, coil over-current) minimised over 60 periods of the linear twin
            model, solved anew every period from the same z.

Origin of the numbers: the linear model is the twin's, the observer gains are fitted on twin discharges. The weights were selected
by returns on the twin, 384 settings per plasma shape. For "limited" the range of that search came from a scan by hand on the plant
(about 50 settings, at most 1,100,000 plant steps); for "lsn" the search started at the rounded weights of "limited".
"""
from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...core.rollout import Policy
from . import core, realtime as rt


class Weights(NamedTuple):
    """Riccati cost per step: q_ip e_ip^2 + q_gap mean gap^2 + q_I sum (I - I_ref)^2/I_max^2 + q_G (I_G/I_max)^2 + r |a|^2
    (r_G for the vertical-control coil), discounted by 1 - leak; units %, cm, 1."""
    r: float = 0.125
    r_G: float = 0.125
    q_gap: float = 13.8
    q_G: float = 0.54
    q_I: float = 2.8e-3
    leak: float = 0.0189
    q_ip: float = 1.0


LQG_WEIGHTS = {"limited": Weights(0.12543278835330293, 0.12531067281487956, 13.785920377915211, 0.5424077523996044, 0.002801321324368247, 0.01885570164307799),
               "lsn": Weights(0.205187, 0.624819, 5.55953, 0.369135, 0.0037512, 0.0036088, 1.40837)}
MPC_TUNE = {"limited": (0.06, 1.2, 0.04), "lsn": (0.12, 0.3, 0.04)}      # r, eps_ip, eps_gap of twin_mpc, best of 60 on the twin


# -------------------------------------------------------------------- linear model
def data_file(env):
    return rt.DATA / f"linear_{env.config}_{env.grid}.npz"


def load_linear(env):
    f = data_file(env)
    if f.exists():
        z = rt.loadz(f)
        if str(z["tag"]) == rt.fingerprint(env):
            return {k: np.asarray(z[k], np.float64) for k in ("y0", "Jb", "JP", "Jp")}
    raise RuntimeError(f"no linear model for config {env.config!r}, grid {env.grid}; it is shipped for the grid 33x65")


class Linear:
    """z' = A z + B a, y = C z + D a with y = [I_coil / I_max (18), Ip error (%), gaps (cm)] at the end of the step."""

    def __init__(self, env, lin):
        p = env.default_params()
        m = env.mats
        nC, nc, ng, dt = env.nC, env.ncoil, env.n_gap, env.dt_s
        self.nC, self.nc, self.ng = nC, nc, ng
        self.iP, self.ip, self.iR, self.ig, self.iI, self.i1 = nC, slice(nC + 1, nC + 3), nC + 3, slice(nC + 4, nC + 4 + ng), nC + 4 + ng, nC + 5 + ng
        n = self.n = nC + 6 + ng
        self.Iref, self.imax, self.Ip0, self.Psi0 = np.asarray(env.ref["I"], float), np.asarray(m["i_max"], float), float(env.Ip0), float(env.Psi0)
        self.prof0, self.Rp0 = np.array([env.prof0["beta0"], env.prof0["alpha_n"]], float), 1e6 * float(p.Rp_mean)
        y0, Jb, JP, Jp = lin["y0"], lin["Jb"], lin["JP"], lin["Jp"]
        B0 = np.zeros((nC, nc))
        B0[:nc, :nc] = np.diag(dt * np.asarray(m["v_max"], float))
        rho = np.exp(-dt / np.array([float(p.beta0_tau), float(p.alphan_tau)]))
        ny = len(y0)
        Yz = np.zeros((ny, n))
        Yz[:, :nC] = Jb
        Yz[:, self.iP] = JP
        Yz[:, self.ip] = Jp[:, :2] * rho
        Yz[:, self.iR] = Jp[:, 2]
        Yz[:, self.i1] = y0
        Ya = Jb @ B0
        R = np.zeros((nC, ny))
        R[:, :nC] = np.diag(dt * np.asarray(m["Rhat"], float))
        A = np.eye(n)
        B = np.zeros((n, nc))
        A[:nC] -= R @ Yz
        B[:nC] = B0 - R @ Ya
        A[self.iP] = Yz[nC]
        A[self.iP, self.i1] -= self.Psi0
        B[self.iP] = Ya[nC]
        A[self.ip, self.ip] = np.diag(rho)
        s = np.r_[1.0 / self.imax[:nc], 100.0 / self.Ip0, np.full(ng, 100.0)][:, None]
        row = np.r_[np.arange(nc), nC + 1, nC + 2 + np.arange(ng)]
        C, D = s * Yz[row], s * Ya[row]
        C[nc, self.i1] -= 100.0
        C[nc, self.iI] = 1.0
        C[nc + 1:, self.ig] = np.eye(ng)
        self.A, self.B, self.C, self.D, self.lin = A, B, C, D, lin

    @functools.lru_cache(maxsize=16)
    def riccati(self, w: Weights, N=500, value=False):
        """Gain of the first of N steps, a = -K z; value: also the matrix P of the cost of these N steps, z' P z. Read-only arrays."""
        nc, ng = self.nc, self.ng
        W = np.r_[np.full(nc - 1, w.q_I), w.q_G, w.q_ip, np.full(ng, w.q_gap / ng)]
        C = self.C.copy()
        C[:nc, self.i1] -= self.Iref[:nc] / self.imax[:nc]
        t = np.ones(self.n)
        t[: self.nC + 1] = 0.02
        t[self.ip] = 0.1                    # typical sizes, for conditioning
        A, B, C, D = self.A * t / t[:, None], self.B / t[:, None], C * t, self.D
        Q, S, Ru, g = (C.T * W) @ C, (C.T * W) @ D, (D.T * W) @ D + np.diag(np.r_[np.full(nc - 1, w.r), w.r_G]), 1.0 - w.leak
        P = np.zeros_like(Q)
        gain = lambda P: np.linalg.solve(Ru + g * B.T @ P @ B, g * B.T @ P @ A + S.T)

        def back(P):
            K = gain(P)
            M = A - B @ K
            P = Q + g * M.T @ P @ M - S @ K - K.T @ S.T + K.T @ Ru @ K
            return K, 0.5 * (P + P.T)
        for _ in range(N - 1):
            P = back(P)[1]
        K, P = back(P)
        K = K / t
        P = P / t / t[:, None]
        if not np.isfinite(K).all():
            raise FloatingPointError("Riccati recursion diverged")
        K.flags.writeable = P.flags.writeable = False                                     # shared between callers
        return (K, P) if value else K


@functools.lru_cache(maxsize=4)
def _linear(config, grid, dt):
    env = rt._controller(config, grid, dt)[0].env
    return Linear(env, load_linear(env))


def linear_for(env):
    return _linear(env.config, env.grid, env.dt_s)


# -------------------------------------------------------------------- state of the controllers
class Zmap:
    """The controller state from a plasma (reconstructed, or the planner's own)."""

    def __init__(self, ctl, L: Linear):
        f = lambda x: jnp.asarray(np.asarray(x), jnp.float32)
        m, self.L = ctl.env.mats, L
        M_cc, M_cp = np.asarray(m["M_cc"], float), np.asarray(m["M_cp"], float)
        self.Mcc, self.Mcp, self.Iref, self.J0 = f(M_cc), f(M_cp), f(L.Iref), f(M_cp @ np.asarray(ctl.env.ref["w"], float) * L.Ip0)
        r = np.r_[L.nC + 1, L.nC + 2 + np.arange(L.ng)]                                    # Ip and gaps
        s = np.r_[100.0 / L.Ip0, np.full(L.ng, 100.0)]
        self.Yb, self.YP, self.Yp = f(s[:, None] * L.lin["Jb"][r]), f(s * L.lin["JP"][r]), f(s[:, None] * L.lin["Jp"][r, :2])
        self.y0 = f(s * (L.lin["y0"][r] - np.r_[L.Ip0, np.zeros(L.ng)]))
        self.prof0 = f(L.prof0)
        self.A, self.B = f(L.A), f(L.B)

    def __call__(self, pl, prof2, Rp_uohm, gaps, Ip):
        L = self.L
        dPhi = self.Mcc @ (pl.I - self.Iref) + (self.Mcp @ (pl.Ip * pl.w) - self.J0)
        dPsi, dp = pl.Psi - L.Psi0, prof2 - self.prof0
        y = self.Yb @ dPhi + self.YP * dPsi + self.Yp @ dp + self.y0
        d = jnp.concatenate([(100.0 * (Ip / L.Ip0 - 1.0))[None], 100.0 * gaps]) - y        # output errors of the linear model
        return jnp.concatenate([dPhi, dPsi[None], dp, (Rp_uohm - L.Rp0)[None], d[1:], d[:1], jnp.ones(1)])


class Tracked(NamedTuple):
    b: rt.Belief         # reconstruction (realtime.py)
    z: jax.Array         # controller state predicted for the present


class ObserverGains(NamedTuple):
    F: jax.Array         # (n, n)  on the reconstructed state minus the prediction
    G: jax.Array         # (n, m)  on the scaled readings minus their prediction
    H: jax.Array         # (m, n)  scaled readings of a state, regression on twin discharges (its last column is the constant)
    scale: jax.Array     # (m,)    of the readings


class Observer:
    """Controller state from the observations. The magnetics of a period are reconstructed into a state z_rec that is one
    period old; without gains that state is moved to the present by the linear model with the voltage applied since. With
    gains, an observer on the linear model with the known voltages averages the noise of single records:
        z^ = z- + F (z_rec - z-) + G (y - H z-),    z-' = A z^ + B a."""

    def __init__(self, ctl, rc, zm, gains=None):
        self.ctl, self.rc, self.zm = ctl, rc, zm
        self.gains = None if gains is None else jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), gains)

    def init(self):
        return Tracked(self.ctl.belief0(self.rc.LJ.shape[1]), jnp.zeros(self.zm.L.n))

    def record(self, b, obs):
        """Belief after the new record, reconstruction, controller state at the time of the record."""
        b, eq = self.ctl.update(self.rc, self.ctl.predict(self.rc, b, obs["v_last"]), obs["magnetics"])
        return b, eq, self.zm(eq["pl"], eq["prof"][:2], b.psi_R[1], eq["gaps"], b.Ip)

    def correct(self, g, z_pred, z_rec, y):
        z = z_pred + g.F @ (z_rec - z_pred) + g.G @ (y / g.scale - g.H @ z_pred)
        return z.at[-1].set(1.0)

    def __call__(self, est, obs):
        """-> estimate, reconstruction, state at the present time."""
        zm = self.zm
        b, eq, z = self.record(est.b, obs)
        if self.gains is not None:
            z = jnp.where(b.k > 1, self.correct(self.gains, est.z, z, obs["magnetics"]), z)
        z = jnp.where(b.k > 1, zm.A @ z + zm.B @ obs["v_last"], z)
        return Tracked(b, z), eq, z


def observer_file(env):
    return rt.DATA / f"observer_{env.config}_{env.grid}.npz"


def load_observer(env):
    """The shipped observer gains."""
    f = observer_file(env)
    z = rt.loadz(f)
    if str(z["tag"]) != rt.recon_tag(env):
        raise RuntimeError(f"{f.name} belongs to another calibration")
    return ObserverGains(*(z[k].astype(np.float32) for k in ObserverGains._fields))


def _broadcast(c0):
    return lambda n: jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), c0)


def lqg_policy(ctl, rc, L, K, gains=None, delay=0):
    """Policy parameters: None or a controller gain (18, n). delay 1: the action takes a whole period to compute, it is issued
    one period after the data it is based on and is meant for the state predicted for that time."""
    ob, K0 = Observer(ctl, rc, Zmap(ctl, L), gains), jnp.asarray(K, jnp.float32)

    def one(pp, est, obs):
        est, _, z = ob(est, obs)
        return jnp.clip(-((K0 if pp is None else pp) @ z), -1.0, 1.0), est

    def late(pp, c, obs):
        est, a = c
        est, _, z = ob(est, obs)
        return a, (est, jnp.clip(-((K0 if pp is None else pp) @ (ob.zm.A @ z + ob.zm.B @ a)), -1.0, 1.0))

    @core.full_precision
    def apply(pp, cr, obs, done, key):
        return jax.vmap(late if delay else one, (None, 0, 0))(pp, cr, obs)
    return Policy(apply, _broadcast((ob.init(), jnp.zeros(L.nc)) if delay else ob.init()))


class MPCCarry(NamedTuple):
    est: Tracked
    a: jax.Array         # (nc,) action computed for the coming period, used with delay = 1
    w: jax.Array         # (H, ny) weights of the squared errors along the horizon, from the previous period
    ref: jax.Array       # (H, ny) their targets


def twin_mpc(ctl, rc, L, W: Weights, params, gains=None, H=60, sweeps=2, soft=0.92, tune=None, delay=0, true_state=False):
    """Linear predictive control with coil-current limits, solved anew every period on the state of the observer. The
    environment's own reward, a sum of absolute errors plus the over-current penalty, over H periods by iteratively
    reweighted least squares: one Riccati recursion per sweep, weights carried over from the previous period. Beyond the horizon:
    value function of the LQG controller. Voltages are clipped in the forward pass. Policy parameters: None or (r, eps_ip, eps_gap),
    one set or one per environment: voltage penalty, and the widths (%, cm) over which |error| is treated as smooth. With an
    uncertain estimate the EXPECTED absolute error is smooth over about 1.25 standard deviations of the estimate.
    delay 1: the action takes a whole period to compute, it is issued one period after the data it is based on.
    true_state: a reference, not a baseline; the controller state comes from the environment state (pass that to apply)."""
    ob = Observer(ctl, rc, Zmap(ctl, L), gains)
    nc, ng, ny, n = L.nc, L.ng, L.nc + 1 + L.ng, L.n
    f = lambda x: jnp.asarray(np.asarray(x), jnp.float32)
    sc = np.ones(n)
    sc[: L.nC + 1] = 0.02
    sc[L.ip] = 0.1
    A, B, C, D = f(L.A * sc / sc[:, None]), f(L.B / sc[:, None]), f(L.C * sc), f(L.D)
    tail = f(0.5 * L.riccati(W, value=True)[1] * sc * sc[:, None])
    isc = f(1.0 / sc)
    wa = jnp.concatenate([jnp.asarray(params.w_ip_per_pct)[None], jnp.full(ng, params.w_gap_per_cm / ng)]).astype(jnp.float32)
    wo = jnp.float32(params.w_overcurrent)

    def solve(x, w, ref, r):
        def back(P, q):
            w, ref = q
            Ct = C.at[:, -1].add(-ref)
            CW = Ct.T * w
            BP = B.T @ P
            K = jnp.linalg.solve((D.T * w) @ D + r * jnp.eye(nc) + BP @ B, BP @ A + D.T @ CW.T)
            Acl, Ccl = A - B @ K, Ct - D @ K
            P = Acl.T @ P @ Acl + (Ccl.T * w) @ Ccl + r * K.T @ K
            return 0.5 * (P + P.T), K

        def fwd(x, K):
            a = jnp.clip(-(K @ x), -1.0, 1.0)
            return A @ x + B @ a, (a, C @ x + D @ a)
        return jax.lax.scan(fwd, x, jax.lax.scan(back, tail, (w, ref), reverse=True)[1])[1]

    def majorise(y, eps):
        """Quadratics that touch the cost at y and lie above it: |e| (beyond eps) and max(0, |I| - soft)."""
        I, e = y[:, :nc], y[:, nc:]
        m = jnp.maximum(jnp.abs(jnp.abs(I) - soft), 0.01)
        return jnp.concatenate([wo / (4.0 * m), wa / (2.0 * jnp.maximum(jnp.abs(e), eps))], 1), jnp.concatenate([jnp.sign(I) * (soft - m), 0.0 * e], 1)

    tune = MPC_TUNE.get(ctl.env.config, MPC_TUNE["limited"]) if tune is None else tune

    def one(tune, cr, obs):
        r, *eps = tune
        eps = jnp.concatenate([eps[0][None], jnp.full(ng, eps[1])])
        w, ref = cr.w, cr.ref
        if true_state:
            e = ctl.env
            est, z = cr.est, ob.zm(obs.pl, jnp.stack([e.prof0["beta0"] + obs.beta0, e.prof0["alpha_n"] + obs.alphan]), 1e6 * obs.Rp, obs.gaps, obs.pl.Ip)
        else:
            est, _, z = ob(cr.est, obs)
        if delay:
            z = ob.zm.A @ z + ob.zm.B @ cr.a                                              # state in which the new action will act
        for _ in range(sweeps):
            a, y = solve(isc * z, w, ref, r)
            w1, ref1 = majorise(y, eps)
            good = jnp.isfinite(y).all()
            w, ref = jnp.where(good, w1, w), jnp.where(good, ref1, ref)
        shift = lambda x: jnp.concatenate([x[1:], x[-1:]])
        a = jnp.where(good, a[0], 0.0)
        return cr.a if delay else a, MPCCarry(est, a, shift(w), shift(ref))

    @core.full_precision
    def apply(pp, cr, obs, done, key):
        t = tuple(map(jnp.float32, tune)) if pp is None else pp
        return jax.vmap(one, (0 if jnp.ndim(t[0]) else None, 0, 0))(t, cr, obs)
    y0 = jnp.zeros((H, ny)).at[:, nc:].set(0.5)
    w0, ref0 = majorise(y0, jnp.full(1 + ng, 0.05))
    return Policy(apply, _broadcast(MPCCarry(ob.init(), jnp.zeros(nc), w0, ref0)))


def policies(env, params=None, observer=True) -> dict:
    """{"lqg", "twin_mpc"} for an environment; env supplies only its configuration. observer False: the state is the last
    reconstruction moved to the present, without averaging over records."""
    ctl, rc = rt.controller_for(env)
    L = linear_for(env)
    p = ctl.env.default_params() if params is None else params
    W, g = LQG_WEIGHTS.get(env.config, Weights()), load_observer(env) if observer else None
    return {"lqg": lqg_policy(ctl, rc, L, L.riccati(W), g), "twin_mpc": twin_mpc(ctl, rc, L, W, p, g)}

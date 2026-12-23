# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""State estimate of the tokamak environment (`env.estimator()`, obs_level="belief"): the observer of the LQG controller (lqg.py)
and what the twin says about its errors.

The observer's state z holds the conductor fluxes, the plasma's current-weighted flux, the profile parameters, the plasma
resistance and the output offsets. Shape, axis and profile quantities are linear in a true z; a ridge correction accounts for
the errors of the estimated one. The correction and every standard deviation come from twin discharges under three controllers,
undisturbed and with random and slow voltage errors (data/uncertainty_*.npz). No plant quantity is used anywhere.

Limits. The standard deviations depend on the time since the start of the episode, not on the readings: they hold for the
kind of discharge they were measured on and are too small when a controller lets the plasma wander. The peaking of the
current profile (its exponent alpha_n, the internal inductance l_i) is not reported: the plant's profiles have another second
exponent than the twin's (alpha_m, see MISMATCH), and the twin's errors say nothing about the error this makes.
"""
from __future__ import annotations

import functools
import hashlib
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...assim.protocol import BeliefEstimator, Field, usable
from ...core import twin as pgtwin
from . import core, lqg, policies, realtime as rt

EARLY = "first 20 periods, on the plant"
PROFILE = ("beta0", "beta_p")


class Reading(NamedTuple):
    """Fitted on the twin. u = [reconstruction coefficients of the current density, plasma current / Ip0 - 1]."""
    M: np.ndarray        # (fields, n)  quantities at the present from the state at the present
    t: np.ndarray        # (b,)         periods since the start of the episode
    sd: np.ndarray       # (b, fields)  errors of the quantities at those times on held-out discharges, constant after the last
    sz: np.ndarray       # (b, n)       errors of z at the time of the record
    Lz: np.ndarray       # (n, k)       factor of their correlation matrix
    Mu: np.ndarray       # (r + 1, n)   u from a TRUE state z of the same time
    Lu: np.ndarray       # (r + 1, k)   factor of the covariance of what z leaves open of u


class ObserverBelief(NamedTuple):
    b: rt.Belief         # equilibrium reconstruction of the last record, seed of the next one
    z: jax.Array         # observer state at the time of the last record


class MagneticEstimator(BeliefEstimator):
    """Real-time state estimate of a tokamak environment, with the methods of physical_gym.assim.BeliefEstimator:

        belief, _ = est.start(key, obs)                          # first observation of an episode
        belief, stats = est.advance(belief, action, obs, k, key) # after each step: predict(action), update(readings)
        est.summary(belief) -> {"mean", "std", "obs_age"}        # one entry per est.fields, for the present
        est.equilibrium(belief)                                  # reconstructed plasma, flux map, boundary, gaps (last record)
        est.ensemble(belief, key, n)                             # n states of the twin environment, to plan from

    It uses the magnetics that have arrived, the issued actions and the twin; it has no access to a plant. The magnetics
    are one control period old (obs_age); the linear model moves the state to the present. Pure functions of one
    environment: jit and vmap them."""

    def __init__(self, ctl, rc, L, gains, reading: Reading | None = None):
        self.ctl, self.rc, self.zm = ctl, rc, lqg.Zmap(ctl, L)
        self.ob = lqg.Observer(ctl, rc, self.zm, gains)
        self.params, self.dt_s = ctl.env.default_params(), ctl.env.dt_s
        F = Field
        self.fields = (F("R_axis", "m"), F("Z_axis", "m"), F("Ip", "A"), *(F(f"gap[{i}]", "m") for i in range(ctl.env.n_gap)),
                       *(F(n, "1") for n in PROFILE), F("R_plasma", "uohm", kind="param", low=0.0))
        self.reading = None if reading is None else jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), reading)
        self.Mcc_inv = jnp.asarray(np.linalg.inv(np.asarray(ctl.env.mats["M_cc"], float)), jnp.float32)

    names = property(lambda self: tuple(f.name for f in self.fields))

    @property
    def unreliable(self) -> dict:
        """Quantities whose reported standard deviation is known to be too small, and when (independent check, docs/envs/tokamak.md)."""
        gaps = tuple(n for n in self.names if n.startswith("gap"))
        lsn = self.ctl.env.config == "lsn"
        out = {"R_plasma": "always, on the plant", **{n: EARLY for n in PROFILE + gaps + (("Z_axis",) if lsn else ())}}
        return out if lsn else {**out, "Z_axis": "while the plasma drifts slowly"}

    def reliable(self, belief):
        """One flag per est.fields: False where the reported mean and deviation should not be relied on now."""
        always = np.array([n not in self.unreliable for n in self.names])
        later = np.array([self.unreliable.get(n) == EARLY for n in self.names])
        return jnp.asarray(always) | (jnp.asarray(later) & (belief.b.k > 20))

    def init(self, key=None, params=None, context=None):
        return ObserverBelief(self.ctl.belief0(self.rc.LJ.shape[1]), jnp.zeros(self.zm.L.n))

    def records(self, obs, t=None, params=None):
        return obs["magnetics"]

    def _move(self, belief, v):
        """The state one period later; the first two records of an episode both describe the initial state."""
        return jnp.where(belief.b.k > 1, self.zm.A @ belief.z + self.zm.B @ v, belief.z)

    @core.full_precision
    def predict(self, belief, action, t_next=None, key=None, params=None):
        """`action` is the one issued now. The next record describes the state the action before it led to."""
        a = jnp.clip(jnp.asarray(action, jnp.float32), -1.0, 1.0)
        return ObserverBelief(self.ctl.predict(self.rc, belief.b, a), self._move(belief, belief.b.v_prev))

    @core.full_precision
    def update(self, prior, observed, key=None, params=None):
        """observed: the magnetics vector, or an ObsBatch whose sensor_id is the channel of that vector. A channel that did
        not arrive counts as agreeing with the prediction; with less than half of them the reconstruction is not used."""
        n, mask = self.ctl.env.n_meas, None
        if isinstance(observed, pgtwin.ObsBatch):
            k = prior.b.k
            ok, lag, sensor, _, _ = usable(observed, k * self.dt_s, self.dt_s, 1, n)
            i = jnp.where(ok & (lag == jnp.minimum(k, 1)), sensor, n)
            observed, mask = (jnp.zeros(n).at[i].set(observed.value, mode="drop"), jnp.zeros(n, bool).at[i].set(True, mode="drop"))
        b, eq = self.ctl.update(self.rc, prior.b, observed, mask)
        g = self.ob.gains
        z = self.zm(eq["pl"], eq["prof"][:2], b.psi_R[1], eq["gaps"], b.Ip)
        used = jnp.int32(n)
        if mask is not None:
            used = jnp.sum(mask)
            observed = jnp.where(mask, observed, g.scale * (g.H @ prior.z))
            z = jnp.where((used >= n // 2) | (b.k <= 1), z, prior.z)
        z = jnp.where(b.k > 1, self.ob.correct(g, prior.z, z, observed), z)
        return ObserverBelief(b, z), dict(n_used=used, diverted=eq["diverted"])

    def start(self, key, obs, context=None):
        return self.update(self.init(), self.records(obs))

    def advance(self, belief, action, obs, k=None, key=None):
        return self.update(self.predict(belief, action), self.records(obs))

    @core.full_precision
    def present(self, belief):
        """Controller state at the present time, the one the LQG controller acts on."""
        return self._move(belief, belief.b.v_prev)

    def _at(self, belief, table):
        """Row of a table of errors for the time of the belief."""
        t = self.reading.t
        x = jnp.clip(belief.b.k - 1.0, t[0], t[-1])
        # compare_all: the default method is a loop, and in a scan with `advance` jax 0.12.2 fails to compile it for a GPU
        i = jnp.clip(jnp.searchsorted(t, x, side="right", method="compare_all") - 1, 0, len(t) - 2)
        f = (x - t[i]) / (t[i + 1] - t[i])
        return (1.0 - f) * table[i] + f * table[i + 1]

    @core.full_precision
    def summary(self, belief):
        m = self.reading.M @ self.present(belief)
        return {"mean": m.at[-1].set(jnp.maximum(m[-1], 0.3)), "std": self._at(belief, self.reading.sd), "obs_age": jnp.where(belief.b.k > 1, self.ctl.env.dt_s, 0.0)}

    def plasma(self, z, u, axis):
        """Plasma of the twin with the conductor fluxes of z and the current density of u: plasma, gaps."""
        ctl, zm = self.ctl, self.zm
        nC = ctl.nC
        J = jnp.maximum(ctl.w0 * ctl.env.Ip0 + self.rc.z0J + self.rc.LJ @ u[:-1], 0.0)
        Ip = ctl.env.Ip0 * (1.0 + u[-1])
        w = J / J.sum()
        I = zm.Iref + self.Mcc_inv @ (z[:nC] + zm.J0 - zm.Mcp @ (Ip * w))
        psi, psi_l = ctl.M_gp @ (Ip * w) + ctl.M_gc @ I, ctl.Lp @ (Ip * w) + ctl.Lc @ I
        bd = core.boundary(psi.reshape(ctl.shp), psi_l, axis, ctl.env.st)
        pl = core.Plasma(I=I, w=w, Ip=Ip, Psi=w @ psi[ctl.env.st.Pidx], axis=jnp.stack([bd["ra"], bd["za"]]))
        return pl, ctl.env._gaps(pl, bd["psib"])

    @core.full_precision
    def ensemble(self, belief, key, n):
        """n states of the twin environment at the present time: observer state and current density drawn from their errors on
        the twin at the time of the record, then moved over the measurement delay by a step of the twin."""
        env, p, r, zm, L = self.ctl.env, self.params, self.reading, self.zm, self.zm.L
        sz = self._at(belief, r.sz)

        def one(k):
            k1, k2, k3, k4 = jax.random.split(k, 4)
            z = belief.z + sz * (r.Lz @ jax.random.normal(k1, (r.Lz.shape[1],)))
            pl, gaps = self.plasma(z, r.Mu @ z + r.Lu @ jax.random.normal(k2, (r.Lu.shape[1],)), belief.b.axis)
            meas = env._measure(pl)
            s, _ = env.reset(k3, p)
            s = s._replace(t=jnp.maximum(belief.b.k - 2, 0), pl=pl, beta0=z[L.ip][0], alphan=z[L.ip][1], Rp=1e-6 * jnp.maximum(L.Rp0 + z[L.iR], 0.3),
                           meas=meas, meas_lag=meas, gaps=gaps)
            # The step knows nothing of the output offsets of z: the plasma current it finds differs from the estimated one, which is
            # accurate. The difference is put into the flux of the plasma, the least certain part of z, and the step repeated.
            # C z + D v is the output at the end of the period that starts from z, the time of s1.
            want = L.C[L.nc].astype(np.float32) @ z + L.D[L.nc].astype(np.float32) @ belief.b.v_prev
            step = lambda s: env.step(s, belief.b.v_prev, k4, p)[0]
            miss = 100.0 * (step(s).pl.Ip / env.Ip0 - 1.0) - want
            s1 = step(s._replace(pl=pl._replace(Psi=pl.Psi - miss / zm.YP[0])))
            return jax.tree.map(lambda a, b: jnp.where(belief.b.k > 1, a, b), s1, s)
        return jax.vmap(one)(jax.random.split(key, n))

    @core.full_precision
    def project(self, belief, params=None):
        """Magnetics the belief predicts for its own time, without noise."""
        return self.ob.gains.scale * (self.ob.gains.H @ belief.z)

    @core.full_precision
    def equilibrium(self, belief):
        return self.ctl.equilibrium(self.rc, belief.b)


def uncertainty_file(env):
    return rt.DATA / f"uncertainty_{env.config}_{env.grid}.npz"


def unpack(z, k):
    """A matrix stored in half precision after scaling of columns and rows."""
    return z[k].astype(np.float32) * z[k + "_row"][:, None] * z[k + "_col"]


def tag(env, gains) -> str:
    """Errors measured with one calibration, observer, LQG controller and pair of rules do not describe another."""
    h = hashlib.sha256(rt.recon_tag(env).encode())
    for x in (*gains, np.array(lqg.LQG_WEIGHTS.get(env.config, lqg.Weights())), *(np.array((*r.loops, *r[1:]), float) for r in (policies.TUNED[env.config], policies.OVER_CAP[env.config]))):
        h.update(np.asarray(x, np.float32).tobytes())
    return h.hexdigest()[:16]


@functools.lru_cache(maxsize=4)
def _estimator(config, grid, dt):
    ctl, rc = rt._controller(config, grid, dt)
    g = lqg.load_observer(ctl.env)
    est = MagneticEstimator(ctl, rc, lqg.linear_for(ctl.env), g)
    f = uncertainty_file(ctl.env)
    z = rt.loadz(f)
    if str(z["tag"]) != tag(ctl.env, g):
        raise RuntimeError(f"{f.name} belongs to another calibration, observer or controller")
    return MagneticEstimator(ctl, rc, est.zm.L, g, Reading(*(unpack(z, k) if k in ("Lz", "Lu") else z[k] for k in Reading._fields)))


@rt.outside_jit
def estimator_for(env):
    return _estimator(env.config, env.grid, env.dt_s)

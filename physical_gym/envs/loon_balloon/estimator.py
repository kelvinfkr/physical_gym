# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""State reconstruction for loon-balloon: what a flight computer can know from its instruments, the commands and the published forecast.

  winds     observation-space 4D-Var of the own GPS winds around the forecast (analysis.py)
  vehicle   ensemble Kalman filter over ballonet content, gas temperature, charge and five slow parameters (pump, valve, helium, convection,
            ambient temperature offset); members fly the twin's vertical dynamics (balloon.py, 600 s steps) under the known commands

The input is the dict of raw readings (obs level "sensors"); nothing of the plant's state or parameters is read."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...core import fast
from ...assim.protocol import BeliefEstimator, Field

from . import analysis as A, balloon as B, planner as M, windgen as G
from .grid import GZ
from .params import Vehicle

VEH = Vehicle(**G.FROZEN["vehicle"])  # calibrated on real flights
START_H, STEP_H = 6.0, 0.5
# Width of the twin's prior over this balloon: ln pump, ln valve, ln helium, ln convection, ambient temperature offset [K].
# Spread between 86 real balloons in their flight records (docs/envs/loon_balloon/fleet_spread.json).
PRIOR = (0.13, 0.078, 0.026, 0.15, 1.7)
READ_SD = jnp.array([10.0, 20.0, 0.5, 0.01])  # Pa, Pa, K, 1: instrument noise (env.NOISE)


class ModelError(NamedTuple):
    """Error of the filter's 600 s vertical dynamics and of its small ensemble."""

    flow: float  # share of the ballonet change of the step
    gas: float  # K
    read: float  # inflation of the instrument noise
    walk: float  # random walk of the slow parameters per step, in prior standard deviations


ERROR = ModelError(0.05, 0.1, 8.0, 0.02)  # chosen on flights of the twin at a finer time step, without the plant
SCALE = jnp.array([1000.0, 1.0, VEH.batt_wh])


class Site(NamedTuple):
    """What the solar geometry of planner.py needs."""

    lat0: jnp.ndarray
    lon0: jnp.ndarray
    day: jnp.ndarray
    tprof: jnp.ndarray


def vehicle(ln):
    """Calibrated vehicle with log multipliers (pump, valve, helium, convection)."""
    k = jnp.exp(ln)
    return VEH._replace(k_pump=VEH.k_pump * k[0], k_valve=VEH.k_valve * k[1], n_he=VEH.n_he * k[2], k_conv=VEH.k_conv * k[3])


def climb(b, tgt, site, dT, v, now, dt, n):
    """n steps of dt of the vertical dynamics towards ln p = tgt; the horizontal position is held."""

    def f(b, j):
        h = now + (j + 0.5) * dt / 3600.0
        a, sun = M.track(b.lnp, tgt), M.sun_at(site, b.x, b.y, h)
        return B.step_vertical(b, a, sun, 235.0, site.tprof + dT, v, dt, M.hours_to_sun(site, h))[0], None

    return jax.lax.scan(f, b, jnp.arange(n))[0]


class Belief(NamedTuple):
    """What the flight computer remembers between two readings."""

    log: A.Obs  # own winds with the forecast at the same points
    b: B.State  # [members]
    slow: jnp.ndarray  # [members, 5]
    last: tuple  # previous reading: position, ln p, forecast at lead 0 and its gradient
    site: Site
    n: jnp.ndarray  # readings assimilated
    wind: jnp.ndarray  # [lead, level, 2]      reconstructed wind column
    grad: jnp.ndarray  # [lead, level, 2, 2]
    unc: jnp.ndarray  # [lead, level]


class FlightComputer(BeliefEstimator):
    """Wind analysis and vehicle filter behind one interface; `error` and `prior_sd` replace the settings above."""

    dt_s = 1800.0
    fields = (
        Field("ballonet", "kmol"),
        *(Field(f"ln {n}", kind="param") for n in ("pump", "valve", "helium", "convection")),
        Field("temperature offset", "K", kind="param"),
    )

    def __init__(self, members=32, error=ERROR, prior_sd=PRIOR):
        self.members, self.error, self.prior_sd = int(members), error, jnp.asarray(prior_sd, jnp.float32)

    def init(self, key, params=None):
        """Belief before the first reading: members drawn from the prior of the slow parameters."""
        m, L, Z = self.members, len(A.LEADS), len(GZ)
        z = jnp.zeros
        o = z(m)
        return Belief(
            A.empty(),
            B.State(o, o, o, o, o, o),
            self.prior_sd * jax.random.normal(key, (m, 5)),
            (z(2), z(()), z((Z, 2)), z((Z, 2, 2))),
            Site(z(()), z(()), z(()), z(4)),
            jnp.zeros((), jnp.int32),
            z((L, Z, 2)),
            z((L, Z, 2, 2)),
            jnp.ones((L, Z)),
        )

    def predict(self, belief, applied_actions, t_next, key, params=None):
        """Members fly the commanded target for one step (t_next is implied by the fixed step)."""
        tgt = M.target_lnp(jnp.asarray(applied_actions).reshape(()))
        now = START_H + STEP_H * (belief.n - 1.0)
        b = jax.vmap(lambda b, s: climb(b, tgt, belief.site, s[4], vehicle(s[:4]), now, 600.0, 3))(belief.b, belief.slow)
        q = jax.random.normal(key, (self.members, 7))
        w = self.error
        return belief._replace(
            b=b._replace(n_air=b.n_air + (b.n_air - belief.b.n_air) * w.flow * q[:, 0], t_gas=b.t_gas + w.gas * q[:, 1]),
            slow=belief.slow + w.walk * self.prior_sd * q[:, 2:],
        )

    def records(self, obs, t, params=None):
        """All readings of a step arrive together."""
        return obs

    def ensemble(self, belief, key, n):
        """States of the twin drawn from the belief, for planning."""
        from .planning import draws

        return draws(belief, key, n)

    def summary(self, belief):
        """Mean and standard deviation of `fields`; the wind column is in `entries`."""
        o = self.entries(belief)
        return dict(mean=o["vehicle"], std=o["vehicle_std"])

    def project(self, state, params=None):
        """Predicted (pressure Pa, superpressure Pa, gas temperature K, charge) of one member (B.State, slow parameters)."""
        b, s = state
        v = vehicle(s[:4])
        p = jnp.exp(b.lnp)
        return jnp.stack([p, B.volume(p, v.n_he + b.n_air, b.t_gas, v)[1], b.t_gas, b.charge / VEH.batt_wh])

    def update(self, prior, observed, key, params=None):
        """observed: dict of raw readings of one flight."""
        o, first = observed, prior.n == 0
        now = o["utc_hour"]
        lnp = jnp.log(100.0 * o["pressure"])
        site = Site(o["station"][0], o["station"][1], o["utc_day"], o["forecast_temperature"])
        y = jnp.stack([100.0 * o["pressure"], o["superpressure"], o["gas_temperature"], o["charge"]])
        m = self.members
        sd = READ_SD * self.error.read
        e = sd * jax.random.normal(key, (m, 4))
        tp = lambda s: site.tprof + s[4]
        # vehicle: at the first reading the ballonet follows from the pressure, member by member; later a perturbed-observation EnKF update
        lp0, t0 = jnp.log(y[0] + e[:, 0]), y[2] + e[:, 2]
        n0 = jax.vmap(lambda l, t, s: B.n_air_at(l, t, tp(s), vehicle(s[:4])))(lp0, t0, prior.slow)
        cur = B.State(
            *(jnp.where(first, a, c) for a, c in zip((n0, t0, (y[3] + e[:, 3]) * VEH.batt_wh, lp0), prior.b[:4])),
            jnp.full(m, o["position"][0]),
            jnp.full(m, o["position"][1]),
        )
        X = jnp.concatenate([jnp.stack(cur[:3], -1) / SCALE, prior.slow / self.prior_sd], -1)
        X = X.mean(0) + 1.01 * (X - X.mean(0))
        H = jax.vmap(lambda b, s: self.project((b, s)))(cur, prior.slow) / sd
        dX, dH = X - X.mean(0), H - H.mean(0)
        K = fast.solve_spd_small(dH.T @ dH / (m - 1) + jnp.eye(4), dH.T @ dX / (m - 1))
        X = X + ((y + e) / sd - H) @ K
        slow = X[:, 3:] * self.prior_sd
        na, tg, ch = (X[:, i] * SCALE[i] for i in range(3))
        lp = jax.vmap(lambda l, n, t, s: B.equilibrium_lnp(l, n, t, tp(s), vehicle(s[:4])))(cur.lnp, na, tg, slow)
        b = B.State(na, tg, jnp.clip(ch, 0.0, VEH.batt_wh), lp, cur.x, cur.y)
        # winds: the reading is the mean of the last step, so it belongs to the middle of the track; the forecast there is the mean of both columns
        fc, fg = o["column_wind"], o["column_gradient"]
        lp_, xy_ = prior.last[1], prior.last[0]
        xy = jnp.where(first, o["position"], 0.5 * (o["position"] + xy_))
        z = jnp.where(first, lnp, 0.5 * (lnp + lp_))
        at = lambda c, g, r: jax.vmap(lambda f: fast.interp(z, GZ, f), 1)(c + g @ (r / 100.0))
        f1 = at(fc[0], fg[0], xy - o["position"])
        ub = jnp.where(first, f1, 0.5 * (f1 + at(prior.last[2], prior.last[3], xy - xy_)))
        log = A.add(prior.log, prior.n, jnp.stack([xy[0], xy[1], z, now - jnp.where(first, 0.0, 0.5 * STEP_H)]), ub, o["wind"])
        w, g, unc = A.increment(log, now, fc, fg, *o["position"])
        return Belief(log, b, slow, (o["position"], lnp, fc[0], fg[0]), site, prior.n + 1, w, g, unc), dict(
            innovation=o["wind"] - ub, spread=dH.std(0)
        )

    def entries(self, belief):
        """Reconstruction as observation entries: wind column with uncertainty, ballonet and slow parameters with standard deviations."""
        v = jnp.concatenate([belief.b.n_air[:, None] / 1000.0, belief.slow], -1)
        return dict(
            column_wind=belief.wind,
            column_gradient=belief.grad,
            column_uncertainty=belief.unc,
            vehicle=v.mean(0),
            vehicle_std=v.std(0, ddof=1),
        )

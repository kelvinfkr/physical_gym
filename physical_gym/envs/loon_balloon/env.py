# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Station keeping of a stratospheric balloon that steers by changing its altitude.

    env = make_env(role="plant")      the balloon: ERA5-like winds with unresolved scales, errors of this vehicle, 180 s steps
    env = make_env(role="twin")       the model of it: GEFS-like winds with fitted forecast errors, 600 s steps

One step is 30 minutes: the policy sets a target altitude, the on-board loop pumps or vents towards it (the published safety layers stay on),
and the wind at that altitude carries the balloon. An episode is one flight of 48 h. MISMATCH lists what differs between plant and twin.
"""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...core import Box, Dict, Env

from . import analysis as A, balloon as B, planner as M, policies as P, windgen as G
from .estimator import PRIOR, START_H, STEP_H, VEH, Belief, FlightComputer, Site, vehicle
from .grid import GZ, on_grid
from .planner import action_of, target_lnp

RADIUS_KM, N_STEPS = 50.0, 96
STATIONS = np.array([s[1:] for s in G.CLIMATE["stations"]], np.float32)  # lat, lon
P_LO, P_HI = 4800.0, 14500.0  # Pa, edges of the wind analysis; leaving them is a violation
NOISE = dict(position_km=0.01, wind_ms=0.3, pressure_pa=10.0, superpressure_pa=20.0, gas_temperature_k=0.5, charge=0.01)

MISMATCH = {
    "wind field": dict(
        plant="ERA5-like large-scale wind plus an unresolved random wind",
        twin="forecast with GEFS statistics plus an error drawn from the covariance of the assimilation twin; the two worlds never share a field",
        source="fixed before the original control experiment; spectra: data/wind_climate.json",
    ),
    "law of the forecast error": dict(
        plant="GEFS minus ERA5 (three smooth scales) plus Loon minus ERA5 (three rough scales), not advected",
        twin="three advected scales, four wave packets, ensemble term (analysis.py)",
        source="fitted on recorded flights: residual and theta in data/frozen.json",
    ),
    "vehicle": dict(
        plant="calibrated vehicle times log-normal errors: pump 10 %, valve 10 %, helium 1 %, convection 20 %",
        twin="calibrated vehicle; sample_params draws from the spread between 86 real balloons: pump 13 %, valve 7.8 %, helium 2.6 %, convection 15 %",
        source="plant: chosen, fixed before the original control experiment; twin: docs/envs/loon_balloon/fleet_spread.json; calibrated vehicle: data/frozen.json",
    ),
    "ambient temperature": dict(
        plant="forecast profile plus an offset, 1.5 K sd",
        twin="forecast profile (prior: 1.7 K sd, from the same flight records)",
        source="plant: chosen, fixed before the original control experiment; twin: docs/envs/loon_balloon/fleet_spread.json",
    ),
    "time step": dict(
        plant="180 s",
        twin="600 s, the planning step of the original controller",
        source="chosen: time steps of the original simulator and controller",
    ),
}


class Params(NamedTuple):
    """One flight.  `spread` = 1 adds fresh random instance errors, station and date at every reset; 0 flies exactly these numbers."""

    veh: jnp.ndarray  # log multipliers: pump, valve, helium, convection
    dT: jnp.ndarray  # K, ambient temperature minus forecast profile
    station: jnp.ndarray  # lat, lon [deg]
    day: jnp.ndarray  # UTC day number (days since 1970-01-01)
    spread: jnp.ndarray
    horizon: Any = N_STEPS  # steps


class State(NamedTuple):
    """The balloon, its hidden winds, the last readings and, at obs level "belief", the reconstruction."""

    b: B.State  # ballonet mol, gas K, charge Wh, ln p, x km, y km
    veh: jnp.ndarray
    dT: jnp.ndarray
    tprof: jnp.ndarray  # [4] K, forecast temperature profile
    station: jnp.ndarray
    day: jnp.ndarray
    field: G.Field  # hidden winds
    belief: Belief | None  # reconstruction of the flight computer (obs level "belief"), a function of the readings
    wind: jnp.ndarray  # [2] wind reading: mean over the last step
    dp: jnp.ndarray  # Pa
    target: jnp.ndarray  # ln Pa, last command
    t: jnp.ndarray
    gps: jnp.ndarray | None = None  # [2] km, the position reading of this step, as in the observation


def service_value(d, smooth_km=0.0):
    """Published reward of the Balloon Learning Environment: 1 within 50 km, 0.4 * 2^-((d - 50) / 100) outside."""
    far = 0.4 * 2.0 ** (-jnp.maximum(d - RADIUS_KM, 0.0) / 100.0)
    a = jax.nn.sigmoid((RADIUS_KM - d) / smooth_km) if smooth_km else (d < RADIUS_KM).astype(d.dtype)
    return a + (1 - a) * far


def features(o):
    """The observation as 170 numbers of order one for a neural policy: winds as speed towards the station and across, in units of 10 m/s."""
    x = o["position"]
    d = jnp.sqrt((x**2).sum() + 1.0)
    e = x / d
    w = o["column_wind"][jnp.array([0, 2, 3])]
    to, across = -(w @ e), w[..., 0] * e[1] - w[..., 1] * e[0]
    own = jnp.log(100.0 * o["pressure"])
    lst = 2 * jnp.pi * (o["utc_hour"] + o["station"][1] / 15.0) / 24.0
    v = jnp.concatenate(
        [
            to.reshape(-1) / 10,
            jnp.abs(across).reshape(-1) / 10,
            o["column_uncertainty"][jnp.array([0, 3])].reshape(-1),
            (GZ - own) / 0.3,
            jnp.exp(-0.5 * ((GZ - own) / 0.07) ** 2),
            jnp.stack(
                [
                    d / 100,
                    jnp.exp(-d / 50),
                    jnp.log(d / 50),
                    o["target"],
                    action_of(own),
                    2 * o["charge"] - 1,
                    o["superpressure"] / 1000 - 1,
                    o["sun_elevation"] / 60,
                    o["hours_to_sunrise"] / 12,
                    jnp.sin(lst),
                ]
            ),
        ]
    )
    return jnp.clip(v, -20.0, 20.0)


class LoonBalloonEnv(Env):
    """The balloon as plant or twin; see the module and docs/envs/loon_balloon.md."""

    obs_levels = ("full", "belief", "sensors_ideal", "sensors")
    EDGE_FOR_GRADIENTS_KM = 10.0
    dt_s = STEP_H * 3600.0
    differentiable = True
    max_steps = N_STEPS
    costly_reset = True  # a reset draws a new world: trainers may skip it when no episode ends (no effect on the environment itself)
    # Discount: the effective horizon 1 / (1 - gamma) = 100 steps covers the episode of 96.  The reward is a time share, so nothing at the end
    # of the episode has to be carried back further; an early loss of the balloon only forfeits service that is still to come.
    gamma = 0.99
    gamma_alternative = 0.995
    W_PUMP = 0.02  # price of a full half hour of pumping, in units of half an hour of service (chosen)

    def __init__(self, role="plant", obs_level="sensors", wind="synthetic", members=32, smooth_edge_km=0.0):
        """obs_level: "sensors" raw readings and the published forecast; "belief" the same readings with the forecast replaced by the reconstruction
        of the flight computer; "sensors_ideal" readings without noise; "full" the true winds and vehicle, a reference (sees the true state).
        wind: "synthetic" draws a new world at every reset; "reanalysis" flies eight real boxes of November 2020 (ERA5 as the truth, the GEFS
        mean as the forecast) that come with the package.
        members: ensemble size of the vehicle filter.
        smooth_edge_km: width of a sigmoid in place of the jump of the reward at 50 km, for gradient methods. 0 is the reward that is scored."""
        if role not in ("plant", "twin") or obs_level not in self.obs_levels:
            raise ValueError((role, obs_level))
        if wind not in ("synthetic", "reanalysis"):
            raise ValueError(wind)
        self.real = G.load_sample() if wind == "reanalysis" else None
        self.role, self.obs_level, self.smooth_edge_km = role, obs_level, float(smooth_edge_km)
        if not np.isfinite(self.smooth_edge_km) or self.smooth_edge_km < 0:
            raise ValueError("smooth_edge_km must be finite and nonnegative")
        self.changes_reward = self.smooth_edge_km > 0.0
        self.name = f"loon-balloon-{'twin-' if role == 'twin' else ''}v2"
        self.n_sub = 10 if role == "plant" else 3
        self.sub_s = 1800.0 / self.n_sub
        self.members = int(members)
        self.noisy = 1.0 if obs_level in ("sensors", "belief") else 0.0

    # ---- instances ---------------------------------------------------------------------------------------------
    def _errors(self, key):
        sd = jnp.array((0.10, 0.10, 0.01, 0.20, 1.5) if self.role == "plant" else PRIOR)
        a, b = jax.random.split(key)
        return sd[:4] * jax.random.normal(a, (4,)), sd[4] * jax.random.normal(b)

    def _where(self, key):
        if self.real is not None:
            j = jax.random.randint(key, (), 0, len(self.real.day))
            return jnp.stack([self.real.lat[j], self.real.lon[j]]), self.real.day[j]
        a, b = jax.random.split(key)
        station = jnp.asarray(STATIONS)[jax.random.randint(a, (), 0, len(STATIONS))]
        return station, 18567.0 + jax.random.randint(b, (), 0, 30)  # November 2020, the month of the wind statistics

    def default_params(self):
        """Nominal vehicle at the first station; every reset adds instance errors and draws station and date (spread = 1)."""
        d = self.real
        st, day = (jnp.asarray(STATIONS[0]), jnp.asarray(18567.0)) if d is None else (jnp.stack([d.lat[0], d.lon[0]]), d.day[0])
        return Params(jnp.zeros(4), jnp.asarray(0.0), st, day, jnp.asarray(1.0))

    def sample_params(self, key):
        """One concrete flight.  plant: the vehicle errors of MISMATCH.  twin: estimator.PRIOR."""
        a, b = jax.random.split(key)
        veh, dT = self._errors(a)
        st, day = self._where(b)
        return Params(veh, dT, st, day, jnp.asarray(0.0))

    # ---- physics -------------------------------------------------------------------------------------------------
    def estimator(self, params=None):
        """The flight computer: init / predict / update / summary on the raw readings (estimator.py). `params` is not used:
        the filter holds its prior itself."""
        return FlightComputer(self.members)

    def truth(self, s, x, y, lnp, h):
        """True wind [m/s] at (x km, y km, ln p) and hour h; in a planning state (planning.py) the wind of its box."""
        f = s.field
        if isinstance(f, G.WindBox):
            return on_grid(f.wind, x, y, lnp, h - f.now, f.centre[0], f.centre[1])
        return G.truth(s.field, jnp.stack([x, y, lnp, h]), s.station[1], self.role, self.real)

    def forecast(self, s, q, now=0.0):
        """What the forecast centre says at `now` about q = (km, km, ln p, hours since 00 UTC of the first day)."""
        return G.forecast(s.field, q, s.station[1], self.role, self.real, now)

    def reset(self, key, params):
        k = jax.random.split(key, 8)
        veh, dT = self._errors(k[0])
        st, day = self._where(k[1])
        r = params.spread
        veh, dT = params.veh + r * veh, params.dT + r * dT
        st, day = jnp.where(r > 0, st, params.station), jnp.where(r > 0, day, params.day)
        tp = jnp.array(G.CLIMATE["t_mean"]) + jnp.array(G.CLIMATE["t_sd"]) * jax.random.normal(k[2], (4,))
        field = G.draw(k[3], self.role)
        if self.real is not None:  # the box nearest in station and date
            d = self.real
            j = jnp.argmin(jnp.abs(d.lat - st[0]) + jnp.abs(d.lon - st[1]) + jnp.abs(d.day - day))
            tp = d.tprof[j]
            field = field._replace(case=j.astype(jnp.int32))
        d, az = 200.0 * jax.random.beta(k[4], 1.2, 2.0), jax.random.uniform(k[5], maxval=2 * jnp.pi)
        x, y = d * jnp.cos(az), d * jnp.sin(az)
        lnp = jnp.log(jax.random.uniform(k[6], minval=6000.0, maxval=12000.0))
        v = vehicle(veh)
        site = Site(st[0], st[1], day, tp)
        tg = B.gas_temperature_eq(lnp, B.t_ambient(lnp, tp + dT), M.sun_at(site, x, y, START_H), 235.0, v)
        na = B.n_air_at(lnp, tg, tp + dT, v)
        b = B.State(na, tg, jnp.asarray(0.95 * VEH.batt_wh), lnp, x, y)
        dp = B.volume(jnp.exp(lnp), v.n_he + na, tg, v)[1]
        s = State(b, veh, dT, tp, st, day, field, None, jnp.zeros(2), dp, lnp, jnp.zeros((), jnp.int32))
        a, c = jax.random.split(k[7])
        s = s._replace(wind=self._gps_wind(self.truth(s, x, y, lnp, START_H), a))
        # the first target is the pressure as read: the true one would give the reading error away
        s = s._replace(target=jnp.log(jnp.exp(lnp) + self.noisy * NOISE["pressure_pa"] * jax.random.normal(c, (6,))[2]))
        s = jax.tree.map(lambda v: v.astype(jnp.float32) if jnp.issubdtype(v.dtype, jnp.floating) else v, s)
        return self._read(s, c, None)

    def _gps_wind(self, w, key):
        return w + self.noisy * NOISE["wind_ms"] * jax.random.normal(key, (2,))

    def _read(self, s, key, action):
        """New readings; at obs level "belief" the flight computer digests them (its own random numbers depend on the step only)."""
        if isinstance(s.field, G.WindBox):  # there is no forecast centre inside a plan
            return s._replace(gps=jnp.stack([s.b.x, s.b.y])), {
                k: jnp.full(b.shape, jnp.nan, jnp.float32) for k, b in self._spaces().items()
            }
        o = self.readings(s, key)
        s = s._replace(gps=o["position"])
        if self.obs_level != "belief":
            return s, o
        k1, k2 = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(7), s.t))
        est = self.estimator()
        prior = est.init(k1) if action is None else est.predict(s.belief, action, None, k1)
        s = s._replace(belief=est.update(prior, o, k2)[0])
        return s, self._merge(o, est.entries(s.belief))

    def _merge(self, o, summary):
        return self._clip({**o, **summary})

    def step(self, state, action, key, params):
        s = state
        k1, k2 = jax.random.split(key)
        now = START_H + STEP_H * s.t
        tgt = target_lnp(jnp.asarray(action).reshape(()))
        v = vehicle(s.veh)
        site = Site(*s.station, s.day, s.tprof)
        dt = self.sub_s

        def sub(b, j):
            h = now + (j + 0.5) * dt / 3600.0
            a = M.track(b.lnp, tgt)
            w = self.truth(s, b.x, b.y, b.lnp, h)
            r, dp = B.step_vertical(b, a, M.sun_at(site, b.x, b.y, h), 235.0, s.tprof + s.dT, v, dt, M.hours_to_sun(site, h))
            r = r._replace(x=b.x + w[0] * dt / 1000.0, y=b.y + w[1] * dt / 1000.0)
            return r, (r.x, r.y, r.lnp, jnp.maximum(-a, 0.0), w, dp, r.charge)

        b, (xs, ys, ps, duty, ws, dps, ch) = jax.lax.scan(sub, s.b, jnp.arange(self.n_sub))
        at_start = lambda first, rest: jnp.concatenate([first[None], rest[:-1]])
        sun = jax.vmap(lambda j: M.hours_to_sun(site, now + (j + 0.5) * dt / 3600.0))(jnp.arange(self.n_sub))
        used = B.mean_pump_run(duty, at_start(s.b.lnp, ps), dps, at_start(s.b.charge, ch), v, sun)
        d = jnp.hypot(xs, ys + 1e-6)
        dp = B.volume(jnp.exp(b.lnp), v.n_he + b.n_air, b.t_gas, v)[1]
        s = s._replace(b=b, dp=dp, target=tgt, t=s.t + 1)
        s = s._replace(wind=self._gps_wind(ws.mean(0), k1))
        service, pump = service_value(d, self.smooth_edge_km).mean(), self.W_PUMP * duty.mean()
        reward = service - pump
        viol = dict(
            burst=(dps > v.dp_max).any() | (dp > v.dp_max),
            battery_empty=(ch <= 0.0).any(),
            zero_pressure=(dps < 0.0).any() | (dp < 0.0),
            altitude_band=((ps < jnp.log(P_LO)) | (ps > jnp.log(P_HI))).any(),
        )
        lost = viol["burst"] | viol["battery_empty"]
        over = s.t >= params.horizon
        info = dict(
            truncated=over & ~lost,
            converged=jnp.bool_(True),
            costs=dict(lost_service=1.0 - service, pump=pump),
            violations=viol,
            lost=lost,
            in_circle=(d < RADIUS_KM).mean(),
            distance_km=d[-1],
            pressure_hpa=jnp.exp(b.lnp) / 100.0,
            superpressure_max_pa=jnp.maximum(dps.max(), dp),
            charge=b.charge / VEH.batt_wh,
            pump_duty=duty.mean(),
            pump_duty_used=used,
            track_km=jnp.stack([xs[-1], ys[-1]]),
        )
        s, o = self._read(s, k2, action)
        return s, o, reward, lost | over, info

    # ---- observation ---------------------------------------------------------------------------------------------
    def readings(self, s, key):
        """Raw instruments and the published forecast at the balloon (obs level "full": the true winds and vehicle instead of the forecast)."""
        now = START_H + STEP_H * s.t
        n = jax.random.normal(key, (6,)) * self.noisy
        q = NOISE
        site = Site(*s.station, s.day, s.tprof)
        full = self.obs_level == "full"
        x, y = s.b.x + q["position_km"] * n[0], s.b.y + q["position_km"] * n[1]
        p = jnp.exp(s.b.lnp) + q["pressure_pa"] * n[2]
        wind = self.truth if full else lambda s, x, y, z, h: self.forecast(s, jnp.stack([x, y, z, h]), now)
        if full or self.real is not None:
            f = lambda r: jax.vmap(lambda tau: jax.vmap(lambda z: wind(s, x + r[0], y + r[1], z, now + tau))(GZ))(A.LEADS)
            m, gx = jax.jvp(f, (jnp.zeros(2),), (jnp.array([100.0, 0.0]),))
            _, gy = jax.jvp(f, (jnp.zeros(2),), (jnp.array([0.0, 100.0]),))
        else:  # the same numbers for a tenth of the work: waves are products of a part in time and a part in height
            m, gx, gy = G.forecast_column(s.field, x, y, jnp.asarray(GZ), now + jnp.asarray(A.LEADS), s.station[1], self.role)
            gx, gy = 100.0 * gx, 100.0 * gy
        o = dict(
            position=jnp.stack([x, y]),
            wind=s.wind,
            pressure=p / 100.0,
            superpressure=s.dp + q["superpressure_pa"] * n[3],
            gas_temperature=s.b.t_gas + q["gas_temperature_k"] * n[4],
            charge=s.b.charge / VEH.batt_wh + q["charge"] * n[5],
            target=action_of(s.target),
            forecast_temperature=s.tprof,
            station=s.station,
            utc_day=s.day,
            utc_hour=now,
            sun_elevation=M.sun_at(site, x, y, now),
            hours_to_sunrise=M.hours_to_sun(site, now),
            column_wind=m,
            column_gradient=jnp.stack([gx, gy], -1),
            column_uncertainty=jnp.full(m.shape[:2], 0.0 if full else 1.0),
        )
        if full:
            o |= dict(vehicle=jnp.concatenate([s.b.n_air[None] / 1000.0, s.veh, s.dT[None]]), vehicle_std=jnp.zeros(6))
        return self._clip(o)

    def _clip(self, o):
        return {k: jnp.clip(o[k], b.low, b.high).astype(jnp.float32) for k, b in self._spaces().items() if k in o}

    def observe(self, state, params, key):
        o = self.readings(state, key)
        return self._merge(o, self.estimator().entries(state.belief)) if self.obs_level == "belief" else o

    def _spaces(self):
        what = {"belief": "reconstructed wind (forecast corrected by the own wind log)", "full": "true wind"}.get(
            self.obs_level, "published forecast of the wind"
        )
        L, Z = len(A.LEADS), len(GZ)
        lead = "leads 0, 3, 6, 12, 24 h; 16 levels evenly spaced in ln p, 48-145 hPa; "
        names = ["ballonet", "ln pump", "ln valve", "ln helium", "ln convection", "temperature offset"]
        units = ["kmol", "1", "1", "1", "1", "K"]
        sp = dict(
            position=Box(-5000.0, 5000.0, (2,), unit="km", names=["east", "north"], description="GPS position relative to the station"),
            wind=Box(
                -120.0, 120.0, (2,), unit="m/s", names=["east", "north"], description="GPS wind at the balloon, mean of the last step"
            ),
            pressure=Box(20.0, 300.0, (), unit="hPa"),
            superpressure=Box(-1000.0, 5000.0, (), unit="Pa"),
            gas_temperature=Box(120.0, 350.0, (), unit="K"),
            charge=Box(-0.1, 1.1, (), unit="1", description="battery charge / capacity"),
            target=Box(-1.5, 1.5, (), unit="1", description="last commanded altitude, in action units"),
            forecast_temperature=Box(150.0, 260.0, (4,), unit="K", names=["50 hPa", "70 hPa", "100 hPa", "150 hPa"]),
            station=Box(-180.0, 180.0, (2,), unit="deg", names=["latitude", "longitude"]),
            utc_day=Box(0.0, 40000.0, (), unit="d", description="days since 1970-01-01"),
            utc_hour=Box(0.0, 60.0, (), unit="h", description="hours since 00 UTC of the first day"),
            sun_elevation=Box(-90.0, 90.0, (), unit="deg"),
            hours_to_sunrise=Box(0.0, 24.0, (), unit="h", description="0 by day"),
            column_wind=Box(
                -150.0, 150.0, (L, Z, 2), unit="m/s", description=what + " above and below the balloon; " + lead + "east, north"
            ),
            column_gradient=Box(
                -100.0,
                100.0,
                (L, Z, 2, 2),
                unit="m/s per 100 km",
                description="its horizontal gradient; " + lead + "wind component; direction",
            ),
            column_uncertainty=Box(
                0.0,
                1.0,
                (L, Z),
                unit="1",
                description="error variance of column_wind / error variance of the forecast (1: no reconstruction)",
            ),
        )
        if self.obs_level in ("belief", "full"):
            sp |= dict(
                vehicle=Box(
                    -100.0,
                    100.0,
                    (6,),
                    unit=units,
                    names=names,
                    description="reconstructed ballonet content and slow parameters (logs of multipliers on the calibrated vehicle)",
                ),
                vehicle_std=Box(0.0, 100.0, (6,), unit=units, names=names, description="their standard deviations"),
            )
        return sp

    def observation_space(self, params):
        return Dict(self._spaces())

    def action_space(self, params):
        return Box(
            -1.0,
            1.0,
            (1,),
            unit="1",
            names=["target altitude"],
            description="+1: 52 hPa (highest), -1: 138 hPa (lowest), linear in ln p; held for 30 min",
        )

    def privileged(self, state, params):
        """Compact hidden truth: ballonet, instance errors, true wind column now and in 6 h."""
        s = state
        now = START_H + STEP_H * s.t
        w = jax.vmap(lambda tau: jax.vmap(lambda z: self.truth(s, s.b.x, s.b.y, z, now + tau))(GZ))(jnp.array([0.0, 6.0]))
        return dict(ballonet_kmol=s.b.n_air / 1000.0, veh=s.veh, dT=s.dT, column=w)

    def log_likelihood(self, obs, state, params):
        """Gaussian log likelihood up to a constant. End-point wind approximates the GPS average over the last step."""
        s = state
        q = NOISE
        w = self.truth(s, s.b.x, s.b.y, s.b.lnp, START_H + STEP_H * s.t)
        z = lambda a, b, sd: -0.5 * jnp.square((a - b) / sd).sum()
        return (
            z(obs["position"], jnp.stack([s.b.x, s.b.y]), q["position_km"])
            + z(obs["wind"], w, q["wind_ms"])
            + z(100.0 * obs["pressure"], jnp.exp(s.b.lnp), q["pressure_pa"])
            + z(obs["superpressure"], s.dp, q["superpressure_pa"])
            + z(obs["gas_temperature"], s.b.t_gas, q["gas_temperature_k"])
            + z(obs["charge"], s.b.charge / VEH.batt_wh, q["charge"])
        )

    # ---- training aid --------------------------------------------------------------------------------------------
    PHI = 10.0  # steps of service that being at the station is worth; chosen, not tuned

    def training_potential(self, state, params=None):
        """Potential for shaping the TRAINING reward: F = gamma Phi(s') - Phi(s), Phi = 0 after a loss of the balloon (Ng, Harada, Russell 1999: the
        optimal policy does not change).  Phi = 10 exp(-distance / 50 km), the distance as the GPS reads it: learners are trained on instruments only.
        Scores never contain F."""
        return self._potential(state.gps)

    def training_potential_obs(self, obs, params=None):
        """The same from an observation: the GPS position is all it needs."""
        return self._potential(obs["position"])

    def _potential(self, x):
        return self.PHI * jnp.exp(-jnp.sqrt(jnp.square(x).sum(-1) + 1.0) / RADIUS_KM)

    # ---- policies and drawing ------------------------------------------------------------------------------------
    def baselines(self):
        """Controllers by name; they read observations only.

        "rule"                 the strongest rule: "go there and stay" on the reconstructed wind. On raw readings it runs the flight computer itself
        "rule_over_cap"        the same with settings from a search larger than the 36 settings allowed for the table
        "rule_forecast_only"   (raw readings) a rule of this form on the published forecast, with settings of its own, also from the larger search
        "station_seeker"       the published rule with tuned parameters, on the wind column as observed
        "twin_mpc"             gradient planner in the twin, on the reconstruction
        "random", "idle"       lower references"""
        blind = self.obs_level.startswith("sensors")  # no reconstruction in the observation
        computer = (lambda p: P.with_estimator(p, self.estimator())) if blind else (lambda p: p)
        seeker = P.station_seeker(trust=blind)
        lvl = "belief" if blind else self.obs_level
        out = dict(
            random=P.random(),
            idle=P.idle(),
            rule=computer(P.stay_plan(lvl)),
            twin_mpc=computer(P.gradient_mpc()),
            station_seeker=seeker,
            rule_over_cap=computer(P.stay_plan(lvl, table=P.STAY_OVER_CAP)),
        )
        return out | (dict(rule_forecast_only=P.stay_plan("sensors", table=P.STAY_OVER_CAP)) if blind else {})

    def render_spec(self, params):
        return {
            "scenario": self.name,
            "dt_s": self.dt_s,
            "geometry": {"type": "station_circle", "radius_km": RADIUS_KM, "levels_hPa": (np.exp(np.asarray(GZ)) / 100).round(2).tolist()},
            "layers": [],
            "variables": {
                "position": {"unit": "km"},
                "pressure": {"unit": "hPa", "range": [50.0, 140.0]},
                "column": {"unit": "m/s", "range": [-30.0, 30.0]},
            },
            "events": [{"type": "lost", "info_key": "lost", "label": "flight lost"}],
            "series": {
                "reward": {"unit": "1"},
                "info/in_circle": {"unit": "1"},
                "info/costs/pump": {"unit": "1"},
                "info/charge": {"unit": "1"},
            },
        }

    def frame(self, state, params):
        s = state
        now = START_H + STEP_H * s.t
        return {
            "position": jnp.stack([s.b.x, s.b.y]),
            "pressure": jnp.exp(s.b.lnp)[None] / 100.0,
            "column": jax.vmap(lambda z: self.truth(s, s.b.x, s.b.y, z, now))(GZ),
        }

    def observed_frame(self, obs, params):
        return {"position": obs["position"], "pressure": jnp.asarray(obs["pressure"])[None], "column": obs["column_wind"][0]}


def make_env(role="plant", obs_level="sensors", **options):
    """The environment as plant or twin; options as in `LoonBalloonEnv`."""
    return LoonBalloonEnv(role=role, obs_level=obs_level, **options)

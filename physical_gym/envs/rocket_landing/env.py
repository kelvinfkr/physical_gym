# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""rocket-landing-v1: guide a returning booster from the end of the entry burn onto a moving deck.

    env = core.make("rocket-landing-v1")            # the plant
    twin = core.make("rocket-landing-twin-v2")      # mechanistic model with registered mismatch, same spaces

One step is 0.1 s (five RK4 substeps); an episode lasts about 70 s, at most 150 s.  The policy sees instruments and flight-computer products only.
Task, physics, validation and limits: docs/envs/rocket_landing.md.
"""
from __future__ import annotations

import functools
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...core import fast
from ...core import spaces as S
from ...core.env import Env
from . import aero, atmosphere
from . import jax_core as jc
from .params import Params, default_params

LIFTOFF_DROP = 18.0           # height of the centre of mass above the deck used to aim the nominal entry point, m
ARM_ALTITUDE = 9000.0         # the flight computer accepts an ignition command below this altitude, m
U_START = 0.78                # throttle held during the start transient
SLEW = math.radians(5.0)      # attitude-command slew limit, rad/s
TILT_MAX = math.radians(15.0)
LEG_HEIGHT, LEG_TIME = 220.0, 2.5
# reward weights: a declared preference, not prices
W_PROP = 1.0                  # per tonne of propellant burnt
W_LOSS = 10.0                 # booster not standing on the deck at the end
W_TD = 1.0                    # per unit of sum log(1 + (x / limit)^2) at touchdown
POS_SCALE = 26.0              # half the deck width, m

MISMATCH = {
    "axial_force": dict(plant="10-point Mach table x cos^2(alpha), +0.55 with legs out", twin="4-point curve 0.90/0.90/1.45/1.50, no alpha or leg term",
                        source="chosen"),
    "normal_force": dict(plant="slender-body term sin(2a)cos(a/2); cross-flow on 4 segments with Mach-dependent finite-length factor",
                         twin="2 sin(a); one lumped cross-flow term, constant factor 0.8", source="chosen; form of the plant after Allen and Perkins, NACA Report 1048"),
    "grid_fins": dict(plant="Mach-dependent slope with a transonic dip, soft saturation at 0.40 rad", twin="constant slope 2.8 /rad, no saturation",
                      source="chosen; trend near Mach 1 after Washington and Miller, AIAA 93-0035"),
    "density": dict(plant="standard atmosphere x (1 + offset), offset ~ N(0.03, 0.03) per episode", twin="standard atmosphere", source="chosen; US Standard Atmosphere 1976"),
    "slosh": dict(plant="LOX and RP-1 first modes, damping ratio 0.05, LOX share varies by 3 %", twin="LOX only, damping ratio 0.08, fixed LOX share",
                  source="chosen; mode after Abramson, NASA SP-106"),
    "imu_lever_arm": dict(plant="accelerometer at station 16 m, away from the centre of mass", twin="accelerometer at the centre of mass", source="chosen"),
    "wind": dict(plant="drifted sounding profile + Dryden-type gusts", twin="sounding profile + mean-reverting walk, 1.5 m/s", source="chosen"),
    "coefficients": dict(plant="ln multipliers: axial N(0.07, 0.08), normal N(-0.06, 0.10), thrust N(-0.012, 0.010); propellant 13100 +- 900 kg",
                         twin="ln multipliers: axial N(0, 0.12), normal N(0, 0.20), thrust N(0, 0.015); propellant 13500 +- 1100 kg",
                         source="chosen before any tuning"),
    "deck_motion": dict(plant="barge heave, roll and pitch in JONSWAP waves", twin="fixed level deck", source="chosen"),
}


class Inst(NamedTuple):
    """One episode instance (hidden except for the balloon sounding)."""
    k_ca: jax.Array
    k_cn: jax.Array
    k_thrust: jax.Array
    drho: jax.Array
    m_prop: jax.Array       # propellant at the start, kg
    f_lox: jax.Array        # LOX share of it
    prof: jax.Array         # true mean wind: 10 m speed, direction, jet speed, direction
    sounding: jax.Array     # the same four numbers as measured by the pre-flight balloon (public)
    hs: jax.Array           # significant wave height, m
    tp: jax.Array           # peak period, s


class RocketParams(NamedTuple):
    """An instance, and whether every reset draws another one."""
    inst: Inst
    redraw: jax.Array       # True: reset draws a new instance each episode; False: `inst` is used


class Sensors(NamedTuple):
    """One sample of the instruments, noise included."""
    acc: jax.Array
    gyro: jax.Array
    att: jax.Array
    gps_pos: jax.Array
    gps_vel: jax.Array
    radar: jax.Array
    radar_ok: jax.Array
    pc: jax.Array
    fins: jax.Array
    gimbal: jax.Array


class Avionics(NamedTuple):
    """Flight-computer memory: built from instruments only."""
    pos: jax.Array          # navigation solution (IMU + GPS)
    vel: jax.Array
    m_prop: jax.Array       # book propellant: nominal load minus flow metered from chamber pressure
    height: jax.Array       # feet above the deck (GPS, blended with radar below 400 m)
    z_cmd: jax.Array        # commanded body axis after the slew limit
    int_att: jax.Array
    lit: jax.Array          # engine commanded on
    cut: jax.Array          # touchdown sensed, engine locked off
    t_ign: jax.Array
    n_ign: jax.Array
    legs: jax.Array
    ask: jax.Array          # ignition request of the last step (used by the smooth twin only)


class RocketState(NamedTuple):
    """Simulator state.  A policy sees `sens` and `av` only, through the observation."""
    y: jax.Array
    t: jax.Array
    ctrl: jc.Ctrl
    gust: jax.Array         # gust (plant) or deviation from the sounding (twin)
    gps_bias: jax.Array
    sea: Any
    inst: Inst
    sens: Sensors
    av: Avionics


def predict_impact(pos, vel, mass, area, h_end=0.0, dt=0.5):
    """Unpowered zero-lift point-mass fall to h_end with the nominal axial-force table, in floats: (x, y)."""
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
    t = 0.0
    while z > h_end and t < 400.0:
        _, _, rho, a = atmosphere.isa(z)
        v = math.sqrt(vx * vx + vy * vy + vz * vz) + 1e-9
        k = 0.5 * rho * v * area * aero.ca_body(v / a) / mass
        g = atmosphere.gravity(z)
        step = dt if z - h_end > -vz * dt or vz >= 0 else max((z - h_end) / max(-vz, 1e-3), 1e-3)
        ax, ay, az = -k * vx, -k * vy, -k * vz - g
        x += vx * step + 0.5 * ax * step * step
        y += vy * step + 0.5 * ay * step * step
        z += vz * step + 0.5 * az * step * step
        vx += ax * step
        vy += ay * step
        vz += az * step
        t += step
        if step < dt:
            break
    return x, y


class RocketLandingEnv(Env):
    """See the module docstring.

    role         "plant" | "twin"
    obs_level    "sensors": instruments and flight-computer products; "sensors_ideal": instruments without noise; "full": adds the
                 simulator state, reference (sees the true state) only.  The reconstructed state: `pg.make(name, obs="belief")`.
    smooth       twin only: the same equations with continuous events, for algorithms that differentiate the model.
                 Contact and ignition are resolved inside a substep, the pass/fail cost becomes
                 W_LOSS * (1 - p_land) with smoothed limits, and cold gas is proportional.  Never used for scoring.
    action_mode  "guidance" (default): attitude offset, throttle, ignition; an inner autopilot drives gimbal, fins and
                 cold gas.  "actuators": engine, throttle, gimbal, four fins and three thruster axes directly.
    """
    obs_levels = ("sensors", "sensors_ideal", "full")
    differentiable = True
    differentiable_note = (
        "step() is differentiable almost everywhere in state and continuous actions while the vehicle is airborne. "
        "It is NOT differentiable through: the ignition request (a threshold), engine cut-off, the on/off cold-gas thrusters, "
        "and ground contact (the contact instant is resolved to 0.02 s and its shift has no derivative, so the terminal "
        "cost is only piecewise smooth). The twin with smooth=True replaces these events by continuous ones. Saturated actuators give zero derivatives.")
    MISMATCH = MISMATCH
    gamma = 0.9995                  # nearly all reward comes at touchdown, after about 680 steps
    reward_scale = 0.1              # for learners
    estimator_has_prior = True      # the estimator holds its prior itself and takes no parameters

    def __init__(self, role: str = "plant", obs_level: str = "sensors", action_mode: str = "guidance", max_ignitions: int = 1, smooth: bool = False,
                 physics: Params | None = None):
        if role not in ("plant", "twin") or obs_level not in self.obs_levels or action_mode not in ("guidance", "actuators"):
            raise ValueError(f"unknown option: {role}, {obs_level}, {action_mode}")
        if smooth and role == "plant":
            raise ValueError("smooth=True exists for the twin only: the plant and its scoring keep the discrete events")
        self.role, self.obs_level, self.action_mode, self.smooth = role, obs_level, action_mode, bool(smooth)
        self.gusts = True               # False: expected wind only, for planners
        self.obs_dtype = jnp.float32
        self.max_ignitions = int(max_ignitions)
        self.p = physics or default_params()
        self.model = jc.PLANT if role == "plant" else jc.TWIN
        self.name = "rocket-landing-v1" if role == "plant" else "rocket-landing-twin-v2"
        scn = self.p.scn
        self.dt_s = scn.dt
        self.max_steps = int(round(scn.t_max / scn.dt))
        g = math.radians(scn.gamma0_deg)
        self._v0 = scn.speed0 * np.array([math.cos(g), 0.0, math.sin(g)])
        x, y = predict_impact(np.array([0.0, 0.0, scn.h0]), self._v0, self.p.veh.m_dry + scn.m_prop0, self.p.veh.area,
                              h_end=self.p.plat.deck_height + LIFTOFF_DROP)
        self._r0 = np.array([-x, -y, scn.h0])

    # ------------------------------------------------------------------------------------ instances
    def nominal_instance(self) -> Inst:
        s = self.p.scn
        mid = lambda r: 0.5 * (r[0] + r[1])
        snd = [mid(s.wind10_range), 0.0, mid(s.jet_range), 0.0]
        if self.role == "plant":
            v = (math.exp(s.mu_ln_ca), math.exp(s.mu_ln_cn), math.exp(s.mu_ln_thrust), s.mu_drho, s.m_prop0 + s.mu_prop)
        else:
            v = (1.0, 1.0, 1.0, 0.0, s.m_prop0)
        f = lambda a: jnp.asarray(a, float)
        o = self.p.veh.of_ratio
        return Inst(*map(f, v), f(o / (1 + o)), f(snd), f(snd), f(mid(s.hs_range)), f(mid(s.tp_range)))

    def default_params(self) -> RocketParams:
        """Every episode draws a new instance from this role's distribution."""
        return RocketParams(self.nominal_instance(), jnp.asarray(True))

    def nominal_params(self) -> RocketParams:
        """Fixed instance at the centre of this role's distribution."""
        return RocketParams(self.nominal_instance(), jnp.asarray(False))

    def sample_params(self, key) -> RocketParams:
        """A fixed instance drawn from this role's distribution."""
        return RocketParams(self.sample_instance(key), jnp.asarray(False))

    def sample_instance(self, key) -> Inst:
        s, veh = self.p.scn, self.p.veh
        k = jax.random.split(key, 4)
        z = jax.random.normal(k[0], (10,), float)
        u = lambda kk, a, b: jax.random.uniform(kk, (), float, a, b)
        ks = jax.random.split(k[1], 6)
        snd = jnp.stack([u(ks[0], *s.wind10_range), u(ks[1], 0.0, 2 * math.pi), u(ks[2], *s.jet_range), u(ks[3], -0.6, 0.6)])
        fl = veh.of_ratio / (1 + veh.of_ratio)
        hs, tp = u(ks[4], *s.hs_range), u(ks[5], *s.tp_range)
        if self.role == "plant":
            prof = jnp.stack([jnp.maximum(snd[0] + s.sd_w10 * z[6], 0.3), snd[1] + s.sd_wdir * z[7],
                              jnp.maximum(snd[2] + s.sd_jet * z[8], 0.0), snd[3] + s.sd_wdir * z[9]])
            return Inst(jnp.exp(s.mu_ln_ca + s.sd_ln_ca * z[0]), jnp.exp(s.mu_ln_cn + s.sd_ln_cn * z[1]),
                        jnp.exp(s.mu_ln_thrust + s.sd_ln_thrust * z[2]), s.mu_drho + s.sd_drho * z[3],
                        s.m_prop0 + s.mu_prop + s.sd_prop * z[4], fl * (1 + s.sd_of * z[5]), prof, snd, hs, tp)
        # same spreads as the prior of the filter
        return Inst(jnp.exp(0.12 * z[0]), jnp.exp(0.20 * z[1]), jnp.exp(0.015 * z[2]), 0.0 * z[3], s.m_prop0 + 1100.0 * z[4],
                    fl + 0.0 * z[5], snd, snd, hs, tp)

    # ------------------------------------------------------------------------------------ spaces
    def action_space(self, params=None) -> S.Box:
        if self.action_mode == "guidance":
            return S.Box(np.array([-TILT_MAX, -TILT_MAX, self.p.veh.throttle_min, -1.0], np.float32),
                         np.array([TILT_MAX, TILT_MAX, 1.0, 1.0], np.float32), (4,), unit=["rad", "rad", "1", "1"],
                         names=["tilt_east", "tilt_north", "throttle", "ignite"],
                         description="body-axis offset from the reference direction (retrograde when fast, vertical when slow), "
                                     "throttle, ignition request (> 0; latched, accepted once below 9 km)")
        v = self.p.veh
        hi = np.array([1.0, 1.0] + [v.gimbal_max] * 2 + [v.fin_max] * 4 + [1.0] * 3, np.float32)
        lo = -hi
        lo[1] = 0.0
        return S.Box(lo, hi, (11,), unit=["1", "1", "rad", "rad"] + ["rad"] * 4 + ["1"] * 3,
                     names=["engine", "throttle", "gimbal_x", "gimbal_y", "fin_0", "fin_1", "fin_2", "fin_3", "gas_x", "gas_y", "gas_roll"],
                     description="engine on while > 0 (ignitions limited); cold-gas axes fire beyond +-0.5")

    def observation_space(self, params=None) -> S.Dict:
        inf = np.inf
        b = lambda lo, hi, n, unit, names=None, **m: S.Box(lo, hi, (n,) if n else (), unit=unit, names=names, meta=m)
        sp = dict(
            time=b(0.0, self.p.scn.t_max + 1.0, 0, "s"),
            nav_pos=b(-inf, inf, 3, "m", ["east", "north", "up"], role="value", source="IMU + GPS filter"),
            nav_vel=b(-inf, inf, 3, "m/s", ["east", "north", "up"], role="value", source="IMU + GPS filter"),
            attitude=b(-1.01, 1.01, 4, "1", ["w", "x", "y", "z"], role="value", source="inertial unit"),
            body_rate=b(-inf, inf, 3, "rad/s", ["x", "y", "z"]),
            specific_force=b(-inf, inf, 3, "m/s2", ["x", "y", "z"], role="value", source="accelerometers"),
            height=b(-inf, inf, 0, "m", source="GPS, blended with the radar altimeter below 400 m"),
            radar=b(-inf, inf, 0, "m", role="value"),
            radar_valid=b(0.0, 1.0, 0, "1", role="valid", of="radar"),
            chamber_pressure=b(-0.5, 2.0, 0, "fraction of full"),
            fin_angle=b(-1.0, 1.0, 4, "rad"),
            gimbal_angle=b(-1.0, 1.0, 2, "rad"),
            propellant_book=b(0.0, 20.0, 0, "t", source="nominal load minus metered flow"),
            engine=b(0.0, 1.0, 0, "1"),
            cold_gas=b(-1.0, 1.0, 3, "1", ["x", "y", "roll"], source="own thruster commands of the last interval"),
            burn_time=b(0.0, self.p.scn.t_max + 1.0, 0, "s"),
            legs=b(0.0, 1.0, 0, "1"),
            attitude_cmd=b(-1.01, 1.01, 3, "1", ["east", "north", "up"]),
            sounding=b(-100.0, 100.0, 4, "m/s", ["surface_east", "surface_north", "jet_east", "jet_north"],
                       source="pre-flight balloon: 10 m wind and 11.5 km jet maximum"),
        )
        if self.obs_level == "full":
            sp["truth"] = b(-inf, inf, 48, "SI", source="simulator state, reference (sees the true state)")
        return S.Dict(sp)

    # ------------------------------------------------------------------------------------ reset and step
    def _wind_mean(self, inst: Inst):
        prof = inst.prof if self.role == "plant" else inst.sounding
        return lambda h: jc.wind_mean(prof, h)

    def _hidden(self, inst):
        return jc.Hidden(inst.k_ca, inst.k_cn, inst.k_thrust, inst.drho)

    def _inst(self, state, params):
        return jax.tree.map(lambda a, b: jnp.where(params.redraw, a, b), state.inst, params.inst)

    def reset(self, key, params):
        scn = self.p.scn
        k = jax.random.split(key, 6)
        inst = jax.tree.map(lambda a, b: jnp.where(params.redraw, a, b), self.sample_instance(k[0]), params.inst)
        ty = inst.k_ca.dtype
        z = jax.random.normal(k[1], (7,), ty)
        pos = jnp.asarray(self._r0, ty) + jnp.stack([scn.sd_pos0 * z[0], scn.sd_pos0 * z[1], 0.0 * z[0]])
        vel = jnp.asarray(self._v0, ty) + scn.sd_vel0 * z[2:5]
        zb = -vel / jnp.linalg.norm(vel)
        att = math.radians(scn.sd_att0_deg) * z[5:7]
        q = jc.quat_from_axis(zb + jnp.stack([att[0], att[1], 0.0 * att[0]]), jax.random.uniform(k[2], (), ty, -0.2, 0.2))
        y = jnp.zeros(jc.NX, ty).at[0:3].set(pos).at[3:6].set(vel).at[6:10].set(q)
        y = y.at[13].set(inst.m_prop * inst.f_lox).at[14].set(inst.m_prop * (1 - inst.f_lox))
        gust = jnp.zeros(2, ty) if self.role == "plant" else jc.WALK_SD * jax.random.normal(k[3], (2,), ty)
        sea = jc.make_sea(self.p.plat, inst.hs, inst.tp, k[4]) if self.model.sea else None
        return self._start(y, gust, sea, inst, k[5])

    def estimator_key(self, key, start: bool):
        """Key of the reconstruction, from the key of a reset (`start`) or of a step. The scored episodes were flown with these draws."""
        return jax.random.fold_in(jax.random.split(key, 6)[5] if start else key, 7)

    def reset_to(self, y, gust, sea, inst: Inst, key):
        """Start an episode from a given physical state."""
        return self._start(y, gust, sea, inst, key)

    def _start(self, y, gust, sea, inst, key):
        ty = y.dtype
        kb, ks = jax.random.split(key)
        bias = self.p.sen.gps_bias * jax.random.normal(kb, (3,), ty) * (self.obs_level != "sensors_ideal")
        ctrl = jc.zero_ctrl(ty)
        t = jnp.zeros((), ty)
        sens, bias = self._measure(y, t, ctrl, gust, bias, sea, inst, ks)
        zero, no = jnp.zeros((), ty), jnp.zeros((), bool)
        av = Avionics(sens.gps_pos, sens.gps_vel, jnp.asarray(self.p.scn.m_prop0, ty), zero, jc.quat_to_mat(sens.att)[:, 2],
                      jnp.zeros(2, ty), no, no, zero, jnp.zeros((), jnp.int32), zero, zero - 1.0)
        av = av._replace(height=self._height(av, sens))
        state = RocketState(y, t, ctrl, gust, bias, sea, inst, sens, av)
        return state, self._obs(state)

    def step(self, state: RocketState, action, key, params):
        k_gust, k_sens = jax.random.split(key)
        veh, plat, scn = self.p.veh, self.p.plat, self.p.scn
        inst = self._inst(state, params)
        ty = state.y.dtype
        a = jnp.asarray(action, ty)
        ctrl, av, viol = self._autopilot(state, a) if self.action_mode == "guidance" else self._direct(state, a)
        z = jax.random.normal(k_gust, (scn.n_sub, 2), ty) if self.gusts else jnp.zeros((scn.n_sub, 2), ty)
        fly = (self.model, veh, plat, self._hidden(inst), inst.prof[0], self._wind_mean(inst), state.sea, state.y, state.gust, state.t, ctrl, scn.dt, z)
        y, gust, t, hit = jc.fly_interval_smooth(*fly, av.t_ign) if self.smooth else jc.fly_interval(*fly)
        sens, bias = self._measure(y, t, ctrl, gust, state.gps_bias, state.sea, inst, k_sens)
        av = self._navigate(av, sens)
        ns = RocketState(y, t, ctrl, gust, bias, state.sea, inst, sens, av)
        # ---- outcome
        mp = jc.mass_properties(veh, jnp.maximum(y[13], 0.0), jnp.maximum(y[14], 0.0), self.model.slosh_rp1)
        td = (jc.assess_smooth if self.smooth else jc.assess)(veh, plat, state.sea, y, dict(m_tot=mp[0], s_r=mp[2], i_t=mp[3]), t, ctrl.legs)
        # running out the clock is a lost vehicle, not a truncation
        out = (y[2] < -5.0) | (t >= scn.t_max - 0.5 * scn.dt)
        done = hit | out
        landed = hit & td["landed"]
        used = (state.y[13] + state.y[14] - y[13] - y[14]) / 1000.0
        above = jnp.where(hit, 0.0, y[2] - plat.deck_height)
        miss = jc.safe_norm(td["pos_err"] ** 2 + above ** 2)
        lim = jc.LIMITS
        grade = sum(jnp.log1p(x ** 2) for x in (td["v_vert"] / lim["v_vert"], td["v_lat"] / lim["v_lat"],
                                               td["tilt_deg"] / lim["tilt_deg"], td["rate_dps"] / lim["rate_dps"], miss / POS_SCALE))
        costs = {"propellant": W_PROP * used, "touchdown": jnp.where(done, W_TD * grade, 0.0),
                 "vehicle_loss": jnp.where(done, W_LOSS * (1.0 - td["p_land"] * hit), 0.0) if self.smooth else jnp.where(done & ~landed, W_LOSS, 0.0)}
        reward = -sum(costs.values())
        at_end = lambda x: jnp.where(done, x, 0.0)
        empty = (y[13] <= 0.0) | (y[14] <= 0.0)
        info = {
            "truncated": jnp.zeros((), bool), "converged": jnp.ones((), bool), "success": landed, "costs": costs,
            "violations": dict(viol, propellant_exhausted=empty,
                               touchdown_vertical_speed=done & (td["v_vert"] > lim["v_vert"]), touchdown_lateral_speed=done & (td["v_lat"] > lim["v_lat"]),
                               touchdown_tilt=done & (td["tilt_deg"] > lim["tilt_deg"]), touchdown_rate=done & (td["rate_dps"] > lim["rate_dps"]),
                               off_deck=done & ~(td["on_deck"] & hit), tip_over=done & td["tip"]),
            "metrics": {"landed": landed, "td_v_vert_m_s": at_end(td["v_vert"]), "td_v_lat_m_s": at_end(td["v_lat"]), "td_tilt_deg": at_end(td["tilt_deg"]),
                        "td_rate_deg_s": at_end(td["rate_dps"]), "td_miss_m": at_end(miss), "propellant_left_t": (y[13] + y[14]) / 1000.0,
                        "ignitions": av.n_ign},
        }
        return ns, self._obs(ns), reward, done, info

    # ------------------------------------------------------------------------------------ instruments
    def _measure(self, y, t, ctrl, gust, bias, sea, inst, key):
        sen, veh, plat = self.p.sen, self.p.veh, self.p.plat
        ty = y.dtype
        w = self._wind_mean(inst)(y[2]) + gust
        _, d = jc.deriv(self.model, veh, self._hidden(inst), y, ctrl, w)
        motion = None if sea is None else jc.barge_motion(sea, t)
        sh, _, _ = jc.surface(plat, sea, motion, y[0], y[1], t)
        rng = y[2] - sh
        pc = d["pc"] / veh.pc_full
        z = jax.random.normal(key, (3 + 3 + 3 + 3 + 3 + 3 + 1 + 1 + 4 + 2,), ty)
        if self.obs_level == "sensors_ideal":
            z = jnp.zeros_like(z)
        ab = math.exp(-self.dt_s / sen.gps_bias_tau)
        bias = ab * bias + sen.gps_bias * math.sqrt(1 - ab * ab) * z[0:3]
        dq = jnp.concatenate([jnp.ones(1, ty), 0.5 * math.radians(sen.att_deg) * z[3:6]])
        att = jc.quat_mul(y[6:10], dq)
        att = att / jnp.linalg.norm(att)
        ok = rng < sen.radar_max
        s = Sensors(acc=d["f_imu"] + sen.acc * z[6:9], gyro=y[10:13] + sen.gyro * z[9:12], att=att,
                    gps_pos=y[0:3] + bias + sen.gps_pos * z[12:15], gps_vel=y[3:6] + sen.gps_vel * z[15:18],
                    radar=jnp.where(ok, rng + (sen.radar_floor + sen.radar_rel * rng) * z[18], 0.0), radar_ok=ok,
                    pc=pc * (1 + sen.pc_rel * z[19]), fins=y[26:30] + math.radians(sen.fin_deg) * z[20:24],
                    gimbal=y[24:26] + math.radians(sen.gimbal_deg) * z[24:26])
        return s, bias

    def _book(self, m_prop):
        veh = self.p.veh
        f = veh.of_ratio / (1.0 + veh.of_ratio)
        return jc.mass_properties(veh, m_prop * f, m_prop * (1 - f), self.model.slosh_rp1)

    def _height(self, av: Avionics, s: Sensors):
        drop = self._book(av.m_prop)[2] - self.p.veh.s_foot
        h = av.pos[2] - drop - self.p.plat.deck_height
        return jnp.where(s.radar_ok & (h < 400.0), 0.5 * h + 0.5 * (s.radar - drop), h)

    def _navigate(self, av: Avionics, s: Sensors) -> Avionics:
        """The flight computer's navigation filter and propellant book."""
        dt, veh = self.dt_s, self.p.veh
        acc = jc.quat_to_mat(s.att) @ s.acc
        acc = acc.at[2].add(-jc.gravity(av.pos[2]))
        pos = av.pos + av.vel * dt + 0.5 * acc * dt * dt
        vel = av.vel + acc * dt
        pos = pos + 0.08 * (s.gps_pos - pos)
        vel = vel + 0.15 * (s.gps_vel - vel)
        av = av._replace(pos=pos, vel=vel, m_prop=jnp.maximum(av.m_prop - s.pc * veh.mdot_full * dt, 0.0))
        return av._replace(height=self._height(av, s))

    # ------------------------------------------------------------------------------------ inner loops
    def _legs_and_cut(self, av: Avionics, lit, cut):
        sink = -av.vel[2]
        cut = cut | (lit & ((av.height < 0.25) | ((sink < 0.2) & (av.height < 4.0))))
        legs = jnp.where(lit & (av.height < LEG_HEIGHT), jnp.minimum(1.0, av.legs + self.dt_s / LEG_TIME), av.legs)
        return legs, cut

    def _autopilot(self, st: RocketState, a):
        """Attitude command to gimbal, fins and cold gas: the inner loop, instruments only."""
        veh, dt = self.p.veh, self.dt_s
        av, s = st.av, st.sens
        ask = (a[3] > 0.0) & (av.pos[2] < ARM_ALTITUDE) & ~av.cut
        if self.max_ignitions <= 0:
            ask = jnp.bool_(False)
        first = ask & ~av.lit
        lit = av.lit | ask
        t_on = st.t
        if self.smooth:       # ignition one interval after the request crossed zero, interpolated between decisions
            up = (av.ask < 0.0) & (a[3] > 0.0)
            t_on = st.t + dt * jnp.where(up, -av.ask / jnp.where(up, a[3] - av.ask, 1.0), 0.0)
        t_ign = jnp.where(first, t_on, av.t_ign)
        legs, cut = self._legs_and_cut(av, lit, av.cut)
        on = lit & ~cut
        thr = jnp.clip(a[2], veh.throttle_min, 1.0)
        thr = jnp.where(st.t - t_ign < veh.t_ignition, jnp.maximum(thr, U_START), thr)
        thr = jnp.where(on, thr, 0.0)
        # ---- commanded axis, slew limited
        base, e1, e2 = reference_frame(av.vel)
        z = base + a[0] * e1 + a[1] * e2
        z = z / jnp.linalg.norm(z)
        d = z - av.z_cmd
        n = jc.safe_norm(jnp.sum(d * d))
        lim = SLEW * dt
        over = n > lim
        z1 = av.z_cmd + d * lim / jnp.where(over, n, 1.0)
        z = jnp.where(over, z1 / jnp.linalg.norm(z1), z)
        # ---- attitude loop in body axes
        _, _, s_r, i_t, i_z, _, _ = self._book(av.m_prop)
        speed = jnp.sqrt(jnp.sum(av.vel ** 2)) + 1e-9
        _, pres, rho, a_snd = jc.isa(jnp.maximum(av.pos[2], 0.0))
        mach, qbar = speed / a_snd, 0.5 * rho * speed * speed
        rot = jc.quat_to_mat(s.att)
        zd = rot.T @ z
        err = jnp.stack([-zd[1], zd[0]])
        wn, zeta = 1.6, 0.8
        int_att = jnp.clip(av.int_att + err * dt, -0.2, 0.2)
        tq = i_t * (wn * wn * err + 0.6 * int_att - 2.0 * zeta * wn * s.gyro[:2])
        tq_roll = i_z * (-1.5 * s.gyro[2])
        eng = (thr > 0.0) & (s.pc > 0.2)
        kf = jnp.maximum(qbar * veh.fin_area * jc.cna_fin(jc.PLANT, mach), 1.0)
        d_f = veh.s_fin - s_r
        w_eng = jax.nn.sigmoid((s.pc - 0.2) / 0.03) * (thr > 0.0) if self.smooth else eng.astype(qbar.dtype)
        share = 1.0 - w_eng * (1.0 - 0.5 * jnp.minimum(qbar / 10.0e3, 1.0))
        f_thr = jnp.maximum(s.pc * veh.f_vac - pres * veh.nozzle_exit_area, 1.0)
        gim = jnp.where(eng | self.smooth, (1.0 - share) / (s_r * f_thr), 0.0) * jnp.stack([-tq[1], tq[0]])
        fy_f, fx_f = -share * tq[0] / d_f, share * tq[1] / d_f
        d_roll = tq_roll / (4.0 * kf * (veh.radius + 0.8))
        vb = rot.T @ av.vel / speed
        fins = jnp.stack([fy_f / (2 * kf) + d_roll + vb[1], -fx_f / (2 * kf) + d_roll - vb[0],
                          -fy_f / (2 * kf) + d_roll - vb[1], fx_f / (2 * kf) + d_roll + vb[0]])
        d_r = veh.s_rcs - s_r
        want = jnp.stack([tq[1] / d_r, -tq[0] / d_r])
        gas = jnp.where((qbar < 3.0e3) & ~eng & (jnp.abs(want) > 0.5 * veh.f_rcs), jnp.sign(want), 0.0)
        roll = jnp.where(jnp.abs(s.gyro[2]) > 0.015, -jnp.sign(s.gyro[2]), 0.0)
        if self.smooth:
            gas = jnp.where((qbar < 3.0e3) & ~eng, jnp.clip(want / veh.f_rcs, -1.0, 1.0), 0.0)
            roll = jnp.clip(-s.gyro[2] / 0.03, -1.0, 1.0)
        ctrl = jc.Ctrl(thr, jnp.clip(gim, -veh.gimbal_max, veh.gimbal_max), jnp.clip(fins, -veh.fin_max, veh.fin_max),
                       jnp.concatenate([gas, roll[None]]), legs)
        av = av._replace(z_cmd=z, int_att=int_att, lit=lit, cut=cut, t_ign=t_ign, n_ign=av.n_ign + first, legs=legs, ask=a[3])
        viol = {"gimbal_limit": jnp.any(jnp.abs(gim) > veh.gimbal_max), "throttle_limit": (a[2] < veh.throttle_min - 1e-6) | (a[2] > 1.0 + 1e-6),
                "ignition_limit": av.n_ign > self.max_ignitions}
        return ctrl, av, viol

    def _direct(self, st: RocketState, a):
        veh, av = self.p.veh, st.av
        want = a[0] > 0.0
        again = want & ~av.lit
        allowed = av.n_ign < self.max_ignitions
        lit = (av.lit & want) | (again & allowed & ~av.cut)
        first = lit & ~av.lit
        legs, cut = self._legs_and_cut(av, lit, av.cut)
        on = lit & ~cut
        thr = jnp.where(on, jnp.clip(a[1], veh.throttle_min, 1.0), 0.0)
        gas = jnp.where(jnp.abs(a[8:11]) > 0.5, jnp.sign(a[8:11]), 0.0)
        ctrl = jc.Ctrl(thr, jnp.clip(a[2:4], -veh.gimbal_max, veh.gimbal_max), jnp.clip(a[4:8], -veh.fin_max, veh.fin_max), gas, legs)
        av = av._replace(lit=lit, cut=cut, t_ign=jnp.where(first, st.t, av.t_ign), n_ign=av.n_ign + first, legs=legs,
                         z_cmd=jc.quat_to_mat(st.sens.att)[:, 2])
        viol = {"gimbal_limit": jnp.any(jnp.abs(a[2:4]) >= veh.gimbal_max), "throttle_limit": on & ((a[1] < veh.throttle_min) | (a[1] > 1.0)),
                "ignition_limit": again & ~allowed & ~av.cut}
        return ctrl, av, viol

    # ------------------------------------------------------------------------------------ training only
    def training_potential(self, obs, params=None):
        """Potential Phi(obs) <= 0 for potential-based shaping, F = gamma Phi(s') - Phi(s) with Phi = 0 after the last step.

        FOR TRAINING ONLY: `step` never adds it, and scores must use the reward of `step`.  It brings the touchdown costs
        forward to the moment they become unavoidable, using instruments alone (one observation; vmap for batches):

            v_ex   = sqrt(max(v^2 - v_c(h)^2, 0)): speed left at the deck if the engine brakes at 95 % from now on, where
                     v_c(h) is the speed from which such a burn just stops at height h (backward integration, twin tables);
                     faded in like d, because the engine cannot be lit above 9 km
            d      = |p + v_lat h / |v_z||: horizontal miss of the straight continuation, faded in between 12 and 8 km
            fuel   = burn along the curve; once lit, also minimum-throttle flow over the time spent above the curve
            Phi    = -(W_TD log(1 + (v_ex/6)^2) + W_LOSS (1 - exp(-v_ex/60)) + W_TD log(1 + (d/26)^2) + W_PROP fuel)

        The terms are those of the reward.  Shaping of this form leaves the optimal policy unchanged when gamma equals
        the learner's discount (Ng, Harada and Russell 1999); the exact form of Phi only affects learning speed."""
        veh, c = self.p.veh, self._brake_curve
        ty = obs["height"].dtype
        cv, ch, ct = (jnp.asarray(x, ty) for x in (c.v, c.h, c.t))
        h, vz = jnp.maximum(obs["height"], 0.0), jnp.minimum(obs["nav_vel"][2], 0.0)
        v2 = jnp.sum(obs["nav_vel"] ** 2)
        v = jnp.sqrt(v2 + 1e-6)
        top = 2.0 * float(c.a[-1]) * jnp.maximum(h - ch[-1], 0.0)               # curve continued with its last deceleration
        v_ex = jnp.sqrt(jnp.maximum(v2 - fast.interp(h, ch, cv) ** 2 - top, 0.0) + 1e-6) * jnp.clip((12000.0 - h) / 4000.0, 0.0, 1.0)
        aim = obs["nav_pos"][:2] + obs["nav_vel"][:2] * h / jnp.maximum(-vz, 20.0)
        near = jnp.clip((12000.0 - h) / 4000.0, 0.0, 1.0)
        spare = jnp.maximum(h - fast.interp(v, cv, ch), 0.0) / jnp.maximum(-vz, 20.0)
        lit = obs["burn_time"] > 0.0
        flow = veh.mdot_full / 1000.0 * (0.95 * fast.interp(v, cv, ct) + jnp.where(lit, veh.throttle_min * spare, 0.0))
        fuel = jnp.minimum(flow, jnp.maximum(obs["propellant_book"], 0.0))
        return -(W_TD * jnp.log1p((v_ex / 6.0) ** 2) + W_LOSS * (1.0 - jnp.exp(-v_ex / 60.0))
                 + W_TD * near * jnp.log1p(jnp.sum(aim ** 2) / POS_SCALE ** 2) + W_PROP * fuel)

    def shaping_reward(self, obs, next_obs, done, gamma):
        """gamma Phi(next_obs) (1 - done) - Phi(obs); `next_obs` is the observation before any automatic reset."""
        return gamma * jnp.where(done, 0.0, self.training_potential(next_obs)) - self.training_potential(obs)

    @functools.cached_property
    def _brake_curve(self):
        from . import policies
        with jax.core.eval_context():            # constants, also when first asked for inside jit; ensure_compile_time_eval cannot run a scan in JAX 0.5.0
            est = policies.rule_init().est
            # own constants: tuning a rule must not move the potential.  Those of rule_twin, selected on the twin only; 95 % throttle is chosen
            g = policies.RuleGains(u_ref=0.95, v_soft=20.9, a_soft=4.77, v_td=1.07)
            c = policies.braking_curve(self.p.veh, g, est, jnp.asarray(self.p.veh.m_dry + 6000.0), jc.TWIN)
            return jax.tree.map(np.asarray, c)

    # ------------------------------------------------------------------------------------ observation
    def estimator(self, params=None, *, members: int = 64):
        """State reconstruction from the instruments with the twin's equations (estimator.py); the same for both roles."""
        from . import estimator
        if params is not None:
            raise ValueError("the estimator holds its own prior and takes no parameters")
        return estimator.BoosterFilter(self.p, estimator.FilterConfig(members=int(members)))

    def belief_truth(self, state, params=None):
        """True values of `estimator().fields`.  Offline scoring only.  The multipliers contain the density error, which the filter cannot separate from them."""
        i, y = state.inst, state.y
        w = self._wind_mean(i)(y[2]) + state.gust
        return jnp.concatenate([jnp.stack([(y[13] + y[14]) / 1000, jnp.log(i.k_ca * (1 + i.drho)), jnp.log(i.k_cn * (1 + i.drho)), jnp.log(i.k_thrust), w[0], w[1]]), y[15:19], y[:6]])

    def _obs(self, st: RocketState):
        o = self._instruments(st)
        if self.obs_level == "full":
            o["truth"] = self._truth(st).astype(jnp.float32)
        return o

    def _instruments(self, st: RocketState):
        s, av, snd = st.sens, st.av, st.inst.sounding
        f = lambda x: jnp.asarray(x, self.obs_dtype)
        o = dict(time=st.t, nav_pos=av.pos, nav_vel=av.vel, attitude=s.att, body_rate=s.gyro, specific_force=s.acc, height=av.height,
                 radar=s.radar, radar_valid=s.radar_ok, chamber_pressure=s.pc, fin_angle=s.fins, gimbal_angle=s.gimbal,
                 propellant_book=av.m_prop / 1000.0, engine=av.lit & ~av.cut, cold_gas=st.ctrl.rcs, burn_time=jnp.where(av.lit, st.t - av.t_ign, 0.0), legs=av.legs,
                 attitude_cmd=av.z_cmd,
                 sounding=jnp.stack([snd[0] * jnp.cos(snd[1]), snd[0] * jnp.sin(snd[1]), snd[2] * jnp.cos(snd[3]), snd[2] * jnp.sin(snd[3])]))
        return jax.tree.map(f, o)

    def _truth(self, st):
        i = st.inst
        m = jnp.zeros(6, st.y.dtype) if st.sea is None else jc.barge_motion(st.sea, st.t)
        w = self._wind_mean(i)(st.y[2]) + st.gust
        return jnp.concatenate([st.y, w, st.gust, jnp.stack([i.k_ca, i.k_cn, i.k_thrust, i.drho]), i.prof, m])

    def observe(self, state, params, key):
        """Read-out of the stored instrument sample (noise is drawn once per step, inside `step`)."""
        return self._obs(state)

    def privileged(self, state, params):
        return self._truth(state)

    def baselines(self) -> dict:
        """Controllers by name (policies.py)."""
        from . import policies
        return policies.baselines(self)


def reference_frame(vel):
    """Reference body axis (retrograde above 60 m/s, vertical below 30 m/s) and two unit vectors across it."""
    speed = jnp.sqrt(jnp.sum(vel ** 2)) + 1e-9
    w = jnp.clip((speed - 30.0) / 30.0, 0.0, 1.0)
    base = -w * vel / speed + (1.0 - w) * jnp.array([0.0, 0.0, 1.0], vel.dtype)
    base = base / (jnp.sqrt(jnp.sum(base ** 2)) + 1e-9)
    e1 = jnp.array([1.0, 0.0, 0.0], vel.dtype) - base[0] * base
    e1 = e1 / (jnp.sqrt(jnp.sum(e1 ** 2)) + 1e-9)
    return base, e1, jnp.cross(base, e1)


def make_env(role: str = "plant", obs_level: str = "sensors", **kw) -> RocketLandingEnv:
    """Factory used by the registry."""
    return RocketLandingEnv(role=role, obs_level=obs_level, **kw)

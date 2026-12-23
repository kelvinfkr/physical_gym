# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Dynamics of the booster, wind, sea state and touchdown assessment as pure functions.

`PLANT` is the vehicle a policy is scored on, `TWIN` the mechanistic model an agent may use: the same rigid-body and engine
equations, with the parts listed in `env.MISMATCH` replaced.

Everything is written for ONE vehicle; batch with `jax.vmap`.  Arrays follow the dtype of their inputs.  SI units.
State vector (30): position east, north, up (0:3); velocity (3:6); attitude quaternion w, x, y, z, body to world (6:10); body rates (10:13);
mass of oxygen and kerosene (13, 14); displacement (2) and rate (2) of the oxygen slosh mass (15:19), of the kerosene one (19:23);
throttle (23); gimbal angles (24:26); fin angles (26:30).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...core import fast

from . import aero, atmosphere
from .params import G0, R_EARTH, Platform, Vehicle

NX = 30
XI1 = 1.8411837813406593        # first zero of the derivative of the Bessel function J1
_FIN_AZ = np.array([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi])
_FIN_C, _FIN_S = np.array([math.cos(a) for a in _FIN_AZ]), np.array([math.sin(a) for a in _FIN_AZ])
FOOT_AZ = np.radians([45.0, 135.0, 225.0, 315.0])


@dataclass(frozen=True)
class Model:
    """Static description of which equations are used (hashable; a compile-time constant)."""
    name: str
    ca_mach: tuple = aero._M_CA          # axial-force curve
    ca_value: tuple = aero._CA
    ca_legs: float = aero.DCA_LEGS       # axial-force increment with the legs out
    ca_cos2: bool = True                 # axial force scales with cos^2 of the angle of attack
    potential: str = "slender"           # "slender": sin(2a)cos(a/2); "linear": 2 sin(a)
    n_cross: int = 4                     # body segments of the viscous cross-flow term
    eta_cross: float | None = None       # None: Mach-dependent finite-length factor; else a constant
    fin_mach: tuple = aero._M_FIN        # grid-fin normal-force slope, per rad
    fin_slope: tuple = aero._CNA_FIN
    fin_sat: bool = True                 # soft saturation of the lattice force
    slosh_rp1: bool = True
    slosh_zeta: float = Vehicle.slosh_zeta
    imu_lever: bool = True               # accelerometer displaced from the centre of mass
    wind: str = "dryden"                 # "dryden" gusts | "walk": mean-reverting walk around the sounding
    sea: bool = True                     # False: the deck is taken as fixed and level


PLANT = Model("plant")
TWIN = Model("twin", ca_mach=(0.0, 0.8, 1.3, 6.0), ca_value=(0.90, 0.90, 1.45, 1.50), ca_legs=0.0, ca_cos2=False,
             potential="linear", n_cross=1, eta_cross=0.8, fin_mach=(0.0, 5.0), fin_slope=(2.8, 2.8), fin_sat=False,
             slosh_rp1=False, slosh_zeta=0.08, imu_lever=False, wind="walk", sea=False)


class Hidden(NamedTuple):
    """Per-episode multipliers of the nominal coefficients."""
    k_ca: jax.Array
    k_cn: jax.Array
    k_thrust: jax.Array
    drho: jax.Array


class Ctrl(NamedTuple):
    """Commands held over one decision interval."""
    throttle: jax.Array    # 0 = engine off, otherwise clipped to [throttle_min, 1]
    gimbal: jax.Array      # (2,) rad
    fins: jax.Array        # (4,) rad
    rcs: jax.Array         # (3,) lateral x, lateral y, roll, each in {-1, 0, 1}
    legs: jax.Array        # 0 stowed .. 1 deployed


def zero_ctrl(dtype=jnp.float32) -> Ctrl:
    """Everything off."""
    z = lambda *s: jnp.zeros(s, dtype)
    return Ctrl(z(), z(2), z(4), z(3), z())


# ---------------------------------------------------------------------------------------------- small helpers
def safe_norm(sq, floor=0.0):
    """sqrt of a non-negative sum of squares with a zero (not NaN) derivative at the origin."""
    ok = sq > floor
    return jnp.where(ok, jnp.sqrt(jnp.where(ok, sq, 1.0)), 0.0)


def quat_to_mat(q):
    """Rotation matrix, body to world."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return jnp.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_mul(a, b):
    """Quaternion product."""
    aw, ax, ay, az = a[0], a[1], a[2], a[3]
    bw, bx, by, bz = b[0], b[1], b[2], b[3]
    return jnp.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                      aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def quat_from_axis(z_axis, roll):
    """Quaternion whose body z axis points along z_axis (not straight down), then roll about it."""
    z = z_axis / jnp.linalg.norm(z_axis)
    n = safe_norm(z[0] ** 2 + z[1] ** 2, 1e-24)
    ang = jnp.arctan2(n, z[2])
    s = jnp.where(n > 0, jnp.sin(ang / 2) / jnp.where(n > 0, n, 1.0), 0.0)
    q = jnp.stack([jnp.cos(ang / 2), -z[1] * s, z[0] * s, jnp.zeros_like(n)])
    return quat_mul(q, jnp.stack([jnp.cos(roll / 2), 0.0 * roll, 0.0 * roll, jnp.sin(roll / 2)]))


# ---------------------------------------------------------------------------------------------- atmosphere
_HB, _LB = np.array(atmosphere._HB), np.array(atmosphere._LB)
_TB, _PB = np.array(atmosphere._TB), np.array(atmosphere._PB)
_LSAFE = np.where(_LB == 0.0, 1.0, _LB)
_EXPO = np.where(_LB == 0.0, 0.0, G0 / (atmosphere.R_AIR * _LSAFE))


def isa(h_geometric):
    """(temperature K, pressure Pa, density kg/m3, speed of sound m/s) of the 1976 standard atmosphere."""
    ty = jnp.result_type(h_geometric)
    c = lambda a: jnp.asarray(a, ty)
    h = jnp.clip(h_geometric, -2000.0, 85999.0)
    hp = R_EARTH * h / (R_EARTH + h)
    i = jnp.sum(hp >= c(_HB[1:7]))
    dh, lapse, tb = hp - c(_HB)[i], c(_LB)[i], c(_TB)[i]
    t = tb + lapse * dh
    fac = jnp.where(lapse == 0.0, jnp.exp(-G0 * dh / (atmosphere.R_AIR * tb)), (tb / t) ** c(_EXPO)[i])
    p = c(_PB)[i] * fac
    return t, p, p / (atmosphere.R_AIR * t), jnp.sqrt(atmosphere.GAMMA * atmosphere.R_AIR * t)


def gravity(h):
    """Inverse-square gravity."""
    return G0 * (R_EARTH / (R_EARTH + h)) ** 2


def _table(x, xs, ys):
    ty = jnp.result_type(x)
    return fast.interp(x, jnp.asarray(xs, ty), jnp.asarray(ys, ty))


def ca_body(model: Model, mach, legs=0.0):
    """Axial-force coefficient."""
    return _table(mach, model.ca_mach, model.ca_value) + model.ca_legs * legs


def cna_fin(model: Model, mach):
    """Normal-force slope of one grid fin, per rad."""
    return _table(mach, model.fin_mach, model.fin_slope)


def eta_crossflow(model: Model, mach):
    """Finite-length factor of the cross-flow term."""
    if model.eta_cross is not None:
        return jnp.full_like(mach, model.eta_cross)
    return jnp.clip(aero.ETA_SUB + (1.0 - aero.ETA_SUB) * (mach - 0.8) / 0.4, aero.ETA_SUB, 1.0)


# ---------------------------------------------------------------------------------------------- mass properties
def slosh_analog(mass, rho, radius):
    """First lateral slosh mode in an upright cylinder, linear potential theory (Abramson, ed., NASA SP-106, 1966).

    Returns (fill height h, slosh mass m_s, omega^2 per unit axial acceleration, height of m_s above the tank bottom, wall wave height per unit displacement):
        omega^2 / a = (xi / R) tanh(xi h / R),   m_s / m = 2 R tanh(xi h / R) / (xi (xi^2 - 1) h),   xi = 1.8412"""
    xi = XI1
    h = jnp.maximum(mass, 0.0) / (rho * math.pi * radius * radius)
    empty = h < 1e-4
    hh = jnp.where(empty, 1.0, h)
    th = jnp.tanh(xi * hh / radius)
    frac = jnp.minimum(1.0, 2.0 * radius * th / (xi * (xi * xi - 1.0) * hh))
    hs = hh / 2.0 + (hh / 2.0 - (2.0 * radius / xi) * jnp.tanh(xi * hh / (2.0 * radius)))
    hs = jnp.minimum(jnp.maximum(hs, 0.0), hh)
    return (h, jnp.where(empty, 0.0, frac * mass), jnp.where(empty, xi / radius * 1e-4, xi * th / radius),
            jnp.where(empty, 0.0, hs), jnp.where(empty, 0.0, 2.0 * xi * th / (xi * xi - 1.0)))


def mass_properties(veh: Vehicle, m_lox, m_rp1, slosh_rp1: bool = True):
    """(m_total, m_rigid, s_rigid, i_t, i_z, lox, rp1) with lox/rp1 = (h, m_s, w2_per_a, s_slosh, eta_ratio)."""
    r = veh.radius
    hl, msl, w2l, hsl, etl = slosh_analog(m_lox, veh.rho_lox, r)
    hr, msr, w2r, hsr, etr = slosh_analog(m_rp1, veh.rho_rp1, r)
    if not slosh_rp1:
        msr = 0.0 * msr
    parts = [(veh.m_engine_bay, veh.s_engine_bay, 0.25 * veh.m_engine_bay * r * r, 0.5 * veh.m_engine_bay * r * r),
             (veh.m_shell, 0.5 * (veh.s_shell0 + veh.s_shell1),
              veh.m_shell * (0.5 * r * r + (veh.s_shell1 - veh.s_shell0) ** 2 / 12.0), veh.m_shell * r * r),
             (veh.m_top, veh.s_top, 0.5 * veh.m_top * r * r, veh.m_top * r * r)]
    for m, ms, h, hs, sb in ((m_lox, msl, hl, hsl, veh.s_lox_bottom), (m_rp1, msr, hr, hsr, veh.s_rp1_bottom)):
        m0 = m - ms
        some = m0 > 1e-6
        m0s = jnp.where(some, m0, 1.0)
        h0 = jnp.minimum(jnp.maximum((m * h / 2.0 - ms * hs) / m0s, 0.0), h)
        m0w = jnp.where(some, m0, 0.0)
        parts.append((m0w, sb + h0, m0w * (0.25 * r * r + h * h / 12.0), 0.5 * m0w * r * r))
    m_r = sum(p[0] for p in parts)
    s_r = sum(p[0] * p[1] for p in parts) / m_r
    i_t = sum(p[2] + p[0] * (p[1] - s_r) ** 2 for p in parts)
    i_z = sum(p[3] for p in parts)
    return (m_r + msl + msr, m_r, s_r, i_t, i_z,
            (hl, msl, w2l, veh.s_lox_bottom + hsl, etl), (hr, msr, w2r, veh.s_rp1_bottom + hsr, etr))


# ---------------------------------------------------------------------------------------------- equations of motion
def deriv(model: Model, veh: Vehicle, hid: Hidden, y, u: Ctrl, wind):
    """Time derivative of the 30-vector and a dict of by-products (forces, flow state, geometry)."""
    q = y[6:10]
    qn = jnp.sqrt(jnp.sum(q * q))
    rot = quat_to_mat(q / qn)
    om = y[10:13]
    m_lox, m_rp1 = jnp.maximum(y[13], 0.0), jnp.maximum(y[14], 0.0)
    m_tot, m_r, s_r, i_t, i_z, lox, rp1 = mass_properties(veh, m_lox, m_rp1, model.slosh_rp1)
    h = y[2]
    temp, pres, rho, a_snd = isa(h)
    rho = rho * (1.0 + hid.drho)
    # ---- thrust: throttled vacuum thrust minus the back-pressure loss
    thr = y[23]
    burning = thr > 0.02
    f_thr = jnp.where(burning, jnp.maximum(hid.k_thrust * thr * veh.f_vac - pres * veh.nozzle_exit_area, 0.0), 0.0)
    gx, gy = y[24], y[25]
    gn = jnp.sqrt(1.0 + gx * gx + gy * gy)
    fx, fy, fz = f_thr * gx / gn, f_thr * gy / gn, f_thr / gn
    tx, ty, tz = s_r * fy, -s_r * fx, jnp.zeros_like(fx)
    mdot = jnp.where(burning, thr * veh.mdot_full, 0.0)
    # ---- aerodynamics in body axes, relative to the wind
    va = rot.T @ (y[3:6] - jnp.stack([wind[0], wind[1], jnp.zeros_like(wind[0])]))
    speed = jnp.sqrt(jnp.sum(va * va) + 1e-300 if y.dtype == jnp.float64 else jnp.sum(va * va) + 1e-30)
    flow = speed > 0.05
    mach = speed / a_snd
    qbar = 0.5 * rho * speed * speed
    ulat = safe_norm(va[0] ** 2 + va[1] ** 2, 1e-18)
    side = ulat > 0.0
    us = jnp.where(side, ulat, 1.0)
    ex, ey = jnp.where(side, va[0] / us, 0.0), jnp.where(side, va[1] / us, 0.0)
    alpha = jnp.arctan2(us, jnp.abs(va[2])) * side
    qa = jnp.where(flow, qbar * veh.area, 0.0)
    fa = qa * hid.k_ca * ca_body(model, mach, u.legs)
    if model.ca_cos2:
        fa = fa * jnp.cos(alpha) ** 2
    fz = fz - jnp.where(va[2] >= 0, fa, -fa)
    # potential normal force at the leading end
    if model.potential == "slender":
        fp = qa * hid.k_cn * jnp.sin(2.0 * alpha) * jnp.cos(alpha / 2.0)
    else:
        fp = qa * hid.k_cn * 2.0 * jnp.sin(alpha)
    d = jnp.where(va[2] < 0, 2.0, veh.length - 2.0) - s_r
    fx, fy = fx - fp * ex, fy - fp * ey
    tx, ty = tx + d * fp * ey, ty - d * fp * ex
    # viscous cross-flow with the local lateral velocity of each segment
    seg = veh.length / model.n_cross
    kcf = jnp.where(flow, 0.5 * rho * eta_crossflow(model, mach) * aero.CDC * hid.k_cn * veh.diameter * seg, 0.0)
    for i in range(model.n_cross):
        d = (i + 0.5) * seg - s_r
        ux, uy = va[0] + om[1] * d, va[1] - om[0] * d
        un = safe_norm(ux * ux + uy * uy)
        cx, cy = -kcf * un * ux, -kcf * un * uy
        fx, fy, tx, ty = fx + cx, fy + cy, tx - d * cy, ty + d * cx
    # four grid fins, hinge axes radial
    d = veh.s_fin - s_r
    rf = veh.radius + 0.8
    kf = jnp.where(flow, qbar * veh.fin_area * hid.k_cn * cna_fin(model, mach), 0.0)
    sat = aero.FIN_SAT
    for i in range(4):
        c, s = float(_FIN_C[i]), float(_FIN_S[i])
        px, py = rf * c, rf * s
        ux = va[0] + om[1] * d - om[2] * py
        uy = va[1] - om[0] * d + om[2] * px
        ur, ut = (ux * c + uy * s) / speed, (-ux * s + uy * c) / speed
        ar, at = ur, y[26 + i] - ut
        if model.fin_sat:
            ar, at = sat * jnp.tanh(ar / sat), sat * jnp.tanh(at / sat)
        fr, ft = -kf * ar, kf * at
        cx, cy = fr * c - ft * s, fr * s + ft * c
        fx, fy = fx + cx, fy + cy
        tx, ty, tz = tx - d * cy, ty + d * cx, tz + px * cy - py * cx
    # ---- cold-gas thrusters
    d = veh.s_rcs - s_r
    rx, ry = u.rcs[0] * veh.f_rcs, u.rcs[1] * veh.f_rcs
    fx, fy, tx, ty, tz = fx + rx, fy + ry, tx - d * ry, ty + d * rx, tz + u.rcs[2] * veh.tq_rcs_roll
    # ---- slosh springs act on the rigid part
    a_ax = jnp.maximum(fz / m_tot, 0.3)
    springs = []
    for (_, ms, w2a, ss, _), i0, on in ((lox, 15, True), (rp1, 19, model.slosh_rp1)):
        act = (ms > 1.0) if on else jnp.zeros((), bool)
        w2 = a_ax * w2a
        cd = 2.0 * model.slosh_zeta * jnp.sqrt(w2)
        ax_s = jnp.where(act, w2 * y[i0] + cd * y[i0 + 2], 0.0)
        ay_s = jnp.where(act, w2 * y[i0 + 1] + cd * y[i0 + 3], 0.0)
        ds = ss - s_r
        fx, fy = fx + ms * ax_s, fy + ms * ay_s
        tx, ty = tx - ds * ms * ay_s, ty + ds * ms * ax_s
        springs.append((act, ax_s, ay_s, ds))
    # ---- rigid body
    f_spec = jnp.stack([fx / m_r, fy / m_r, fz / m_tot])
    acc = rot @ f_spec
    acc = acc.at[2].add(-gravity(h))
    lx, ly, lz = i_t * om[0], i_t * om[1], i_z * om[2]
    omd = jnp.stack([(tx - (om[1] * lz - om[2] * ly)) / i_t, (ty - (om[2] * lx - om[0] * lz)) / i_t,
                     (tz - (om[0] * ly - om[1] * lx)) / i_z])
    qq = q / qn
    qd = 0.5 * jnp.stack([-qq[1] * om[0] - qq[2] * om[1] - qq[3] * om[2], qq[0] * om[0] + qq[2] * om[2] - qq[3] * om[1],
                          qq[0] * om[1] - qq[1] * om[2] + qq[3] * om[0], qq[0] * om[2] + qq[1] * om[1] - qq[2] * om[0]])
    f_lox = veh.of_ratio / (1.0 + veh.of_ratio)
    wet = (m_lox > 0.0) & (m_rp1 > 0.0)
    md = jnp.where(wet, mdot, 0.0)
    sl = []
    for (act, ax_s, ay_s, ds), i0 in zip(springs, (15, 19)):
        v = jnp.stack([y[i0 + 2], y[i0 + 3], -ax_s - f_spec[0] - omd[1] * ds, -ay_s - f_spec[1] + omd[0] * ds])
        sl.append(jnp.where(act, v, 0.0))
    # ---- actuators
    cmd = jnp.clip(u.throttle, veh.throttle_min, 1.0)
    thr_d = jnp.where((u.throttle > 0.0) & wet, (cmd - thr) / veh.tau_throttle, -thr / 0.1)
    gim_d = jnp.clip((jnp.clip(u.gimbal, -veh.gimbal_max, veh.gimbal_max) - y[24:26]) / veh.tau_gimbal,
                     -veh.gimbal_rate, veh.gimbal_rate)
    fin_d = jnp.clip((jnp.clip(u.fins, -veh.fin_max, veh.fin_max) - y[26:30]) / veh.tau_fin,
                     -veh.fin_rate, veh.fin_rate)
    dy = jnp.concatenate([y[3:6], acc, qd, omd, jnp.stack([-md * f_lox, -md * (1.0 - f_lox)]), sl[0], sl[1],
                          thr_d[None], gim_d, fin_d])
    if model.imu_lever:
        di = veh.s_imu - s_r
        f_imu = f_spec + jnp.stack([omd[1] * di + om[0] * om[2] * di, -omd[0] * di + om[1] * om[2] * di,
                                    -(om[0] ** 2 + om[1] ** 2) * di])
    else:
        f_imu = f_spec
    diag = dict(f_spec=f_spec, f_imu=f_imu, qbar=qbar, mach=mach, alpha=alpha, rho=rho, thrust=f_thr, m_tot=m_tot,
                s_r=s_r, i_t=i_t, pc=thr * veh.pc_full, h_lox=lox[0], eta_ratio_lox=lox[4])
    return dy, diag


def rk4_step(model, veh, hid, y, u: Ctrl, wind, dt):
    """One RK4 substep with wind and commands frozen; the quaternion is normalised, masses and throttle stay non-negative."""
    f = lambda yy: deriv(model, veh, hid, yy, u, wind)[0]
    k1 = f(y)
    k2 = f(y + 0.5 * dt * k1)
    k3 = f(y + 0.5 * dt * k2)
    k4 = f(y + dt * k3)
    yn = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    q = yn[6:10]
    yn = yn.at[6:10].set(q / jnp.sqrt(jnp.sum(q * q)))
    return yn.at[jnp.array([13, 14, 23])].max(0.0)


# ---------------------------------------------------------------------------------------------- wind
def wind_mean(prof, h):
    """Mean wind (east, north) at height h.  prof = (10 m speed, its direction, jet speed, jet direction)."""
    w10, d10, jet, dj = prof[0], prof[1], prof[2], prof[3]
    h = jnp.maximum(h, 2.0)
    surf = w10 * (jnp.minimum(h, 500.0) / 10.0) ** (1.0 / 7.0) * jnp.exp(-jnp.maximum(h - 1500.0, 0.0) / 6000.0)
    j = jet * jnp.exp(-0.5 * ((h - 11500.0) / 3500.0) ** 2)
    return jnp.stack([jnp.cos(d10) * surf + jnp.cos(dj) * j, jnp.sin(d10) * surf + jnp.sin(dj) * j])


def gust_scales(w10, h):
    """(standard deviation, length scale) of the gusts."""
    hh = jnp.clip(h, 3.0, 300.0)
    base = 0.177 + 0.000823 * hh / 0.3048
    sig_low, l_low = 0.1 * w10 * 1.25 / base ** 0.4, hh / base ** 1.2
    sig_high = jnp.where(h < 20000.0, jnp.maximum(0.6, sig_low * jnp.exp(-(h - 300.0) / 4000.0)), 0.6)
    low = h <= 300.0
    return jnp.where(low, sig_low, sig_high), jnp.where(low, jnp.maximum(l_low, 30.0), 533.0)


def gust_step(gust, w10, h, airspeed, dt, z):
    """First-order Gauss-Markov gust update with standard-normal draw z (2,)."""
    sigma, length = gust_scales(w10, h)
    a = jnp.exp(-jnp.maximum(airspeed, 5.0) * dt / length)
    return a * gust + sigma * jnp.sqrt(1.0 - a * a) * z


WALK_SD, WALK_L, WALK_T = 1.5, 2000.0, 20.0     # m/s, m, s; chosen


def walk_step(dev, dh, dt, z):
    """The twin's wind deviation from the sounding: a mean-reverting walk in height and time.

    Its spread stays at WALK_SD, the initial wind uncertainty of the filter."""
    a = jnp.exp(-(jnp.abs(dh) / WALK_L + dt / WALK_T))
    return a * dev + WALK_SD * jnp.sqrt(1.0 - a * a) * z


# ---------------------------------------------------------------------------------------------- sea state and deck
class Sea(NamedTuple):
    """Harmonic components of the waves and of the barge response (each [n_wave])."""
    w: jax.Array
    amp: jax.Array
    phase: jax.Array
    heave: jax.Array      # [2, n] real and imaginary part of amplitude x response
    roll: jax.Array
    pitch: jax.Array


def _cmul(a, b):
    return jnp.stack([a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]])


def _sdof(w, tn, zeta):
    r = w * tn / (2.0 * math.pi)
    re, im = 1.0 - r * r, 2.0 * zeta * r
    den = re * re + im * im
    return jnp.stack([re / den, -im / den])


def sea_from_components(plat: Platform, w, amp, phase) -> Sea:
    """Wave components plus the heave, roll and pitch response of the barge."""
    k = w ** 2 / G0
    sinc_b = jnp.sinc(k * plat.width / (2.0 * math.pi))
    sinc_l = jnp.sinc(k * plat.length / (4.0 * math.pi))
    he = _sdof(w, plat.t_heave, plat.zeta_heave) * sinc_b * amp
    ro = _sdof(w, plat.t_roll, plat.zeta_roll) * k * sinc_b * amp
    pi = 0.25 * _sdof(w, plat.t_pitch, plat.zeta_pitch) * k * sinc_l * amp
    # waves travel along -y, so the slope d/dy of exp(i (w t + k y)) leads the elevation by 90 deg: multiply roll and pitch by i
    return Sea(w, amp, phase, he, jnp.stack([-ro[1], ro[0]]), jnp.stack([-pi[1], pi[0]]))


def make_sea(plat: Platform, hs, tp, key) -> Sea:
    """JONSWAP components with random frequency offsets and phases (variance rescaled so that 4 sqrt(m0) = Hs)."""
    k1, k2 = jax.random.split(key)
    ty = jnp.result_type(hs)
    wp = 2.0 * math.pi / tp
    edges = jnp.linspace(0.45, 3.2, plat.n_wave + 1, dtype=ty) * wp
    dw = jnp.diff(edges)
    w = 0.5 * (edges[1:] + edges[:-1]) + jax.random.uniform(k1, (plat.n_wave,), ty, -0.3, 0.3) * dw
    sig = jnp.where(w <= wp, 0.07, 0.09)
    r = jnp.exp(-((w - wp) ** 2) / (2.0 * sig ** 2 * wp ** 2))
    x = w / wp
    amp = jnp.sqrt(x ** -5.0 * jnp.exp(-1.25 * x ** -4.0) * plat.gamma ** r * dw)
    amp = amp * (hs / 4.0) / jnp.sqrt(0.5 * jnp.sum(amp ** 2))
    phase = jax.random.uniform(k2, (plat.n_wave,), ty, 0.0, 2.0 * math.pi)
    return sea_from_components(plat, w, amp, phase)


def barge_motion(sea: Sea, t):
    """(heave, rate, roll, rate, pitch, rate) of the barge at time t."""
    a = sea.w * t + sea.phase
    c, s = jnp.cos(a), jnp.sin(a)
    out = []
    for hh in (sea.heave, sea.roll, sea.pitch):
        out.append(jnp.sum(hh[0] * c - hh[1] * s))
        out.append(jnp.sum(-sea.w * (hh[0] * s + hh[1] * c)))
    return jnp.stack(out)


def surface(plat: Platform, sea: Sea | None, motion, x, y, t):
    """(height, vertical velocity, over deck) of whatever is under (x, y): the deck or the sea."""
    on = (jnp.abs(x) <= plat.length / 2) & (jnp.abs(y) <= plat.width / 2)
    if sea is None:
        return jnp.where(on, plat.deck_height, 0.0 * x), 0.0 * x, on
    z, zd, ro, rod, pi, pid = motion
    hd = plat.deck_height + z + y * jnp.tan(ro) - x * jnp.tan(pi)
    ky = sea.w ** 2 / G0 * y
    wave = jnp.sum(sea.amp * jnp.cos((sea.w * t + ky) + sea.phase))
    return jnp.where(on, hd, wave), jnp.where(on, zd + y * rod - x * pid, 0.0), on


# ---------------------------------------------------------------------------------------------- touchdown
def foot_positions(veh: Vehicle, y, s_r):
    """World positions of the four feet, [4, 3]."""
    rot = quat_to_mat(y[6:10])
    b = jnp.stack([jnp.asarray(veh.leg_radius * np.cos(FOOT_AZ), y.dtype),
                   jnp.asarray(veh.leg_radius * np.sin(FOOT_AZ), y.dtype),
                   jnp.broadcast_to(veh.s_foot - s_r, (4,))])
    return y[0:3] + (rot @ b).T


def lowest_foot(veh, plat, sea, y, s_r, t):
    """Smallest foot-to-surface clearance, m."""
    p = foot_positions(veh, y, s_r)
    m = None if sea is None else barge_motion(sea, t)
    hs = jax.vmap(lambda f: surface(plat, sea, m, f[0], f[1], t)[0])(p)
    return jnp.min(p[:, 2] - hs)


LIMITS = dict(v_vert=6.0, v_lat=2.5, tilt_deg=12.0, rate_dps=8.0)      # chosen


def assess(veh: Vehicle, plat: Platform, sea, y, diag, t, legs):
    """Touchdown metrics and the pass/fail criterion."""
    rot = quat_to_mat(y[6:10])
    p = foot_positions(veh, y, diag["s_r"])
    on_deck = jnp.all((jnp.abs(p[:, 0]) <= plat.length / 2) & (jnp.abs(p[:, 1]) <= plat.width / 2))
    base = y[0:3] - rot[:, 2] * diag["s_r"]
    if sea is None:
        m = None
        n = jnp.array([0.0, 0.0, 1.0], y.dtype)
    else:
        m = barge_motion(sea, t)
        nd = jnp.stack([jnp.tan(m[4]), -jnp.tan(m[2]), jnp.ones_like(m[0])])
        n = jnp.where(on_deck, nd / jnp.linalg.norm(nd), jnp.array([0.0, 0.0, 1.0], y.dtype))
    _, hd, _ = surface(plat, sea, m, base[0], base[1], t)
    cosang = rot[:, 2] @ n
    # arctan2 instead of arccos: finite slope at zero tilt
    tilt = jnp.arctan2(safe_norm(jnp.sum(jnp.cross(rot[:, 2], n) ** 2)), cosang)
    v_vert = -(y[5] - hd)
    v_lat = safe_norm(y[3] ** 2 + y[4] ** 2)
    rate = safe_norm(y[10] ** 2 + y[11] ** 2)
    a = veh.leg_radius * math.cos(math.pi / 4)
    hcg = diag["s_r"] - veh.s_foot
    i_edge = diag["i_t"] + diag["m_tot"] * (hcg * hcg + a * a)
    ang_mom = diag["i_t"] * rate + diag["m_tot"] * hcg * v_lat
    rise = jnp.sqrt(hcg * hcg + a * a) - (hcg * jnp.cos(tilt) + a * jnp.sin(tilt))
    tip = (0.5 * ang_mom ** 2 / i_edge > diag["m_tot"] * 9.80665 * jnp.maximum(rise, 0.0)) | (tilt > jnp.arctan2(a, hcg))
    tilt_deg, rate_dps = jnp.degrees(tilt), jnp.degrees(rate)
    ok = (on_deck & (legs > 0.99) & (v_vert <= LIMITS["v_vert"]) & (v_lat <= LIMITS["v_lat"])
          & (tilt_deg <= LIMITS["tilt_deg"]) & (rate_dps <= LIMITS["rate_dps"]) & ~tip)
    return dict(landed=ok, on_deck=on_deck, tip=tip, v_vert=v_vert, v_lat=v_lat, tilt_deg=tilt_deg, rate_dps=rate_dps,
                pos_err=safe_norm(base[0] ** 2 + base[1] ** 2))


def fly_interval(model: Model, veh, plat, hid, w10, wind_mean_fn, sea, y, gust, t, u: Ctrl, dt, noise):
    """One decision interval: len(noise) RK4 substeps, stopping (state frozen) at first ground contact.

    Returns (y, gust, t, touched, diag at the last computed state).  `noise` is [n_sub, 2] standard normal."""
    n = noise.shape[0]
    h = dt / n

    def body(c, z):
        y, g, t, hit = c
        if model.wind == "dryden":
            v = jnp.sqrt(jnp.sum(y[3:6] ** 2))
            g1 = gust_step(g, w10, y[2], v, h, z)
        else:
            g1 = walk_step(g, y[5] * h, h, z)
        w = wind_mean_fn(y[2]) + g1
        y1 = rk4_step(model, veh, hid, y, u, w, h)
        s_r = mass_properties(veh, jnp.maximum(y1[13], 0.0), jnp.maximum(y1[14], 0.0), model.slosh_rp1)[2]
        hit1 = lowest_foot(veh, plat, sea, y1, s_r, t + h) <= 0.0
        keep = lambda a, b: jnp.where(hit, a, b)
        return (keep(y, y1), keep(g, g1), keep(t, t + h), hit | hit1), None

    (y, gust, t, hit), _ = jax.lax.scan(body, (y, gust, t, jnp.zeros((), bool)), noise)
    return y, gust, t, hit


# ---------------------------------------------------------------------------------------------- smooth twin
def deck_plane(plat, sea, t, x, y):
    """(height, vertical velocity) of the deck surface, continued beyond its edges."""
    if sea is None:
        return plat.deck_height + 0.0 * x, 0.0 * x
    m = barge_motion(sea, t)
    return plat.deck_height + m[0] + y * jnp.tan(m[2]) - x * jnp.tan(m[4]), m[1] + y * m[3] - x * m[5]


def fly_interval_smooth(model: Model, veh, plat, hid, w10, wind_mean_fn, sea, y, gust, t, u: Ctrl, dt, noise, t_on):
    """`fly_interval` with two events resolved inside a substep, so the result depends continuously on both.

    Ground contact: the state is interpolated to the instant at which the lowest foot reaches the deck plane.
    Ignition at time t_on: in that substep the thrust builds up at a rate scaled by the part of the substep after t_on."""
    h = dt / noise.shape[0]
    foot = lambda yy, tt: jnp.min(_clear(veh, plat, sea, yy, tt, model))

    def body(c, z):
        y, g, t, hit, c0 = c
        if model.wind == "dryden":
            g1 = gust_step(g, w10, y[2], jnp.sqrt(jnp.sum(y[3:6] ** 2)), h, z)
        else:
            g1 = walk_step(g, y[5] * h, h, z)
        on = jnp.clip((t + h - t_on) / h, 0.0, 1.0)
        # thrust builds up at `on` times its rate, so that the substep is continuous at both ends
        engine = replace(veh, tau_throttle=veh.tau_throttle / jnp.maximum(on, 1e-6))
        y1 = rk4_step(model, engine, hid, y, u._replace(throttle=jnp.where(on > 0.0, u.throttle, 0.0)), wind_mean_fn(y[2]) + g1, h)
        c1 = foot(y1, t + h)
        hit1 = c1 <= 0.0
        f = jnp.where(hit1, jnp.maximum(c0, 0.0) / jnp.where(hit1, jnp.maximum(c0, 0.0) - c1 + 1e-6, 1.0), 1.0)
        yc = y + f * (y1 - y)
        yc = yc.at[6:10].divide(jnp.sqrt(jnp.sum(yc[6:10] ** 2)))
        y1 = jnp.where(hit1, yc, y1)
        keep = lambda a, b: jnp.where(hit, a, b)
        return (keep(y, y1), keep(g, g1), keep(t, t + f * h), hit | hit1, keep(c0, c1)), None

    (y, gust, t, hit, _), _ = jax.lax.scan(body, (y, gust, t, jnp.zeros((), bool), foot(y, t)), noise)
    return y, gust, t, hit


def _clear(veh, plat, sea, y, t, model):
    s_r = mass_properties(veh, jnp.maximum(y[13], 0.0), jnp.maximum(y[14], 0.0), model.slosh_rp1)[2]
    p = foot_positions(veh, y, s_r)
    return p[:, 2] - deck_plane(plat, sea, t, p[:, 0], p[:, 1])[0]


SOFT = 0.1      # width of the smoothed pass/fail limits, as a fraction of each limit


def assess_smooth(veh: Vehicle, plat: Platform, sea, y, diag, t, legs):
    """`assess` against the continued deck plane, plus `p_land` in (0, 1): product of smoothed limits.

    Narrowing SOFT cannot recover the official verdict. Legs enter as a multiplier and the tip-over test
    uses a minimum rise of 0.05 m without the separate tipping angle check."""
    wide = replace(plat, length=1e6, width=1e6)
    td = assess(veh, wide, sea, y, diag, t, legs)
    p = foot_positions(veh, y, diag["s_r"])
    hw = 0.5 * plat.width
    s = lambda x: jax.nn.sigmoid((1.0 - x) / SOFT)
    edge = jnp.concatenate([(0.5 * plat.length - jnp.abs(p[:, 0])) / hw, (0.5 * plat.width - jnp.abs(p[:, 1])) / hw])
    a, hcg = veh.leg_radius * math.cos(math.pi / 4), diag["s_r"] - veh.s_foot
    ti = jnp.radians(td["tilt_deg"])
    rise = jnp.sqrt(hcg * hcg + a * a) - (hcg * jnp.cos(ti) + a * jnp.sin(ti))
    ie = diag["i_t"] + diag["m_tot"] * (hcg * hcg + a * a)
    l0 = diag["i_t"] * jnp.radians(td["rate_dps"]) + diag["m_tot"] * hcg * td["v_lat"]
    tip = 0.5 * l0 ** 2 / ie / (diag["m_tot"] * 9.80665 * jnp.maximum(rise, 0.05))
    x = jnp.stack([td["v_vert"] / LIMITS["v_vert"], td["v_lat"] / LIMITS["v_lat"], td["tilt_deg"] / LIMITS["tilt_deg"], td["rate_dps"] / LIMITS["rate_dps"], tip])
    p_land = jnp.prod(s(x)) * jnp.prod(jax.nn.sigmoid(edge / SOFT)) * legs
    return dict(td, p_land=p_land, on_deck=jnp.all(edge >= 0), landed=td["landed"] & jnp.all(edge >= 0))

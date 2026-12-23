# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Rule-based guidance: the baselines of rocket-landing-v1.  They read the observation dictionary and nothing else.

Descent: the body is tilted so that its lift removes the predicted miss; drag, thrust and wind are estimated on line.
Landing burn: feedback linearisation along a braking curve integrated backward from the deck, with a lateral polynomial law that
brings position and velocity to zero together.

rule_twin      knows the twin only: its aerodynamic tables, gains selected on twin episodes (36 settings)
rule           the same law with the plant's nominal tables, gains selected on plant episodes (36 settings)
*_cem          gains from a longer search (432 settings)
*_over_cap     gains from a still longer search, above both limits of the other baselines (36 settings, 28.03 million steps)
twin_mpc       planner through the smooth twin, mpc.py
random         uniform actions
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...core import fast
from ...core.rollout import Policy, random_policy

from . import aero
from . import jax_core as jc
from .estimator import sounding_wind
from .params import Params, default_params


class RuleGains(NamedTuple):
    """Best of a fixed list of 36 settings on plant tuning episodes."""
    u_ref: float = 0.894        # throttle on the fast part of the braking curve
    v_soft: float = 16.7       # below this speed the curve brakes at a_soft, m/s
    a_soft: float = 4.93        # m/s2
    v_td: float = 1.83          # aimed touchdown speed, m/s
    k_v: float = 0.985           # speed-tracking gain, 1/s
    k_miss: float = 0.815        # predicted-miss decay rate, 1/s
    v_terminal: float = 133   # below this sink rate the polynomial law takes over, m/s
    t_min: float = 7.19         # floor of its time to go, s
    t_lead: float = 0.371        # position and velocity are extrapolated this far to cover the attitude lag, s
    h_lead: float = 0.41       # ignition lead, s
    alpha_max_deg: float = 9.01
    tilt_max_deg: float = 8.55


# best of the same list on twin episodes, with the twin's aerodynamic tables
TWIN_GAINS = RuleGains(u_ref=0.844, v_soft=20.9, a_soft=4.77, v_td=1.07, k_v=0.657, k_miss=0.896, v_terminal=75.2, t_min=11.1, t_lead=0.203, h_lead=0.357, alpha_max_deg=5.57, tilt_max_deg=7.97)
# cross-entropy searches over 432 settings each
GAINS_CEM = RuleGains(u_ref=0.898, v_soft=19.5, a_soft=4.67, v_td=1.5, k_v=1.22, k_miss=1.02, v_terminal=52.3, t_min=13.6, t_lead=0.481, h_lead=0.431, alpha_max_deg=9.1, tilt_max_deg=9.87)
TWIN_GAINS_CEM = RuleGains(u_ref=0.896, v_soft=19.4, a_soft=4.22, v_td=1.3, k_v=1.04, k_miss=1.07, v_terminal=64.7, t_min=13.7, t_lead=1.19, h_lead=0.532, alpha_max_deg=10.8, tilt_max_deg=11.9)
# still longer searches: about 70 million plant steps, 59 million twin steps
GAINS_OVER_CAP = RuleGains(u_ref=0.9, v_soft=13.7, a_soft=3.4, v_td=1.14, k_v=1.29, k_miss=1.13, v_terminal=55.0, t_min=13.5, t_lead=0.211, h_lead=0.305, alpha_max_deg=9.71, tilt_max_deg=9.75)
TWIN_GAINS_OVER_CAP = RuleGains(u_ref=0.9, v_soft=19.8, a_soft=4.38, v_td=0.826, k_v=1.09, k_miss=1.12, v_terminal=60.0, t_min=13.7, t_lead=1.73, h_lead=0.489, alpha_max_deg=11.5, tilt_max_deg=12.0)


C_LAT = 1.49 * 2.0             # trimmed normal-force slope of body plus fins, per rad
N_CURVE, DT_CURVE = 96, 0.5     # 47.5 s: long enough for fast (low-drag) arrivals
N_FALL = 120


class Curve(NamedTuple):
    """Braking curve, from the deck upwards."""
    v: jax.Array      # descent speed, m/s (increasing)
    h: jax.Array      # height lost while braking from v, m
    a: jax.Array      # deceleration on the curve, m/s2
    t: jax.Array      # time to touchdown, s


class Est(NamedTuple):
    """What the law estimates on line."""
    k_acc: jax.Array      # axial aerodynamic force / nominal
    k_thr: jax.Array      # thrust over mass / nominal
    wind: jax.Array       # deviation of the wind from the balloon sounding, m/s


class RuleCarry(NamedTuple):
    """Memory of the law."""
    est: Est
    lit: jax.Array
    miss: jax.Array
    t_go: jax.Array
    m_end: jax.Array      # mass expected at touchdown, kg
    curve: Curve
    tick: jax.Array


def axial(veh, h, v, legs=0.0, model=jc.PLANT):
    """(back-pressure loss N, nominal axial aerodynamic force N, dynamic pressure Pa, Mach)."""
    _, pres, rho, a = jc.isa(jnp.maximum(h, 0.0))
    q = 0.5 * rho * v * v
    return pres * veh.nozzle_exit_area, q * veh.area * jc.ca_body(model, v / a, legs), q, v / a


def braking_curve(veh, g: RuleGains, est: Est, m_end, model=jc.PLANT) -> Curve:
    """Integrate the vertical landing burn backward in time from the deck."""
    def acc(h, v, m):
        loss, drag, _, _ = axial(veh, h, v, 0.0, model)
        fast = (est.k_thr * (g.u_ref * veh.f_vac - loss) + est.k_acc * drag) / m - jc.gravity(h)
        w = jnp.clip((v - g.v_soft) / 6.0, 0.0, 1.0)
        return (1 - w) * g.a_soft + w * fast

    def body(c, _):
        h, v, m = c
        a1 = acc(h, v, m)
        vm = v + 0.5 * DT_CURVE * a1
        md = veh.mdot_full * g.u_ref
        a2 = acc(h + 0.5 * DT_CURVE * v, vm, m + 0.5 * DT_CURVE * md)
        n = (h + DT_CURVE * vm, v + DT_CURVE * jnp.maximum(a2, 0.5), m + DT_CURVE * md)
        n = jax.tree.map(lambda a, b: jnp.where(v > 850.0, a, b), c, n)      # the curve ends at 850 m/s, above any speed at the arming altitude
        return n, (v, h, a1)

    o = jnp.ones_like(m_end)
    _, (v, h, a) = jax.lax.scan(body, (0.0 * o, g.v_td * o, m_end), None, length=N_CURVE, unroll=8)
    return Curve(v, h, a, DT_CURVE * jnp.arange(N_CURVE, dtype=v.dtype))


def throttle_for(veh, g: RuleGains, est: Est, curve: Curve, height, h_msl, sink, speed, m, cosz, legs, model=jc.PLANT):
    """Feedback linearisation: throttle whose modelled net deceleration returns the sink rate to the curve."""
    hh = jnp.maximum(height, 0.0)
    v_ref, a_ref = fast.interp(hh, curve.h, curve.v), fast.interp(hh, curve.h, curve.a)
    a_cmd = a_ref + g.k_v * (sink - v_ref)
    loss, drag, _, _ = axial(veh, h_msl, speed, legs, model)
    f = (m * (a_cmd + jc.gravity(h_msl)) / jnp.maximum(cosz, 0.7) - est.k_acc * drag) / est.k_thr
    return jnp.clip((f + loss) / veh.f_vac, veh.throttle_min, 1.0)


def predict_miss(veh, g: RuleGains, est: Est, curve: Curve, snd, pos, vel, m, h_deck_com, lit, model=jc.PLANT):
    """Landing point without lateral steering: point mass flying along the air-relative velocity."""
    def acc(p, v, lit, u, m):
        va = v - jnp.concatenate([sounding_wind(snd, p[2]) + est.wind, jnp.zeros(1, p.dtype)])
        s = jnp.sqrt(jnp.sum(va ** 2)) + 1e-6
        loss, drag, _, _ = axial(veh, p[2], s, 0.0, model)
        f = est.k_acc * drag + jnp.where(lit, est.k_thr * jnp.maximum(u * veh.f_vac - loss, 0.0), 0.0)
        return -f / m * va / s - jnp.array([0.0, 0.0, 1.0], p.dtype) * jc.gravity(p[2])

    def body(c, _):
        p, v, m, lit, t, stop = c
        hgt = p[2] - h_deck_com
        lit1 = lit | ((hgt <= fast.interp(-v[2], curve.v, curve.h)) & (p[2] < 9000.0))
        s = jnp.sqrt(jnp.sum(v ** 2))
        u = throttle_for(veh, g, est, curve, hgt, p[2], -v[2], s, m, 1.0, 0.0, model)
        dt = jnp.where(p[2] > 12000.0, 1.0, 0.5)
        a1 = acc(p, v, lit1, u, m)
        vm = v + 0.5 * dt * a1
        a2 = acc(p + 0.5 * dt * v, vm, lit1, u, m)
        stop1 = stop | (hgt <= 0.5) | (lit1 & (-v[2] < 25.0))
        k = lambda a, b: jnp.where(stop1, a, b)
        return (k(p, p + dt * vm), k(v, v + dt * a2), k(m, m - jnp.where(lit1, u * veh.mdot_full * dt, 0.0)), k(lit, lit1), k(t, t + dt), stop1), None

    z = jnp.zeros((), pos.dtype)
    (p, v, m1, _, t, _), _ = jax.lax.scan(body, (pos, vel, m, lit, z, jnp.zeros((), bool)), None, length=N_FALL, unroll=8)
    rest = fast.interp(-v[2], curve.v, curve.t)
    return p[:2] + 1.25 * v[:2], jnp.maximum(t + rest, 2.0), m1 - rest * 0.45 * veh.mdot_full


def update_estimates(veh, est: Est, o, m, dt=0.1, model=jc.PLANT):
    """Drag, thrust and wind from the accelerometers (first-order filters; instruments only)."""
    pos, vel, acc, pc = o["nav_pos"], o["nav_vel"], o["specific_force"], o["chamber_pressure"]
    snd_w = sounding_wind(o["sounding"], pos[2])
    va = vel - jnp.concatenate([snd_w + est.wind, jnp.zeros(1)])
    s = jnp.sqrt(jnp.sum(va ** 2)) + 1e-6
    loss, drag, q, mach = axial(veh, pos[2], s, o["legs"], model)
    thr = jnp.maximum(pc * veh.f_vac - loss, 0.0) * (pc > 0.02)
    ax_m = acc[2] * m
    k_acc = est.k_acc + jnp.where((thr <= 0.0) & (drag / m > 3.0), (jnp.clip(ax_m / jnp.maximum(drag, 1.0), 0.6, 1.5) - est.k_acc) * dt, 0.0)
    k_thr = est.k_thr + jnp.where(thr > 0.3 * veh.f_vac, (jnp.clip((ax_m - est.k_acc * drag) / jnp.maximum(thr, 1.0), 0.8, 1.2) - est.k_thr) * dt / 1.5, 0.0)
    # wind across the body axis: invert the lateral-force model for the air-relative lateral velocity
    rot = jc.quat_to_mat(o["attitude"])
    qa = q * veh.area
    kf = q * veh.fin_area * jc.cna_fin(model, mach)
    fin = o["fin_angle"]
    g_vec = jnp.stack([thr * o["gimbal_angle"][0], thr * o["gimbal_angle"][1]])
    f_known = kf * jnp.stack([fin[3] - fin[1], fin[0] - fin[2]]) + g_vec
    f_body = m * acc[:2] - f_known
    c2 = aero.CDC * jc.eta_crossflow(model, mach) * veh.length * veh.diameter / veh.area
    lin = 2.0 * qa + 4.0 * kf + 1e-3
    al = jnp.sqrt(jnp.sum(f_body ** 2) + 1e-6) / lin
    al = al / (1.0 + c2 * qa * al / lin)
    va_lat = -f_body / (lin + c2 * qa * al) * s
    w_lat = (rot.T @ vel)[:2] - va_lat
    vb = jnp.concatenate([w_lat, jnp.zeros(1)])
    w_h = (rot @ vb)[:2] + 0.0
    # the body axis carries no wind information; the vertical wind is taken as zero, which fixes the missing part
    zb = rot[:, 2]
    w_h = w_h - zb[:2] * (rot @ vb)[2] / jnp.maximum(zb[2], 0.5)
    gain = dt / 1.0 * jnp.clip((q - 4.0e3) / 10.0e3, 0.0, 1.0)
    wind = est.wind + gain * (jnp.clip(w_h - snd_w, -25.0, 25.0) - est.wind)
    return Est(k_acc, k_thr, wind)


def rule_init(dtype=jnp.float32) -> RuleCarry:
    """Memory at the start of an episode."""
    z = jnp.zeros((), dtype)
    c = jnp.zeros(N_CURVE, dtype)
    return RuleCarry(Est(z + 1.0, z + 1.0, jnp.zeros(2, dtype)), jnp.zeros((), bool), jnp.zeros(2, dtype), z + 60.0, z + 33000.0, Curve(c, c, c, c), jnp.zeros((), jnp.int32))


def tilt_action(vel, z):
    """Express a desired body axis as the two tilt components of the action."""
    from .env import reference_frame
    base, e1, e2 = reference_frame(vel)
    z = z / jnp.maximum(z @ base, 0.3)
    return jnp.stack([z @ e1, z @ e2])


def refresh_due(c: RuleCarry):
    """A flight refreshes its braking curve and predicted miss every 0.5 s, every 0.2 s once its engine burns."""
    return (c.tick % 5 == 0) | (c.lit & (c.tick % 2 == 0))


def rule_act(veh, plat, g: RuleGains, c: RuleCarry, o, replan, model=jc.PLANT, due=None):
    """One decision.  `due` (default refresh_due(c)): this flight refreshes.  `replan`: a bool shared by the batch, True if any flight is due;
    it only saves the computation when none is, and has no effect on the result of a flight that is not due."""
    due = refresh_due(c) if due is None else due
    pos, vel, hgt = o["nav_pos"], o["nav_vel"], o["height"]
    m = veh.m_dry + 1000.0 * o["propellant_book"]
    sink, speed = -vel[2], jnp.sqrt(jnp.sum(vel ** 2)) + 1e-6
    est = update_estimates(veh, c.est, o, m, model=model)
    drop = pos[2] - hgt

    def refresh():
        cv = braking_curve(veh, g, est, c.m_end, model)
        miss, tgo, mend = predict_miss(veh, g, est, cv, o["sounding"], pos, vel, m, drop, c.lit, model)
        return cv, miss, tgo, jnp.clip(mend, veh.m_dry, m)

    old = (c.curve, c.miss, c.t_go, c.m_end)
    curve, miss, t_go, m_end = jax.tree.map(lambda a, b: jnp.where(due, a, b), jax.lax.cond(replan, refresh, lambda: old), old)
    lit = c.lit | ((hgt <= fast.interp(sink, curve.v, curve.h) + g.h_lead * sink) & (sink > 0) & (pos[2] < 9000.0))
    rot = jc.quat_to_mat(o["attitude"])
    thr = jnp.where(lit, throttle_for(veh, g, est, curve, hgt, pos[2], sink, speed, m, rot[2, 2], o["legs"], model), g.u_ref)
    # ---- lateral
    va = vel - jnp.concatenate([sounding_wind(o["sounding"], pos[2]) + est.wind, jnp.zeros(1)])
    sa = jnp.sqrt(jnp.sum(va ** 2)) + 1e-6
    hat = -va / sa
    loss, drag, q, mach = axial(veh, pos[2], sa, o["legs"], model)
    f_thr = est.k_thr * jnp.maximum(o["chamber_pressure"] * veh.f_vac - loss, 0.0) * (o["chamber_pressure"] > 0.02)
    ca = jc.ca_body(model, mach, o["legs"])
    c2 = 0.73 * jc.eta_crossflow(model, mach) * aero.CDC * veh.length * veh.diameter / veh.area
    qa = q * veh.area
    a_miss = -g.k_miss * miss / t_go
    tt = jnp.maximum(fast.interp(sink, curve.v, curve.t), g.t_min)
    a_now = (rot @ o["specific_force"])[:2]
    vl = vel[:2] + g.t_lead * a_now
    pl = pos[:2] + g.t_lead * vel[:2] + 0.5 * g.t_lead ** 2 * a_now
    a_tot = -12.0 * pl / tt ** 2 - 6.0 * vl / tt
    a_poly = a_tot - (f_thr + est.k_acc * drag) / m * hat[:2]
    terminal = lit & (sink < g.v_terminal)
    a_lat = jnp.where(terminal, a_poly, a_miss)
    a_mag = g.alpha_max_deg * math.pi / 180.0 * jnp.minimum(1.0, 80.0e3 / jnp.maximum(q, 1.0))
    a_mag = jnp.where(lit, a_mag, a_mag * jnp.minimum(1.0, q / 15.0e3))
    # effectiveness of a tilt e: thrust pushes with it, body lift against it
    e_ref = jnp.clip(jnp.sqrt(jnp.sum(a_lat ** 2)) * m / jnp.maximum(jnp.abs(f_thr - qa * (C_LAT - ca)), 1e4), 0.03, a_mag)
    eff = (f_thr - qa * (C_LAT - ca + c2 * e_ref)) / m
    e = a_lat * eff / (eff ** 2 + 4.0)
    n = jnp.sqrt(jnp.sum(e ** 2)) + 1e-9
    e = e * jnp.minimum(1.0, a_mag / n)
    slow = jnp.clip((sa - 15.0) / 15.0, 0.0, 1.0)      # at low speed the airflow no longer defines an axis
    up = jnp.array([0.0, 0.0, 1.0], pos.dtype)
    z_air = hat + jnp.concatenate([e, jnp.zeros(1)])
    z_thr = up + jnp.concatenate([a_tot * m / jnp.maximum(f_thr, 0.6 * m * 9.81), jnp.zeros(1)])
    z = jnp.where(terminal, slow * z_air + (1 - slow) * z_thr, z_air)
    z = z / jnp.sqrt(jnp.sum(z ** 2))
    lim = g.tilt_max_deg * math.pi / 180.0 * jnp.clip(0.25 + (hgt - 3.0) / 25.0, 0.25, 1.0)
    zl = jnp.sqrt(z[0] ** 2 + z[1] ** 2) + 1e-9
    sc = jnp.minimum(1.0, jnp.sin(lim) / zl)
    zt = jnp.stack([z[0] * sc, z[1] * sc, jnp.sqrt(1.0 - (zl * sc) ** 2)])
    z = jnp.where(terminal, zt, z)
    act = jnp.concatenate([tilt_action(vel, z), jnp.stack([thr, jnp.where(lit, 1.0, -1.0)])])
    lo = jnp.array([-math.radians(15.0)] * 2 + [veh.throttle_min, -1.0], act.dtype)
    hi = jnp.array([math.radians(15.0)] * 2 + [1.0, 1.0], act.dtype)
    return jnp.clip(act, lo, hi), RuleCarry(est, lit, miss, t_go, m_end, curve, c.tick + 1)


def rule_policy(gains: RuleGains = RuleGains(), params: Params | None = None, model=jc.PLANT) -> Policy:
    """`model` supplies the aerodynamic tables the law carries: the plant's nominal ones or the twin's."""
    p = params or default_params()

    def apply(pp, carry, obs, done, key):
        g = gains if pp is None else pp
        return jax.vmap(lambda c, o, any_due: rule_act(p.veh, p.plat, g, c, o, any_due, model), (0, 0, None))(carry, obs, jnp.any(refresh_due(carry)))

    def init(n):
        return jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + x.shape), rule_init())

    return Policy(apply, init)


def baselines(env) -> dict:
    """Policies for the guidance action mode, by name; "random" alone for the actuator mode."""
    if env.action_mode != "guidance":
        return {"random": random_policy(env, None)}
    from . import mpc
    planner = {} if env.obs_level == "full" else {"twin_mpc": mpc.mpc_policy()}
    return {"random": random_policy(env, None), "rule_twin": rule_policy(TWIN_GAINS, model=jc.TWIN), "rule": rule_policy(),
            "rule_twin_cem": rule_policy(TWIN_GAINS_CEM, model=jc.TWIN), "rule_cem": rule_policy(GAINS_CEM),
            "rule_twin_over_cap": rule_policy(TWIN_GAINS_OVER_CAP, model=jc.TWIN), "rule_over_cap": rule_policy(GAINS_OVER_CAP), **planner}

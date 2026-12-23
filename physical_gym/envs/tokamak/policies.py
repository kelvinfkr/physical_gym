# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Baselines of the tokamak environment; all of them read the "sensors" observation only.

Rule controllers ("rule", "rule_over_cap"): loops for the coil currents, the plasma current, the radial and the vertical position, and
isoflux shape control on the reconstructed boundary (realtime.py). The shape loop drives psi(control point) - psi(boundary), expressed
as a gap, to zero through the E and F coil-current references; its decoupling is a damped pseudo-inverse of the closed-loop response
matrix d gap / d reference, measured on the twin.

The loop voltage comes from one fixed combination u of all coils but G, chosen on the twin's mutual inductances: equal flux over
the plasma region (no field, no motion), smallest worst coil current for a given voltage reserve (a linear programme, data/drive_*.npz).
The OH supply alone is at its voltage limit in most episodes and cannot supply R_p Ip when the plasma resistance is high. Shape and
radial actions are made free of loop voltage, and the plasma-current loop has a derivative time against the lag of the vessel.
"rule_over_cap" also keeps radial field, which G would have to cancel, out of the shape action, and feeds forward the voltage that the
slow coils need to take over the direct current of G.

"lqg" and "twin_mpc" are in lqg.py.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...core.rollout import Policy, random_policy
from . import core, lqg, realtime as rt

SMOOTH = 3e-4                  # s, low-pass of the plasma current in front of its derivative
SHARE = 0.7                    # of a supply that the loop voltage may use


class OhmicGains(NamedTuple):
    loops: rt.Gains
    lead: float                # s, derivative time of the plasma-current loop
    volts: float               # loop voltage that the combination of coils keeps in reserve; a constant, not a policy parameter
    relief: bool = True        # shape action without radial field, and the slow coils take over the direct current of G; a constant


class OhmicCarry(NamedTuple):
    loops: rt.Carry            # I_oh holds the flux swing s (Wb) of the drive
    ip_f: jax.Array            # filtered plasma current (A)


# Selected on the twin on full episodes, no plant data. TUNED: best of the first search, 36 settings, structure without `relief`. The
# structure itself came from about 40 trials by hand on `limited` and 20 on `lsn`, which are not among the 36.
TUNED = {
    "limited": OhmicGains(rt.Gains(tau_c=0.013942147122944774, tau_ip=0.004830283298735843, kp=-58815.93809400676, kd=-6.112208189515779, kR=1.096080926386084, kRi=3.8480288469549184, tau_G=0.038027117161419495, tau_off=0.1300807037842437,
                               tau_f=2.310820355118885e-05, ki_ip=2.7168282162683185e-08, ks_p=6.963536043014676, ks_i=115.37338722852787, cut=0.16175320898899542, tau_s=7.872354740062758e-05), lead=0.00011934486459080977, volts=3.7152281727803245, relief=False),
    "lsn": OhmicGains(rt.Gains(tau_c=0.017495808706345647, tau_ip=0.0029026550220812753, kp=-45119.256722792816, kd=-4.74085889240133, kR=2.548855174126543, kRi=5.9629739571636415, tau_G=0.07548710472536618, tau_off=0.12660867749697968,
                               tau_f=2.428930718269172e-05, ki_ip=6.135154753919943e-08, ks_p=3.014617381685871, ks_i=291.9830048111268, cut=0.31869198572842306, tau_s=0.00025308500084449505), lead=0.00033305840490874576, volts=2.985047438905439, relief=False)}
# OVER_CAP: `relief` added, and 36 more settings started from the first result. More tuning than the learners get.
OVER_CAP = {
    "limited": OhmicGains(rt.Gains(tau_c=0.009536865544050982, tau_ip=0.0029908330248838914, kp=-52254.026319942335, kd=-7.741358544080214, kR=0.7088257507098353,
                                   kRi=2.763958207214803, tau_G=0.035168687239699216, tau_off=0.03103084737636803, tau_f=1.71979415579569e-05, ki_ip=3.2287188566495453e-08,
                                   ks_p=9.368553177289927, ks_i=54.52752934226198, cut=0.14262542988673457, tau_s=8.753581572753989e-05), lead=0.0002602821583119706, volts=4.548060912789649),
    "lsn": OhmicGains(rt.Gains(tau_c=0.014053554278069378, tau_ip=0.0014988549681248537, kp=-45396.319516193995, kd=-6.685954435764383, kR=1.6667748843310641,
                               kRi=4.558196814255959, tau_G=0.06295937277069096, tau_off=0.007487012080227946, tau_f=8.144666252060307e-06, ki_ip=4.437074956969719e-08,
                               ks_p=2.7806327191389433, ks_i=155.44348201552933, cut=0.23043950297117927, tau_s=0.00025382518533951614), lead=0.0004566154405000302, volts=3.859113795005833)}


def drive_file(env):
    return rt.DATA / f"drive_{env.config}_{env.grid}.npz"


def load_drive(env, volts):
    """u (At per Wb of flux at the plasma) and the share of each supply used per volt of loop voltage, linear between solutions."""
    z = rt.loadz(drive_file(env))
    return tuple(np.array([np.interp(volts, z["volts"], c) for c in z[k].T], np.float32) for k in ("u", "use"))


def ohmic_policy(ctl, rc, params, gains: OhmicGains):
    """Policy parameters: None or (gains, lead)."""
    c, dt, m, ref = ctl.c, ctl.env.dt_s, ctl.env.mats, jnp.float32(params.Ip_ref)
    u, use = load_drive(ctl.env, gains.volts)
    lim = float(SHARE / np.abs(use).max())
    u = jnp.asarray(u, jnp.float32)
    vmax, iG, Mb = c["vmax"], c["iG"], c["Mblk"]
    w = np.asarray(ctl.env.ref["w"], float)
    f = w @ np.asarray(m["M_gc"], float)[m["P"]][:, : ctl.nc] / w.sum()
    f[int(iG)] = 0.0      # flux at the plasma per coil
    f = jnp.asarray(f, jnp.float32)
    relief = float(gains.relief)
    bR = c["uR"] / (c["uR"] @ c["uR"])              # radial field per coil, in units of the pattern uR

    def one(pp, carry, o):
        cr, ip_f = carry
        g, lead = gains[:2] if pp is None else pp
        first = cr.est.k == 0
        b, eq = ctl.update(rc, ctl.predict(rc, cr.est, o["v_last"]), o["magnetics"])
        I, Ip, rz = eq["pl"].I[: ctl.nc], b.Ip, eq["rz"]
        z = jnp.where(first, rz[1], cr.z + dt / (dt + g.tau_f) * (rz[1] - cr.z))
        dz = jnp.where(first, 0.0, (z - cr.z) / dt)
        g_f = cr.g_f + dt / (dt + g.tau_s) * (eq["gaps"] - cr.g_f)
        g_new = cr.g_int + dt * g_f
        sh = ctl.shape_offsets(g, rc, g_f, g_new)
        g_int = jnp.where(jnp.max(jnp.abs(sh)) < g.max_off, g_new, cr.g_int)
        # plasma current: resistance feedforward with integral action, proportional and derivative parts
        new = jnp.where(first, Ip, ip_f + dt / (dt + SMOOTH) * (Ip - ip_f))
        dIp = jnp.where(first, 0.0, (new - ip_f) / dt)
        want = -((g.Rp_nom + g.ki_ip * cr.ip_int) * ref + c["L_p"] * (ref - Ip - lead * dIp) / g.tau_ip)
        ds = jnp.clip(want, -lim, lim)
        ip_int = jnp.where(jnp.abs(want) < lim, jnp.clip(cr.ip_int + dt * (ref - Ip), -500.0, 500.0), cr.ip_int)
        s = jnp.where(first, 0.0, cr.I_oh) + dt * ds
        er = rz[0] - c["R_ref"]
        r_dot = c["bR_G"] * I[iG] / g.tau_off
        r_int = jnp.clip(cr.r_int + dt * jnp.stack([er, r_dot]), jnp.array([-0.01, -0.02]), jnp.array([0.01, 0.02]))
        move = jnp.zeros(ctl.nc).at[ctl.idx].add(sh) + (-g.kR * er - g.kRi * r_int[0]) * c["uF"]
        move = move - relief * (bR @ move) * c["uR"]                             # shape without radial field
        move = move - (f @ move) * u                                              # shape and radial position without loop voltage
        Iref = c["Iref"] + move + r_int[1] * c["uR"] + s * u
        v = c["Rhat"] * Iref + Mb @ (Iref - I) / g.tau_c + Mb @ (u * ds) + relief * (Mb @ (c["uR"] * r_dot))
        v = v.at[iG].set(g.kp * (z - c["z_ref"]) + g.kd * dz - Mb[iG, iG] * I[iG] / g.tau_G)
        # the ramp must not run away from the coils: it runs at half speed while any supply but G is at its limit
        s = jnp.where(jnp.any(jnp.abs(v / vmax).at[iG].set(0.0) > 1.0) & ~first, cr.I_oh + 0.5 * dt * ds, s)
        return jnp.clip(v / vmax, -1.0, 1.0), OhmicCarry(cr._replace(est=b, z=z, I_oh=s, r_int=r_int, ip_int=ip_int, g_f=g_f, g_int=g_int), new)

    @core.full_precision
    def apply(pp, cr, obs, done, key):
        return jax.vmap(lambda c, o: one(pp, c, o))(cr, obs)
    c0 = OhmicCarry(ctl.carry0(rc)._replace(I_oh=jnp.float32(0.0)), jnp.float32(0.0))
    return Policy(apply, lambda n: jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), c0))


@rt.outside_jit
def baselines(env, params=None) -> dict:
    """Baseline policies for an environment with the "sensors" observation: uniform random voltages, two rule controllers, the LQG
    controller and the predictive controller with coil-current limits (lqg.py). All are built from the twin only; `env` supplies nothing
    but its configuration and action space."""
    if env.obs_level == "full":
        raise ValueError("the baselines read the magnetics: use obs_level 'sensors' or 'sensors_ideal'")
    ctl, rc = rt.controller_for(env)
    p = ctl.env.default_params() if params is None else params
    return {"random": random_policy(env, p), "rule": ohmic_policy(ctl, rc, p, TUNED[env.config]),
            "rule_over_cap": ohmic_policy(ctl, rc, p, OVER_CAP[env.config]), **lqg.policies(env, p)}

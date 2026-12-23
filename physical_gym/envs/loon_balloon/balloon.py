# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Differentiable superpressure balloon with an air ballonet (JAX).

Vertical motion is quasi-steady: with a volume-stiff envelope the flight system sits where
    rho_air(p, T_a(p)) * V(p, dP) = m_env + m_pay + m_He + m_air
and pumping air in (heavier) or venting it (lighter) moves that equilibrium.  The free-lift relaxation
time at 1 % density offset is about a minute (terminal speed ~3 m/s over ~60 m), shorter than the 60-180 s step
used here; tests/test_loon_balloon.py checks this against explicit terminal-velocity integration.

State per balloon: n_air [mol], T_gas [K], charge [Wh], lnp (warm start of the equilibrium solve), x, y [km].
Everything is written for scalars; batch with vmap.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...core import fast

from .params import G, M_AIR, M_HE, R, SIGMA

LNP_T = jnp.log(jnp.array([5000.0, 7000.0, 10000.0, 15000.0]))
T_TROPICS = jnp.array([207.0, 197.0, 193.0, 205.0])  # replaced by GEFS temperatures wherever a date is known


class State(NamedTuple):
    """Ballonet [mol], gas [K], battery [Wh], ln p [Pa] and position [km]."""

    n_air: jnp.ndarray
    t_gas: jnp.ndarray
    charge: jnp.ndarray
    lnp: jnp.ndarray
    x: jnp.ndarray
    y: jnp.ndarray


def t_ambient(lnp, tprof):
    """Air temperature [K] from the profile at 50, 70, 100 and 150 hPa."""
    return fast.interp(lnp, LNP_T, tprof)


def volume(p, n, t_gas, veh):
    """Envelope volume and superpressure: V = V0 + s*dP, (p + dP) V = n R T."""
    b = veh.v0 - veh.dv_dp * p
    v = 0.5 * (b + jnp.sqrt(b * b + 4.0 * veh.dv_dp * n * R * t_gas))
    return v, (v - veh.v0) / veh.dv_dp


def mass(n_air, veh):
    """Mass of the whole flight system [kg]."""
    return veh.m_env + veh.m_pay + veh.n_he * M_HE + n_air * M_AIR


def _residual(lnp, n_air, t_gas, tprof, veh):
    p = jnp.exp(lnp)
    v, _ = volume(p, veh.n_he + n_air, t_gas, veh)
    return jnp.log(p * M_AIR / (R * t_ambient(lnp, tprof)) * v) - jnp.log(mass(n_air, veh))


def equilibrium_lnp(lnp0, n_air, t_gas, tprof, veh, iters=4):
    """Newton solve; the last iterate carries the implicit-function gradient."""
    args = jax.lax.stop_gradient((n_air, t_gas, tprof, veh))
    x = jax.lax.stop_gradient(lnp0)
    for _ in range(iters):
        f, df = jax.jvp(lambda z: _residual(z, *args), (x,), (jnp.ones_like(x),))
        x = x - jnp.clip(f / df, -0.2, 0.2)
    x = jax.lax.stop_gradient(x)
    df = jax.lax.stop_gradient(jax.jvp(lambda z: _residual(z, *args), (x,), (jnp.ones_like(x),))[1])
    return x - _residual(x, n_air, t_gas, tprof, veh) / df


def n_air_at(lnp, t_gas, tprof, veh, iters=6):
    """Ballonet content that puts the equilibrium at a given (measured) pressure."""
    p = jnp.exp(lnp)
    rho = p * M_AIR / (R * t_ambient(lnp, tprof))
    n = (rho * veh.v0 - mass(0.0, veh)) / M_AIR
    for _ in range(iters):
        v, _ = volume(p, veh.n_he + n, t_gas, veh)
        n = (rho * v - mass(0.0, veh)) / M_AIR
    return n


# --- altitude control system (BLE acs.py tables) -------------------------------------------------------------
_PR_P = jnp.array([1.0, 1.05, 1.2, 1.25, 1.35])
_POW = jnp.array([100.0, 100.0, 300.0, 400.0, 400.0])
_PR_E = jnp.linspace(1.05, 1.35, 13)
_PW_E = jnp.array([100.0, 200.0, 300.0, 400.0])
_EFF = jnp.array(
    [
        [0.4, 0.4, 0.3, 0.2, 0.2, 0, 0, 0, 0, 0, 0, 0, 0],
        [0.4, 0.3, 0.3, 0.30, 0.25, 0.23, 0.20, 0.15, 0.12, 0.10, 0, 0, 0],
        [0, 0.3, 0.25, 0.25, 0.25, 0.20, 0.20, 0.20, 0.2, 0.15, 0.13, 0.12, 0.11],
        [0, 0.23, 0.23, 0.23, 0.23, 0.23, 0.20, 0.20, 0.20, 0.18, 0.16, 0.15, 0.13],
    ]
)


def acs_flow(p, dp, t_gas, veh):
    """(pump mass flow [kg/s], pump power [W], valve mass flow [kg/s]) at full command."""
    pr = 1.0 + jnp.maximum(dp, 0.0) / p
    power = fast.interp(pr, _PR_P, _POW)
    rows = jax.vmap(lambda e: fast.interp(pr, _PR_E, e))(_EFF)
    pump = fast.interp(power, _PW_E, rows) * power / 3600.0
    rho_g = (dp + p) * M_AIR / (R * t_gas)
    valve = veh.valve_cd * jnp.pi * veh.valve_d**2 / 4 * jnp.sqrt(2.0 * jnp.maximum(dp, 1.0) * rho_g)
    return veh.k_pump * pump, power, veh.k_valve * valve


# --- heat balance (BLE thermal.py; the gas heat capacity is added here) -------------------------------------
def _total_abs(a, r=0.0291):
    return a * (1.0 + (1.0 - a - r) / (1.0 - r))


def _a_ir(t):
    return 0.04587 + 0.000232 * (t - 210.0)


def attenuation(el_deg, p):
    """Share of the sunlight that reaches the balloon."""
    s = 614.0 * jnp.sin(jnp.radians(el_deg))
    airmass = 0.34764 * (p / 101325.0) * (jnp.sqrt(1229.0 + s * s) - s)
    a = 0.5 * (jnp.exp(-0.65 * airmass) + jnp.exp(-0.95 * airmass))
    return jnp.where(el_deg > -4.242, a, 0.0)


def heat(t_gas, v, p, t_a, el_deg, earth_ir, veh):
    """Net heat into film + gas [W]."""
    rad = (3 * v / (4 * jnp.pi)) ** (1 / 3)
    area = 4 * jnp.pi * rad**2
    q_sun = 1366.0 * attenuation(el_deg, p) * 0.25 * area * _total_abs(0.01435) * veh.k_solar
    t_e = (earth_ir / SIGMA) ** 0.25
    q_ir = earth_ir * 0.4605 * area * _total_abs(_a_ir(t_e))
    q_out = SIGMA * t_gas**4 * area * _total_abs(_a_ir(t_gas))
    mu = 1.458e-6 * t_a**1.5 / (t_a + 110.4)
    k = 0.0241 * (t_a / 273.15) ** 0.9
    pr = 0.804 - 3.25e-4 * t_a
    rho = p * M_AIR / (R * t_a)
    d_t = jnp.sqrt((t_a - t_gas) ** 2 + 1e-4)
    ra = pr * G * rho**2 * (2 * rad) ** 3 / (t_a * mu**2) * d_t
    nu = 2 + 0.457 * ra**0.25 + (1 + 2.69e-8 * ra) ** (1 / 12)
    return q_sun + q_ir - q_out + veh.k_conv * area * nu * k / (2 * rad) * (t_a - t_gas)


def heat_capacity(n_air, veh):
    """Of film and gas [J/K]."""
    return veh.c_film * veh.m_env + R * (1.5 * veh.n_he + 2.5 * n_air)


def gas_temperature_eq(lnp, t_a, el_deg, earth_ir, veh, iters=12):
    """Radiative-convective equilibrium gas temperature (initial condition)."""
    p, t = jnp.exp(lnp), t_a
    for _ in range(iters):
        f, df = jax.jvp(lambda z: heat(z, veh.v0, p, t_a, el_deg, earth_ir, veh), (t,), (jnp.ones_like(t),))
        t = t - jnp.clip(f / df, -10.0, 10.0)
    return t


def solar_panel_power(el_deg, p):
    """Electric power of the panels [W]."""
    lo = jnp.degrees(jnp.arctan2(jnp.sqrt(3.3 * (10.41603 + 3.3)), 8.69275))
    hi = jnp.degrees(jnp.arctan2(jnp.sqrt(2.7 * (10.41603 + 2.7)), 8.69275))
    s4 = jnp.where(el_deg >= lo, 0.4392, 1.0)
    s2 = jnp.where(el_deg >= hi, 0.4392, 1.0)
    return 210.0 * attenuation(el_deg, p) * (4 * jnp.cos(jnp.radians(el_deg - 35)) * s4 + 2 * jnp.cos(jnp.radians(el_deg - 65)) * s2)


def smooth_gate(z):
    """From 0 to 1 over a few units of `z`."""
    return jax.nn.sigmoid(z)


def pump_run(down, p, dp, charge, veh, hours_to_sun):
    """Duty of the pump behind the smoothed safety layers: no pumping close to burst / zero pressure / flat battery / the lower edge of the altitude band."""
    reserve = charge - veh.load_night * hours_to_sun - 0.025 * veh.batt_wh
    return (
        down
        * smooth_gate((veh.dp_max - 250.0 - dp) / 25.0)
        * smooth_gate((dp - 250.0) / 25.0)
        * smooth_gate(reserve / 10.0)
        * smooth_gate((14000.0 - p) / 60.0)
    )


def mean_pump_run(down, lnp, dp, charge, veh, hours_to_sun):
    """Mean of `pump_run` over the parts of a step, for `info`. It is computed after the step from what the step returns: as a further output of the step
    it would change the last bits of the state."""
    x = jax.lax.optimization_barrier(jax.lax.stop_gradient((down, lnp, dp, charge)))
    return jax.vmap(lambda down, lnp, dp, q, h: pump_run(down, jnp.exp(lnp), dp, q, veh, h))(*x, jax.lax.stop_gradient(hours_to_sun)).mean()


def step_vertical(s, a, el_deg, earth_ir, tprof, veh, dt, hours_to_sun=0.0, guard=True):
    """One step of ballonet, heat, equilibrium and battery.  a in [-1, 1]: +1 vent (ascend), -1 pump (descend)."""
    p = jnp.exp(s.lnp)
    v, dp = volume(p, veh.n_he + s.n_air, s.t_gas, veh)
    pump, power, valve = acs_flow(p, dp, s.t_gas, veh)
    down, up = jnp.maximum(-a, 0.0), jnp.maximum(a, 0.0)
    if guard:  # BLE safety layers, smoothed: no pumping close to burst / zero pressure / flat battery / the altitude band edges
        down = pump_run(down, p, dp, s.charge, veh, hours_to_sun)
        up = up * smooth_gate((p - 5000.0) / 60.0) * smooth_gate((dp - 100.0) / 25.0)
        up = jnp.maximum(up, smooth_gate((dp - (veh.dp_max - 150.0)) / 15.0))
    n_air = jnp.maximum(s.n_air + dt * (down * pump - up * valve) / M_AIR, 0.0)
    t_a = t_ambient(s.lnp, tprof)
    q, dq = jax.jvp(lambda z: heat(z, v, p, t_a, el_deg, earth_ir, veh), (s.t_gas,), (jnp.ones_like(s.t_gas),))
    t_gas = s.t_gas + dt * q / (heat_capacity(n_air, veh) - dt * dq)
    lnp = equilibrium_lnp(s.lnp, n_air, t_gas, tprof, veh)
    day = el_deg > -4.242
    load = jnp.where(day, veh.load_day, veh.load_night) + down * power
    gain = jnp.where(day, solar_panel_power(el_deg, p), 0.0)
    charge = jnp.clip(s.charge + (gain - load) * dt / 3600.0, 0.0, veh.batt_wh)
    return s._replace(n_air=n_air, t_gas=t_gas, lnp=lnp, charge=charge), dp

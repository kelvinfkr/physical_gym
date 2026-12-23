# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Gradient model-predictive control through the JAX balloon: 24 h plans of the target pressure, optimised by Adam on
jax.grad of the expected station-keeping reward over posterior wind samples."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...core import fast

from . import balloon as B, solar
from . import grid as W

NK = 24  # hourly target knots
LO, HI = jnp.log(5200.0), jnp.log(13800.0)


class MpcParams(NamedTuple):
    """Settings of the planner; the tuned ones are in policies.MPC."""

    lr: float = 0.05
    iters: int = 25
    dt: float = 600.0  # s, planning step
    soft_km: float = 6.0  # smoothing of the 50 km edge
    margin_km: float = 5.0
    w_power: float = 0.02  # price of the pump duty (mean duty, reward units)
    gamma_h: float = 40.0  # discount time


def reward(d, soft, margin):
    """BLE reward 1 inside 50 km, 0.4 * 2^-((d-50)/100) outside, with a smooth edge."""
    a = jax.nn.sigmoid((50.0 - margin - d) / soft)
    return a + (1 - a) * 0.4 * 2.0 ** (-jnp.maximum(d - 50.0, 0.0) / 100.0)


def track(lnp, target):
    """Command of the on-board altitude loop: +1 vents (up), -1 pumps (down)."""
    return jnp.tanh((lnp - target) / 0.012)


def target_lnp(action):
    """Action of the training environment in [-1, 1] -> target ln p: +1 is the highest altitude (52 hPa), -1 the lowest (138 hPa)."""
    return HI + (LO - HI) * 0.5 * (jnp.clip(action, -1.0, 1.0) + 1.0)


def action_of(lnp):
    """Inverse of `target_lnp`."""
    return 2.0 * (lnp - HI) / (LO - HI) - 1.0


def sun_at(ep, x, y, h):
    """Solar elevation [deg] at (x, y) km from the station and hour h."""
    lat = ep.lat0 + y / W.KM
    lon = ep.lon0 + x / (W.KM * jnp.cos(jnp.radians(ep.lat0)))
    d = jnp.floor(h / 24.0)
    return solar.elevation(lat, lon, (ep.day + d, (h - 24.0 * d) * 3600.0))


def hours_to_sun(ep, h):
    """Hours until 30 min after sunrise at the station (0 by day), from local solar time."""
    lst = (h + ep.lon0 / 15.0) % 24.0
    return jnp.where((lst > 6.5) & (lst < 18.0), 0.0, (6.5 - lst) % 24.0)


def rollout_vertical(plan, s0, ep, now, veh, dt, x, y):
    """Target knots -> pressure at the start of every planning step, where plant and twin take the wind too, and pump duty."""
    n = int(24 * 3600 / dt)
    tk = (jnp.arange(n) + 0.5) * dt / 3600.0
    tgt = fast.interp(tk, jnp.arange(NK) + 0.5, plan)
    el = jax.vmap(lambda h: sun_at(ep, x, y, h))(now + tk)
    hs = jax.vmap(lambda h: hours_to_sun(ep, h))(now + tk)

    def f(s, u):
        a = track(s.lnp, u[0])
        r, _ = B.step_vertical(s, a, u[1], 235.0, ep.tprof, veh, dt, u[2])
        return r, (s.lnp, jnp.maximum(-a, 0.0))

    return jax.lax.scan(f, s0, (tgt, el, hs), unroll=4)[1]


def drift(lnps, S, x, y, cx, cy, dt):
    """Horizontal path in one sampled wind field [2, T, Z, Y, X]."""
    n = lnps.shape[0]
    tk = (jnp.arange(n) + 0.5) * dt / 3600.0

    def f(c, u):
        w = W.on_grid(S, c[0], c[1], u[0], u[1], cx, cy)
        c = (c[0] + w[0] * dt / 1000.0, c[1] + w[1] * dt / 1000.0)
        return c, jnp.hypot(*c)

    return jax.lax.scan(f, (x, y), (lnps, tk), unroll=12)[1]


def value(plan, s0, S, ep, now, veh, q, x, y, cx, cy):
    """Expected discounted service of a plan over the wind samples `S`, minus the price of pumping."""
    lnps, duty = rollout_vertical(plan, s0, ep, now, veh, q.dt, x, y)
    d = jax.vmap(lambda f: drift(lnps, f, x, y, cx, cy, q.dt))(S)
    r = reward(d, q.soft_km, q.margin_km)
    w = jnp.exp(-(jnp.arange(d.shape[1]) * q.dt / 3600.0) / q.gamma_h)
    return (r * w).sum(1).mean() / w.sum() - q.w_power * duty.mean()


def starts(prev, key):
    """Ten constant levels, the shifted previous plan, and four random staircases."""
    c = jnp.linspace(LO + 0.03, HI - 0.03, 10)[:, None] * jnp.ones((1, NK))
    k = jax.random.uniform(key, (4, 6), minval=LO, maxval=HI)
    return jnp.concatenate([c, prev[None], jnp.repeat(k, NK // 6, 1)])


def solve(prev, s0, S, ep, now, veh, q, x, y, cx, cy, key):
    """Returns the best plan [NK] (ln Pa) and its expected reward."""
    f = lambda z: value(LO + (HI - LO) * jax.nn.sigmoid(z), s0, S, ep, now, veh, q, x, y, cx, cy)
    P = jnp.clip((starts(prev, key) - LO) / (HI - LO), 0.02, 0.98)
    z = jnp.log(P / (1 - P))
    vg = jax.vmap(jax.value_and_grad(f))

    def it(c, i):
        z, m, v, bz, bv = c
        val, g = vg(z)
        g = jnp.nan_to_num(g)
        better = val > bv
        bz = jnp.where(better[:, None], z, bz)
        bv = jnp.maximum(val, bv)
        m = 0.8 * m + 0.2 * g
        v = 0.95 * v + 0.05 * g**2
        t = i + 1.0
        z = z + q.lr * 4.0 * (m / (1 - 0.8**t)) / (jnp.sqrt(v / (1 - 0.95**t)) + 1e-6)
        return (z, m, v, bz, bv), val.max()

    (z, _, _, bz, bv), hist = jax.lax.scan(
        it, (z, jnp.zeros_like(z), jnp.zeros_like(z), z, jnp.full(z.shape[0], -1e9)), jnp.arange(q.iters)
    )
    val = jax.vmap(f)(z)
    bz = jnp.where((val > bv)[:, None], z, bz)
    bv = jnp.maximum(val, bv)
    i = jnp.argmax(bv)
    return LO + (HI - LO) * jax.nn.sigmoid(bz[i]), bv[i], hist

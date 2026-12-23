# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The vehicle of the balloon twin by a network trained on its differential equations.

    env = pg.make("loon-balloon-pinn-v2")

Between two decisions (30 min) ballonet, gas and battery follow, with t in seconds,

    dn/dt = (down * pump - up * valve) / M_air                      n   air in the ballonet, mol
    C dT/dt = sun + earth - own radiation + convection               T   gas temperature, K
    dq/dt = (panels - load - down * pump power) / 3600               q   battery charge, Wh, between empty and full
    p from  rho_air(p) V(p, n, T) = mass    (algebraic)

`down` and `up` are the command tanh((ln p - target) / 0.012) behind the smoothed safety layers (superpressure, pressure band, battery reserve), as in
`envs/loon_balloon/balloon.py`. The twin takes three steps of 600 s with them; the network is their solution for any time inside the interval:

    (n, T, q)(s) = start + s * net(start, target, sun, vehicle, s),       s = time / 30 min.

The start holds exactly. The loss is the residual of the three equations, derivative in s by automatic differentiation; no trajectory
of the twin is used. Two events inside an interval have a jump in the right-hand side, the sun passing -4.24 deg and the jump of the night reserve at
18:00 solar time of the station. Their times are known beforehand, and max(s - s_event, 0) is an input, so the solution may have a kink exactly there.

Not learned, code of the twin: pressure from (n, T), solar geometry, winds and drift, sensors, reward, limits. Pump command and battery account of the
environment are those of the twin too, evaluated at the predicted states after 0, 10 and 20 min; the charge of the network only opens and closes the
battery gate inside its own solution. The sun is that of the start position for the whole interval; the twin moves it with the balloon.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...mbrl.common import adam_init, adam_update, mlp_apply, mlp_init
from ..loon_balloon import balloon as B, env as A, estimator as E, planner as M

HOURS = 0.5
SECONDS = 3600.0 * HOURS
SCALE = jnp.array([1000.0, 10.0, 200.0])             # mol, K, Wh
DARK = -4.242                                        # deg, below it the twin has no sun
THIRDS = (1 / 3, 2 / 3, 1.0)


class Sizes(NamedTuple):
    hidden: tuple = (256, 256, 256)


class Interval(NamedTuple):
    """Everything the equations of one interval depend on."""
    n: jax.Array
    T: jax.Array
    lnp: jax.Array
    charge: jax.Array
    target: jax.Array        # ln Pa
    tp: jax.Array            # [4] K, ambient temperature profile with its offset
    veh: jax.Array           # [4] log multipliers: pump, valve, helium, convection
    el: jax.Array            # [3] deg, sun at the start, middle and end of the interval, seen from the start position
    lst: jax.Array           # h, local solar time at the start


# ---- the equations ------------------------------------------------------------------------------------------------
def sun(iv: Interval, s):
    """Elevation during the interval: parabola through three values."""
    a, b, c = iv.el
    return a * (1 - s) * (1 - 2 * s) + 4 * b * s * (1 - s) + c * s * (2 * s - 1)


def night_hours(iv: Interval, s):
    z = jnp.zeros(())
    return M.hours_to_sun(E.Site(z, z, z, z), iv.lst + HOURS * s)


def pressure(iv: Interval, n, T, iters: int = 4):
    return B.equilibrium_lnp(iv.lnp, n, T, iv.tp, E.vehicle(iv.veh), iters=iters)


def base_power(iv: Interval, s, lnp):
    """W, solar panels minus the load without the pump."""
    v, el = E.VEH, sun(iv, s)
    return jnp.where(el > DARK, B.solar_panel_power(el, jnp.exp(lnp)) - v.load_day, -v.load_night)


def reserve(iv: Interval, s, charge):
    """Wh above what the coming night needs; the pump is switched off smoothly around zero."""
    v = E.VEH
    return charge - v.load_night * night_hours(iv, s) - 0.025 * v.batt_wh


def rates(iv: Interval, s, y):
    """d(n, T, q)/ds: the limit of `balloon.step_vertical` for small time steps, sun seen from the start position. Nothing flows out of an
    empty ballonet or an empty battery, nor into a full battery; the flow fades over the last 10 mol and 20 Wh, where the twin cuts it off, so that the
    right-hand side has no jump there."""
    n, T, charge = y
    veh, g = E.vehicle(iv.veh), B.smooth_gate
    lnp = pressure(iv, n, T)
    p, el = jnp.exp(lnp), sun(iv, s)
    v, dp = B.volume(p, veh.n_he + n, T, veh)
    pump, power, valve = B.acs_flow(p, dp, T, veh)
    a = M.track(lnp, iv.target)
    down = jnp.maximum(-a, 0.0) * g((veh.dp_max - 250.0 - dp) / 25.0) * g((dp - 250.0) / 25.0) * g(reserve(iv, s, charge) / 10.0) * g((14000.0 - p) / 60.0)
    up = jnp.maximum(a, 0.0) * g((p - 5000.0) / 60.0) * g((dp - 100.0) / 25.0)
    up = jnp.maximum(up, g((dp - (veh.dp_max - 150.0)) / 15.0))
    dn = (down * pump - up * valve) / B.M_AIR * SECONDS
    q = B.heat(T, v, p, B.t_ambient(lnp, iv.tp), el, 235.0, veh)
    dc = (base_power(iv, s, lnp) - down * power) * HOURS
    room = lambda x: jnp.clip(x, 0.0, 1.0)
    return jnp.stack([dn * jnp.where(dn < 0, room(n / 10.0), 1.0), q / B.heat_capacity(n, veh) * SECONDS,
                      dc * jnp.where(dc < 0, room(charge / 20.0), room((veh.batt_wh - charge) / 20.0))])


def inside(y):
    """The state with ballonet and battery inside their limits."""
    return jnp.stack([jnp.maximum(y[0], 0.0), y[1], jnp.clip(y[2], 0.0, E.VEH.batt_wh)])


def solve(iv: Interval, times, steps: int = 600):
    """Reference for the network: the same `rates` by explicit midpoint steps -> (n, T, q) at `times` (multiples of 1 / steps)."""
    h = 1.0 / steps
    y0 = inside(jnp.stack([iv.n, iv.T, iv.charge]))

    def f(y, i):
        half = inside(y + 0.5 * h * rates(iv, i * h, y))
        y = inside(y + h * rates(iv, (i + 0.5) * h, half))
        return y, y
    ys = jnp.concatenate([y0[None], jax.lax.scan(f, y0, jnp.arange(steps))[1]])
    return ys[jnp.round(jnp.asarray(times) * steps).astype(jnp.int32)]


# ---- the network --------------------------------------------------------------------------------------------------
def events(iv: Interval):
    """Times (0..1) of the switch of the sun and of the night reserve; 1 if there is none in this interval."""
    f0, f1 = sun(iv, 0.0) - DARK, sun(iv, 1.0) - DARK
    s = f0 / jnp.where(f0 == f1, 1.0, f0 - f1)
    for _ in range(3):                                # secant start, Newton on the parabola
        v, dv = jax.jvp(lambda x: sun(iv, x) - DARK, (s,), (jnp.ones_like(s),))
        s = s - v / jnp.where(dv == 0, 1.0, dv)
    s_sun = jnp.where((f0 > 0) != (f1 > 0), jnp.clip(s, 0.0, 1.0), 1.0)
    s_18 = (18.0 - iv.lst % 24.0) / HOURS
    return s_sun, jnp.where((s_18 > 0) & (s_18 < 1), s_18, 1.0)


def context(iv: Interval):
    """Dimensionless inputs that do not depend on the time inside the interval, and the times the time inputs refer to."""
    veh, V = E.vehicle(iv.veh), E.VEH
    y0 = jnp.stack([iv.n, iv.T, iv.charge])
    p = jnp.exp(iv.lnp)
    _, dp = B.volume(p, veh.n_he + iv.n, iv.T, veh)
    eps = 1e-4
    r0, r1 = rates(iv, eps, y0), rates(iv, 1.0 - eps, y0)
    # how fast the pressure moves at full flow, and when the target would be reached at that rate
    pump, _, valve = B.acs_flow(p, dp, iv.T, veh)
    F = lambda z, n: B._residual(z, n, iv.T, iv.tp, veh)               # the slope written out: `pressure` has a first derivative only
    Fz, Fn = jax.grad(F, (0, 1))(pressure(iv, iv.n, iv.T), iv.n)
    dz = -Fn / Fz
    gap = iv.target - iv.lnp
    speed = dz * jnp.where(gap > 0, pump, valve) / B.M_AIR * SECONDS
    eta = jnp.clip(jnp.abs(gap) / jnp.maximum(speed, 0.01), 0.0, 1.5)
    heat = lambda T: B.heat(T, veh.v0, p, B.t_ambient(iv.lnp, iv.tp), iv.el[1], 235.0, veh)
    q, dq = jax.jvp(heat, (iv.T,), (jnp.ones_like(iv.T),))
    lag = jnp.clip(-q / jnp.minimum(dq, -1.0), -40.0, 40.0)                       # K to the equilibrium in the middle of the interval
    nh0, nh1 = night_hours(iv, eps), night_hours(iv, 1.0 - eps)
    gain = jax.vmap(lambda u: base_power(iv, u, iv.lnp))(jnp.array([0.125, 0.375, 0.625, 0.875])).mean() * HOURS
    res = lambda h, c: (c - veh.load_night * h - 0.025 * veh.batt_wh)
    c1 = jnp.clip(iv.charge + gain, 0.0, V.batt_wh)                     # charge at the end if the pump stays off, an input only
    g = B.smooth_gate
    att = jax.vmap(lambda e: B.attenuation(e, p))(iv.el)
    s_sun, s_18 = events(iv)
    x = jnp.concatenate([
        jnp.stack([(iv.lnp - 9.05) / 0.3, (iv.target - 9.05) / 0.3, jnp.tanh(gap / 0.012), jnp.tanh(gap / 0.05), jnp.tanh(gap / 0.2), eta, speed,
                   (dp - 1200.0) / 800.0, jnp.tanh((dp - 250.0) / 100.0), jnp.tanh((dp - veh.dp_max + 200.0) / 100.0), (iv.n - 4500.0) / 2500.0,
                   (iv.T - 205.0) / 15.0, lag / 10.0, (B.t_ambient(iv.lnp, iv.tp) - 200.0) / 8.0, (B.t_ambient(iv.target, iv.tp) - 200.0) / 8.0,
                   iv.charge / V.batt_wh, g(res(nh0, iv.charge) / 10.0), g(res(nh1, c1) / 10.0), jnp.tanh(res(nh0, iv.charge) / 100.0), jnp.tanh(res(nh1, c1) / 100.0),
                   nh0 / 12.0, nh1 / 12.0, s_sun, s_18, gain / 200.0]),
        r0 / SCALE, r1 / SCALE, (iv.tp - 200.0) / 8.0, iv.veh / jnp.array([0.15, 0.1, 0.03, 0.2]), iv.el / 30.0, 2 * att - 1])
    return 5.0 * jnp.arcsinh(x / 5.0), (s_sun, s_18, eta)


def _time(s, ev):
    s_sun, s_18, eta = ev
    sp = lambda x: jax.nn.softplus(30.0 * x) / 30.0
    return jnp.stack([2 * s - 1, jnp.maximum(s - s_sun, 0.0) * 4, jnp.maximum(s - s_18, 0.0) * 4, jnp.exp(-s * 6), jnp.exp(-s * 20), sp(s - eta) * 4, jnp.tanh((s - eta) * 6), jnp.tanh((s - eta) * 25)])


N_IN = 25 + 6 + 4 + 4 + 3 + 3 + 8


def init(key, sizes: Sizes = Sizes()):
    return mlp_init(key, (N_IN, *sizes.hidden, 3), out_scale=0.1)


def _raw(net, iv, s, ctx):
    x, ev = ctx
    return jnp.stack([iv.n, iv.T, iv.charge]) + s * SCALE * mlp_apply(net, jnp.concatenate([x, _time(s, ev)]), jax.nn.silu)


def apply(net, iv: Interval, s, ctx=None):
    """(n, T, q) at one time s in 0..1, ballonet and battery inside their limits."""
    return inside(_raw(net, iv, s, context(iv) if ctx is None else ctx))


def residual(net, iv: Interval, s, ctx=None):
    """(derivative - right-hand side) of the three equations in units of SCALE, and the solution. The derivative is taken before the limits
    are applied: a prediction beyond a limit still feels the equation."""
    ctx = context(iv) if ctx is None else ctx
    y, dy = jax.jvp(lambda t: _raw(net, iv, t, ctx), (s,), (jnp.ones_like(s),))
    y = inside(y)
    return (dy - rates(iv, s, y)) / SCALE, y


# ---- training from the equations ----------------------------------------------------------------------------------
def sample(key, wide: float = 1.4) -> Interval:
    """A start of an interval written down, not simulated: any pressure in and slightly outside the band, gas between and beyond its day and night
    equilibrium, any charge, any target. Balloons about to burst, without superpressure, with an empty battery are all in it."""
    k = jax.random.split(key, 20)
    U, N = (lambda i, lo=0.0, hi=1.0, shape=(): jax.random.uniform(k[i], shape, minval=lo, maxval=hi)), (lambda i, shape=(): jax.random.normal(k[i], shape))
    clim = A.G.CLIMATE
    prior = jnp.array(E.PRIOR)
    veh, dT = wide * prior[:4] * N(0, (4,)), wide * prior[4] * N(1)
    tp = jnp.array(clim["t_mean"]) + 1.5 * jnp.array(clim["t_sd"]) * N(2, (4,)) + dT
    v = E.vehicle(veh)
    # where and when: the stations +- 4 deg, November (70 %) or any day; four in ten around sunrise or sunset
    st = jnp.asarray(A.STATIONS)[jax.random.randint(k[3], (), 0, len(A.STATIONS))]
    lat, lon = st[0] + U(4, -4, 4), st[1] + U(5, -4, 4)
    day = jnp.where(U(6) < 0.7, 18567.0 + jnp.floor(U(7) * 31), 18262.0 + jnp.floor(U(7) * 366))
    lst = jnp.where(U(8) < 0.4, jnp.where(U(9) < 0.5, U(10, 5.0, 7.0), U(10, 16.9, 18.9)), U(10, 0.0, 24.0))
    h = 6.0 + (lst - lon / 15.0 - 6.0) % 24.0 + 24.0 * (U(11) < 0.5)
    site = E.Site(lat, lon, day, tp)
    # the balloon sees the sun from where it is, the reserve runs on the clock of the station: half of the flights near it, half up to 2000 km away
    dx, dy = jnp.where(jax.random.uniform(jax.random.fold_in(k[5], 1)) < 0.5, 300.0, 2000.0) * jax.random.uniform(jax.random.fold_in(k[5], 2), (2,), minval=-1.0, maxval=1.0)
    el = jax.vmap(lambda s: M.sun_at(site, dx, dy, h + HOURS * s))(jnp.array([0.0, 0.5, 1.0]))
    lnp = jnp.log(jnp.where(U(12) < 0.85, U(13, 5000.0, 14100.0), U(13, 4600.0, 14900.0)))
    near = jnp.clip(lnp + 0.06 * N(14), M.LO, M.HI)
    target = jnp.where(U(15) < 0.45, near, U(16, M.LO, M.HI))
    e_T = jnp.where(U(17) < 0.3, M.sun_at(site, dx, dy, h - 1.0), el[0])           # gas that still remembers the sun of an hour ago
    T = B.gas_temperature_eq(lnp, B.t_ambient(lnp, tp), e_T, 235.0, v) + jnp.where(jax.random.uniform(jax.random.fold_in(k[18], 1)) < 0.15, 10.0, 3.0) * N(18)      # the wide ones reach both ends of the superpressure
    n = jnp.maximum(B.n_air_at(lnp, T, tp, v), 0.0)
    a, b = jax.random.split(k[19])
    u, full = jax.random.uniform(a), E.VEH.batt_wh
    edge = v.load_night * M.hours_to_sun(site, h + HOURS * jax.random.uniform(jax.random.fold_in(a, 1))) + 0.025 * full + 60.0 * jax.random.normal(b)
    c = jnp.clip(jnp.where(u < 0.6, full * jax.random.uniform(b), jnp.where(u < 0.85, edge, jnp.where(u < 0.95, full, 0.0))), 0.0, full)
    iv = Interval(n, T, lnp, c, target, tp, veh, el, h + lon / 15.0)
    return iv._replace(lnp=B.equilibrium_lnp(lnp, n, T, tp, v))


def near_burst(key, iv: Interval) -> Interval:
    """The same start with warmer gas, so that the superpressure is somewhere between 1900 Pa and just above the limit; unchanged if that takes more
    than 20 K. Such starts are one in 300 in `sample`, and there the emergency valve decides."""
    v = E.vehicle(iv.veh)
    p = jnp.exp(iv.lnp)
    _, dp = B.volume(p, v.n_he + iv.n, iv.T, v)
    T = iv.T * (p + jax.random.uniform(key, minval=1900.0, maxval=v.dp_max + 50.0)) / (p + dp)
    n = jnp.maximum(B.n_air_at(iv.lnp, T, iv.tp, v), 0.0)
    new = iv._replace(T=T, n=n, lnp=B.equilibrium_lnp(iv.lnp, n, T, iv.tp, v))
    return jax.tree.map(lambda a, b: jnp.where(jnp.abs(T - iv.T) < 20.0, a, b), new, iv)


def points(key, ev, m: int):
    """Times of the residual, strictly inside the interval: a third close to the start, the events or the arrival at the target, the others anywhere."""
    k1, k2, k3 = jax.random.split(key, 3)
    s = jax.random.uniform(k1, (m,))
    c = jnp.abs(jnp.stack([0.0, *ev])[jax.random.randint(k2, (m,), 0, 4)] + 0.05 * jax.random.normal(k3, (m,)))
    return jnp.clip(jnp.where((jnp.arange(m) % 3 == 0) & (c < 1), c, s), 1e-6, 1 - 1e-6)


class FitConfig(NamedTuple):
    sizes: Sizes = Sizes()
    iterations: int = 100_000
    batch: int = 4096
    points: int = 9
    lr: float = 1e-3
    stiff: float = 1.0             # power of the weight 1 / (1 + rate of return): where a gate pulls n back fast, a residual does little harm


def own_rates(iv, s, y):
    """Derivative of each equation with respect to its own unknown, per interval; negative: it returns to its solution."""
    return jnp.stack([jax.jvp(lambda z: rates(iv, s, z)[i], (y,), (jnp.zeros(3).at[i].set(1.0),))[1] for i in range(3)])


PARTS = 100


def fit_start(cfg: FitConfig, key):
    """(network, its running average, optimiser) before the first iteration."""
    net = init(jax.random.fold_in(key, 0), cfg.sizes)
    return net, net, adam_init(net)


def fit_part(cfg: FitConfig, key, carry, part):
    """One of the PARTS equal parts of a training run -> (carry, mean loss). The same whether or not the run was interrupted in between. The network to
    use in the end is the average, `carry[1]`."""
    weight = jnp.array([1.0, 1.0, 0.5])

    def one(net, key):
        a, b = jax.random.split(key)
        iv = sample(a)
        k1, k2 = jax.random.split(jax.random.fold_in(a, 1))
        iv = jax.lax.stop_gradient(jax.tree.map(lambda x, y: jnp.where(jax.random.uniform(k1) < 0.1, x, y), near_burst(k2, iv), iv))
        ctx = jax.lax.stop_gradient(context(iv))
        s = points(b, ctx[1], cfg.points)

        def at(s):
            r, y = residual(net, iv, s, ctx)
            y0 = jax.lax.stop_gradient(y)
            w = (1.0 + jnp.maximum(-own_rates(iv, s, y0), 0.0)) ** -cfg.stiff
            r = r * jax.lax.stop_gradient(jnp.nan_to_num(w)) * 100.0                                  # unit: 1 % of SCALE, about 10 Pa and 0.1 K
            return (weight * (jnp.sqrt(1.0 + r * r) - 1.0)).sum()
        return jax.vmap(at)(s).mean()

    def update(c, x):
        net, avg, opt = c
        it, key = x
        l, g = jax.value_and_grad(lambda n: jax.vmap(lambda k: one(n, k))(jax.random.split(key, cfg.batch)).mean())(net)
        g = jax.tree.map(jnp.nan_to_num, g)
        lr = cfg.lr * jnp.minimum(1.0, (it + 1) / 500.0) * (0.5 * (1 + jnp.cos(jnp.pi * it / cfg.iterations)) * 0.999 + 0.001)
        net, opt, _ = adam_update(net, g, opt, lr, b1=0.9, b2=0.99, max_grad_norm=10.0)
        return (net, jax.tree.map(lambda a, b: a + 0.002 * (b - a), avg, net), opt), l

    n = max(cfg.iterations // PARTS, 1)
    its = part * n + jnp.arange(n)
    carry, l = jax.lax.scan(update, carry, (its, jax.vmap(lambda i: jax.random.fold_in(jax.random.fold_in(key, 1), i))(its)))
    return carry, l.mean()


def train(iterations: int = 100_000, seed: int = 0, sizes: Sizes = Sizes(), checkpoint=None, **kw):
    """-> (net, sizes, about). `checkpoint`: a file from which an interrupted run of the same settings and seed goes on."""
    import os
    import pickle
    cfg, key, curve = FitConfig(sizes=sizes, iterations=iterations, **kw), jax.random.PRNGKey(seed), []
    same = (tuple(cfg), seed)
    carry = jax.jit(lambda k: fit_start(cfg, k))(key)
    if checkpoint and os.path.exists(checkpoint):
        with open(checkpoint, "rb") as f:
            was, carry, curve = pickle.load(f)
        if was != same:
            raise ValueError(f"{checkpoint} belongs to another run: {was}, not {same}")
    part = jax.jit(lambda c, i: fit_part(cfg, key, c, i))
    for i in range(len(curve), PARTS):
        carry, l = part(carry, jnp.int32(i))
        curve.append(float(l))
        if checkpoint and i % 5 == 4:
            with open(f"{checkpoint}.tmp", "wb") as f:
                pickle.dump((same, jax.device_get(carry), curve), f)
            os.replace(f"{checkpoint}.tmp", checkpoint)
    return carry[1], sizes, {"twin": "loon-balloon-twin-v2", "loss": "equation", "iterations": iterations, "seed": seed, "twin_steps": 0,
                             "stiff": cfg.stiff, "batch": cfg.batch, "points": cfg.points, "last_loss": curve[-1], "loss_curve": [round(x, 4) for x in curve], **kw}


# ---- the environment ----------------------------------------------------------------------------------------------
def interval(env, s, target) -> Interval:
    """The interval that starts at state `s` of the environment."""
    now, site = E.START_H + E.STEP_H * s.t, E.Site(*s.station, s.day, s.tprof)
    el = jax.vmap(lambda u: M.sun_at(site, s.b.x, s.b.y, now + HOURS * u))(jnp.array([0.0, 0.5, 1.0]))
    # a reset may ask for less air than none; the twin empties the ballonet in its first step
    n = jnp.maximum(s.b.n_air, 0.0)
    lnp = jnp.where(s.b.n_air < 0, B.equilibrium_lnp(s.b.lnp, n, s.b.t_gas, s.tprof + s.dT, E.vehicle(s.veh)), s.b.lnp)
    return Interval(n, s.b.t_gas, lnp, s.b.charge, target, s.tprof + s.dT, s.veh, el, now + s.station[1] / 15.0)


def environment(solution, check=None):
    """The class of the twin with `solution(interval) -> [3, 3]`, (n, T, q) after 10, 20 and 30 min, in place of its three time steps."""

    class LoonPinnEnv(A.LoonBalloonEnv):
        is_surrogate = True

        def equation_residual(self, state, action, key=None, params=None):
            """What the network leaves over in its three equations in this step: the largest, see `LIMIT`. Mostly the battery: it says little about the pressure."""
            return check(interval(self, state, M.target_lnp(jnp.asarray(action).reshape(()))))

        def step(self, state, action, key, params):
            # the step of the twin line by line; tests compare the two
            s = state
            k1, k2 = jax.random.split(key)
            now = E.START_H + E.STEP_H * s.t
            tgt = M.target_lnp(jnp.asarray(action).reshape(()))
            v = E.vehicle(s.veh)
            site = E.Site(*s.station, s.day, s.tprof)
            iv = interval(self, s, tgt)
            y = solution(iv)
            n, T = jnp.maximum(y[:, 0], 0.0), y[:, 1]
            lnps = jax.vmap(lambda n, T: pressure(iv, n, T))(n, T)
            z = jnp.concatenate([s.b.lnp[None], lnps])                 # at 0, 10, 20, 30 min
            asked = M.track(z[:3], tgt)                                # the command at the start of each third, as the twin counts it
            ns, Ts = jnp.concatenate([s.b.n_air[None], n]), jnp.concatenate([s.b.t_gas[None], T])
            dps = jax.vmap(lambda z, n, T: B.volume(jnp.exp(z), v.n_he + n, T, v)[1])(z, ns, Ts)
            dt = self.sub_s

            def sub(c, j):                                             # drift and battery account of the twin, from the predicted state
                x, yy, q = c
                h = now + (j + 0.5) * dt / 3600.0
                w = self.truth(s, x, yy, z[j], h)
                q = B.step_vertical(B.State(ns[j], Ts[j], q, z[j], x, yy), asked[j], M.sun_at(site, x, yy, h), 235.0, iv.tp, v, dt,
                                    M.hours_to_sun(site, h))[0].charge
                c = (x + w[0] * dt / 1000.0, yy + w[1] * dt / 1000.0, q)
                return c, (*c, w)

            (x, yy, q), (xs, ys, ch, ws) = jax.lax.scan(sub, (s.b.x, s.b.y, s.b.charge), jnp.arange(3))
            d = jnp.hypot(xs, ys + 1e-6)
            duty = jnp.maximum(-asked, 0.0).mean()
            sun = jax.vmap(lambda j: M.hours_to_sun(site, now + (j + 0.5) * dt / 3600.0))(jnp.arange(3))
            used = B.mean_pump_run(jnp.maximum(-asked, 0.0), z[:3], dps[:3], jnp.concatenate([s.b.charge[None], ch[:-1]]), v, sun)
            s = s._replace(b=B.State(n[2], T[2], q, z[3], x, yy), dp=dps[3], target=tgt, t=s.t + 1)
            s = s._replace(wind=self._gps_wind(ws.mean(0), k1))
            service, pump = A.service_value(d, self.smooth_edge_km).mean(), self.W_PUMP * duty
            viol = dict(
                burst=(dps > v.dp_max).any(),
                battery_empty=(ch <= 0.0).any(),
                zero_pressure=(dps < 0.0).any(),
                altitude_band=((lnps < jnp.log(A.P_LO)) | (lnps > jnp.log(A.P_HI))).any(),
            )
            lost = viol["burst"] | viol["battery_empty"]
            over = s.t >= params.horizon
            bad = jnp.zeros(()) if check is None else jax.lax.stop_gradient(check(iv))
            info = dict(
                truncated=over & ~lost,
                converged=bad < LIMIT,
                costs=dict(lost_service=1.0 - service, pump=pump),
                violations=viol,
                lost=lost,
                in_circle=(d < A.RADIUS_KM).mean(),
                distance_km=d[-1],
                pressure_hpa=jnp.exp(z[3]) / 100.0,
                superpressure_max_pa=dps.max(),
                charge=q / E.VEH.batt_wh,
                pump_duty=duty,
                pump_duty_used=used,
                track_km=jnp.stack([x, yy]),
            )
            s, o = self._read(s, k2, action)
            return s, o, service - pump, lost | over, info

    LoonPinnEnv.__module__ = A.__name__                                # planners find the model of the balloon through the module of the environment
    return LoonPinnEnv


LIMIT = 0.10
"""`info["converged"]`: largest residual of the three equations at 10, 20 and 30 min below this, in units of 1000 mol, 10 K and 200 Wh per interval,
each divided by one plus the rate at which that unknown returns to its solution, so that it reads roughly as an error (0.01 is about 10 Pa, 0.1 K or
2 Wh). It is a warning, not a bound: errors that grow by themselves, and peaks between the three times, can be larger than it says."""


def doubt(net, iv: Interval, ctx=None):
    """The size of the residual as `equation_residual` reports it: that of the solution as it is used, inside the limits of ballonet and battery."""
    ctx = context(iv) if ctx is None else ctx

    def at(s):
        y, dy = jax.jvp(lambda t: apply(net, iv, t, ctx), (s,), (jnp.ones_like(s),))
        r = (dy - rates(iv, s, y)) / SCALE
        return jnp.max(jnp.abs(r) / (1.0 + jnp.maximum(-own_rates(iv, s, y), 0.0)))
    return jax.vmap(at)(jnp.array(THIRDS) - 1e-3).max()

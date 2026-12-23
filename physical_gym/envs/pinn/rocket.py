# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""A network that flies one control period (0.1 s) of ``rocket-landing-twin-v2`` in one evaluation instead of 5 Runge-Kutta substeps.

What it learns: the mean specific force, angular acceleration and slosh acceleration from the start of the period to a time t, in body axes, once for the
velocities and once for the displacements. ``move`` turns these 16 numbers into the state at t, so the initial values and the unit norm of the quaternion hold
for any weights. Propellant, engine (ignition, cut-off, tanks running dry), gimbal and fins follow in closed form. Wind walk, autopilot, instruments, search for
the deck and costs are the twin's own code. Heading and position (other than height) are not inputs, because the forces do not depend on them.

Loss (``residual``): the path of the network as a function of time is differentiated by automatic differentiation and inserted into the twin's equations of motion;
what is left over is the loss. No solved step is needed, and none is used.

``output`` "mean": the network gives the means. "correction": it gives their difference from the right-hand side at the start of the period, which then has
to be evaluated once.
"""
from __future__ import annotations

import types
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...mbrl.common import mlp_apply, mlp_init
from ..rocket_landing import env as A
from ..rocket_landing import jax_core as jc

DT, SUB = 0.1, 0.02                                   # one period; the twin's substep, which its ignition clock and its search for the deck use
OFF, DECAY = 0.02, 0.1                                # the twin's engine burns above this throttle; time constant of its shutdown, s
ACT = {"silu": jax.nn.silu, "tanh": jnp.tanh, "gelu": jax.nn.gelu}
CONVERGED = 0.5                                       # ``info["converged"]``: residual of the equations at the end of the period below this


class Sizes(NamedTuple):
    hidden: tuple = (256, 256)
    act: str = "silu"
    output: str = "correction"


class Period(NamedTuple):
    """One control period, everything the forces depend on. ``y``: the 30 numbers of the twin; ``delay``: the engine lights this long after the start."""
    y: jax.Array
    u: tuple              # jax_core.Ctrl
    hid: tuple            # jax_core.Hidden
    wind: jax.Array       # mean over the period
    delay: jax.Array


def lag(x, c, tau, rate, t):
    """x' = clip((c - x) / tau, -rate, rate) -> (x(t), integral of x from 0 to t)."""
    d = c - x
    far = jnp.maximum(jnp.abs(d) - rate * tau, 0.0)
    t1 = jnp.minimum(far / rate, t)                             # time at the rate limit
    s = jnp.sign(d) * rate
    x1, rest = x + s * t1, t - t1
    rise = -jnp.expm1(-rest / tau)
    return x1 + (c - x1) * rise, x * t1 + 0.5 * s * t1 * t1 + c * rest + (x1 - c) * tau * rise


def turn(q, v):
    """Attitude q turned by the small body rotation vector v."""
    t = jnp.sum(v * v)
    p = jnp.concatenate([(1.0 - t / 8.0 + t * t / 384.0)[None], v * (0.5 - t / 48.0)])
    q = jc.quat_mul(q, p)
    return q / jnp.sqrt(jnp.sum(q * q))


def supply(p: Period, veh):
    """Seconds of full throttle until the first tank is empty."""
    share = veh.of_ratio / (1.0 + veh.of_ratio)
    return jnp.maximum(jnp.minimum(p.y[13] / share, p.y[14] / (1.0 - share)), 0.0) / veh.mdot_full


def engine(p: Period, veh):
    """The twin's engine in closed form -> function of t: (throttle, integral of the throttle that burns propellant, integral of the throttle that gives thrust).

    As in the twin: it burns only above OFF; without command or propellant the throttle decays with DECAY, and a dry engine still gives thrust while it does; in
    the substep in which it is lit the throttle builds up from the start of the substep at a rate scaled by the lit part."""
    x, tau = p.y[23], veh.tau_throttle
    c, room = jnp.clip(p.u.throttle, veh.throttle_min, 1.0), supply(p, veh)

    def dying(x, t):                                           # no command, or no propellant
        t1 = jnp.minimum(t, DECAY * jnp.log(jnp.maximum(x, OFF) / OFF))
        return x * jnp.exp(-t / DECAY), -x * DECAY * jnp.expm1(-t1 / DECAY)
    a = jnp.floor(p.delay / SUB + 1e-4) * SUB
    on = jnp.clip(1.0 - (p.delay - a) / SUB, 1e-4, 1.0)
    first = jnp.where(x < OFF, tau * jnp.log((c - x) / (c - OFF)), 0.0)

    def run(t):                                                # lit, propellant for ever
        part = jnp.clip(t - a, 0.0, SUB) * on
        s = part + jnp.maximum(t - a - SUB, 0.0)
        whole = lambda s: c * s + (x - c) * -tau * jnp.expm1(-s / tau)
        burn = lambda s: jnp.maximum(whole(jnp.maximum(s, first)) - whole(first), 0.0)
        return x + (x - c) * jnp.expm1(-s / tau), burn(part) / on + burn(s) - burn(part) + jnp.where(x < OFF, 0.0, x) * jnp.minimum(t, a)
    dry = run(DT)[1] > room
    te = jnp.asarray(DT, x.dtype)
    for i in range(6):                                         # time at which the first tank is empty, by Newton's method; the last pass carries the derivative
        v, b = run(jax.lax.stop_gradient(te))
        te = jnp.clip(jax.lax.stop_gradient(te) - (b - room) / jnp.maximum(jax.lax.stop_gradient(v), OFF), 0.0, DT)
    go = (p.u.throttle > 0.0) & (room > 0.0)

    def at(t):
        t1 = jnp.where(dry, jnp.minimum(t, te), t)
        v, b = run(t1)
        v2, more = dying(v, t - t1)
        w, off = dying(x, t)
        return tuple(jnp.where(go, i, j) for i, j in ((v2, w), (jnp.minimum(b, room), jnp.minimum(off, room)), (b + more, off)))
    return at


def actuators(p: Period, veh, t, eng=None):
    """(throttle, gimbal x 2, fins x 4) at time t, their integrals from 0 to t (throttle: what gives thrust), and the integral of the throttle that burns propellant."""
    y, u = p.y, p.u
    thr, fuel, push = (eng or engine(p, veh))(t)
    gim = lag(y[24:26], jnp.clip(u.gimbal, -veh.gimbal_max, veh.gimbal_max), veh.tau_gimbal, veh.gimbal_rate, t)
    fin = lag(y[26:30], jnp.clip(u.fins, -veh.fin_max, veh.fin_max), veh.tau_fin, veh.fin_rate, t)
    return tuple(jnp.concatenate([a[None], b, c]) for a, b, c in zip((thr, push), gim, fin)) + (fuel,)


def average(p: Period, whole, t):
    """Means of the actuators from 0 to t; at t = 0 their values."""
    zero = jnp.asarray(t) == 0.0
    return jnp.where(zero, p.y[23:30].at[0].multiply(p.y[23] > OFF), whole / jnp.where(zero, 1.0, t))


def sloshes(p: Period, veh, model):
    """The twin moves the propellant only while more than 1 kg of it takes part."""
    return jc.mass_properties(veh, jnp.maximum(p.y[13], 0.0), jnp.maximum(p.y[14], 0.0), model.slosh_rp1)[5][1] > 1.0


def _whole(p, veh, model, t, pos, vel, q, om, slosh, eng):
    """The 30 numbers of the twin from the 19 that the forces move; propellant and actuators in closed form."""
    y = p.y
    act, _, fuel = actuators(p, veh, t, eng)
    share = veh.of_ratio / (1.0 + veh.of_ratio)
    return jnp.concatenate([pos, vel, q, om, jnp.maximum(y[13:15] - veh.mdot_full * fuel * jnp.stack([share, 1.0 - share]), 0.0),
                            jnp.where(sloshes(p, veh, model), slosh, y[15:19]), y[19:23], act])


def move(p: Period, m, veh, t, model=None, eng=None):
    """The state at time t. ``m``: means from 0 to t of the specific force (3), the angular acceleration (3) and the slosh acceleration (2), which give the velocities;
    then, if there are 16, the same 8 for the displacements, x(t) = x0 + t v0 + t^2/2 m2. With 8 numbers both are the same: accelerations that do not change."""
    y, f, w, s = p.y, m[:3], m[3:6], m[6:8]
    f2, w2, s2 = (m[8:11], m[11:14], m[14:16]) if m.shape[0] == 16 else (f, w, s)
    om, h = y[10:13], 0.5 * t * t
    rot = jc.quat_to_mat(turn(y[6:10], 0.5 * t * (om + 0.25 * t * w)))
    g = jnp.stack([0.0 * y[2], 0.0 * y[2], jc.gravity(y[2])])
    return _whole(p, veh, model or jc.TWIN, t, y[:3] + t * y[3:6] + h * (rot @ f2 - g), y[3:6] + t * (rot @ f - g), turn(y[6:10], t * om + h * w2), om + t * w,
                  jnp.concatenate([y[15:17] + t * y[17:19] + h * s2, y[17:19] + t * s]), eng)


def between(p: Period, m, veh, model):
    """The path from the start of the period to the end that the 16 means describe -> function of t: the cubic that has position and velocity right at both ends,
    in the same way for the rotation and the slosh. Propellant and actuators in closed form."""
    y, eng = p.y, engine(p, veh)
    y1 = move(p, m, veh, DT, model, eng)

    def cubic(x0, v0, x1, v1, t):
        s = t / DT
        a, b = 3.0 * (x1 - x0) - DT * (2.0 * v0 + v1), 2.0 * (x0 - x1) + DT * (v0 + v1)
        return x0 + s * (DT * v0 + s * (a + s * b)), v0 + s * (2.0 * a + 3.0 * s * b) / DT

    def at(t):
        d, v = cubic(jnp.zeros(3, y.dtype), y[3:6], y1[:3] - y[:3], y1[3:6], t)
        e, om = cubic(jnp.zeros(3, y.dtype), y[10:13], DT * y[10:13] + 0.5 * DT * DT * m[11:14], y1[10:13], t)
        return _whole(p, veh, model, t, y[:3] + d, v, turn(y[6:10], e), om, jnp.concatenate(cubic(y[15:17], y[17:19], y1[15:17], y1[17:19], t)), eng)
    return at, y1


def rates(p: Period, y, veh, model):
    """(specific force, angular acceleration, slosh acceleration) in body axes from the twin's right-hand side at state y."""
    dy, d = jc.deriv(model, veh, p.hid, y, p.u, p.wind)
    return jnp.concatenate([d["f_spec"], dy[10:13], dy[17:19]])


def _view(p: Period, veh, model, t=DT):
    """Inputs of the network for the means from 0 to t, 57 numbers of order one, and the natural size of its first 8 outputs; the other 8 have the same."""
    y, u, hid = p.y, p.u, p.hid
    rot = jc.quat_to_mat(y[6:10])
    _, pres, rho, a = jc.isa(y[2])
    rho = rho * (1.0 + hid.drho)
    va = rot.T @ (y[3:6] - jnp.append(p.wind, 0.0))
    speed = jnp.sqrt(jnp.sum(va * va) + 1e-6)
    m, _, s_r, i_t, i_z, lox, _ = jc.mass_properties(veh, jnp.maximum(y[13], 0.0), jnp.maximum(y[14], 0.0), model.slosh_rp1)
    drag = 0.5 * rho * speed * speed * veh.area / m                                   # m/s2
    a1, whole, _ = actuators(p, veh, t)
    mean = average(p, whole, t)
    thrust = jnp.maximum(hid.k_thrust * mean[0] * veh.f_vac - pres * veh.nozzle_exit_area, 0.0) / m
    om, side = y[10:13], va[:2] / speed
    w2 = lox[2] * jnp.maximum(thrust + drag, 0.3)
    spring = w2 * jnp.sqrt(jnp.sum(y[15:17] ** 2) + 1e-6) + 0.16 * jnp.sqrt(w2 * jnp.sum(y[17:19] ** 2) + 1e-6)             # slosh far from rest
    across = jnp.sqrt(jnp.sum(side ** 2) + 1e-6) + 20.0 * jnp.sqrt(jnp.sum(om[:2] ** 2) + 1e-8) / (speed + 5.0)              # flow from the side, turning included
    side_f = 0.2 + (0.3 + 4.0 * across) * drag + 0.1 * thrust + 0.3 * spring
    size = jnp.stack([4.0 * side_f, 4.0 * side_f, 1.0 + 1.5 * drag + thrust, 2.0 * side_f * m * 15.0 / i_t, 2.0 * side_f * m * 15.0 / i_t,
                      0.4 + 0.2 * drag * m / i_z, 3.0 * side_f + w2 + spring, 3.0 * side_f + w2 + spring])
    x = jnp.concatenate([
        side, jnp.tanh(side / 0.05), jnp.tanh(va[2:3] / 5.0), va[2:3] / speed,
        jnp.stack([speed / a / 3.0, speed / 500.0, drag / 20.0, jnp.log1p(drag), thrust / 30.0, jnp.log(hid.k_ca) * 4.0, jnp.log(hid.k_cn) * 4.0,
                   s_r / 10.0 - 1.5, m / 3e4 - 1.0, i_t / 5e6 - 1.0, w2 / 3.0, y[23], mean[0], a1[0], jnp.asarray(t, y.dtype) / DT, jnp.log(hid.k_thrust) / 0.025, jnp.minimum(supply(p, veh) / DT, 1.0)]),
        y[24:26] * 10.0, mean[1:3] * 10.0, y[26:30] * 5.0, mean[3:7] * 5.0, om * 3.0, jnp.tanh(om / 0.03), 47.0 * om[:2] / (speed + 5.0),
        jnp.arcsinh(y[15:19] / 0.3), jnp.tanh(y[15:19] / 0.03), rot[2], u.rcs])
    return x, size


def init(key, how: Sizes, n_in: int = 0):
    n_in = n_in or 57
    return mlp_init(key, (n_in, *how.hidden, 16), 0.1 if how.output == "correction" else 0.5)


def means(net, how: Sizes, p: Period, veh, model, t=DT):
    """-> (the 16 numbers of ``move`` for the time from 0 to t, their natural size)"""
    x, size = _view(p, veh, model, t)
    size = jnp.concatenate([size, size])
    out = mlp_apply(net, x, ACT[how.act])
    if how.output == "correction":
        start = p.y.at[23:30].set(average(p, actuators(p, veh, t)[1], t))                # lags are fast: take their mean, not their first value
        first = rates(p, start, veh, model)
        return jnp.concatenate([first, first]) + 0.1 * size * out, size
    return size * out, size


def residual(net, how: Sizes, p: Period, t, veh, model):
    """What the path of the network leaves over in the twin's equations of motion at time t of the period, by automatic differentiation in time, 16 numbers: d/dt of
    velocity, body rate and slosh velocity minus the twin's right-hand side at the state reached, in body axes, divided by the natural size of each; then d/dt of
    position, attitude and slosh minus the velocities, divided by the natural size times 0.1 s. Propellant and actuators are solved in closed form."""
    t = jnp.asarray(t, p.y.dtype)
    y, dy = jax.jvp(lambda t: move(p, means(net, how, p, veh, model, t)[0], veh, t, model), (t,), (jnp.ones_like(t),))
    d = dy - jc.deriv(model, veh, p.hid, y, p.u, p.wind)[0]
    back = jc.quat_to_mat(y[6:10]).T
    spin = 2.0 * jc.quat_mul(y[6:10] * jnp.array([1.0, -1.0, -1.0, -1.0]), dy[6:10])[1:] - y[10:13]
    size = _view(p, veh, model, t)[1]
    return jnp.concatenate([back @ d[3:6], d[10:13], d[17:19], back @ d[:3] / DT, spin / DT, d[15:17] / DT]) / jnp.concatenate([size, size])


def fly(net, how: Sizes, note=None):
    """The flight by the network. ``note``: called with the residual at the end of the period."""
    def solve(p, veh, model):
        with jax.default_matmul_precision("highest"):                    # recent GPUs otherwise multiply in a reduced format
            if note is not None:
                note(jnp.max(jnp.abs(residual(net, how, p, DT, veh, model))))
            return means(net, how, p, veh, model)[0]
    return flight(solve)


def flight(mean_of):
    """Replacement for ``jax_core.fly_interval`` and ``fly_interval_smooth`` (twin only: fixed deck, walking wind) from ``mean_of(period, veh, model)``.

    The deck is looked for at the ends of the twin's substeps: as in the twin ``fly_interval`` returns the state after the substep in which it was reached,
    up to 0.02 s late, while ``fly_interval_smooth`` interpolates inside that substep."""
    def interval(model, veh, plat, hid, w10, wind_mean_fn, sea, y, gust, t, u, dt, noise, t_on=None):
        n = noise.shape[0]
        # the twin's own walk of the wind from the same draws, at the vertical speed of the start; the forces see the mean of its five values
        h = dt / n
        gusts = jax.lax.scan(lambda g, z: (jc.walk_step(g, y[5] * h, h, z),) * 2, gust, noise)[1]
        wind = (jax.vmap(wind_mean_fn)(y[2] + jnp.arange(n, dtype=y.dtype) * h * y[5]) + gusts).mean(0)
        delay = jnp.zeros((), y.dtype) if t_on is None else jnp.clip(t_on - t, 0.0, dt)
        p = Period(y, u, hid, wind, delay)
        m = mean_of(p, veh, model)
        clear = (lambda yy, tt: jc.lowest_foot(veh, plat, sea, yy, jc.mass_properties(veh, *jnp.maximum(yy[13:15], 0.0), model.slosh_rp1)[2], tt)) if t_on is None else (lambda yy, tt: jnp.min(jc._clear(veh, plat, sea, yy, tt, model)))
        at, y1 = between(p, m, veh, model)
        ys = [y] + [at(dt * (i + 1) / n) for i in range(n - 1)] + [y1]
        c = jnp.stack([clear(yy, t + dt * i / n) for i, yy in enumerate(ys)])
        down = c[1:] <= 0.0
        hit, i = jnp.any(down), jnp.argmax(down)
        ya, yb, c0, c1 = jnp.stack(ys)[i], jnp.stack(ys)[i + 1], jnp.maximum(c[i], 0.0), c[i + 1]
        f = jnp.where(hit, 1.0 if t_on is None else c0 / jnp.where(hit, c0 - c1 + 1e-6, 1.0), 1.0)
        yc = ya + f * (yb - ya)
        yc = yc.at[6:10].divide(jnp.sqrt(jnp.sum(yc[6:10] ** 2)))
        return jnp.where(hit, yc, ys[-1]), jnp.where(hit, gusts[jnp.minimum(i, n - 1)], gusts[-1]), t + jnp.where(hit, (i + f) / n, 1.0) * dt, hit

    return interval


def surrogate_env(net, how: Sizes = Sizes(), **kw):
    """The twin with the flight of the network; spaces, costs, autopilot and instruments are the same code."""

    def fly_one(self, state, action, key, params):
        left = []
        f = fly(net, how, left.append)
        core = types.SimpleNamespace(**{**vars(jc), "fly_interval": f, "fly_interval_smooth": f})
        # the environment's own ``step`` with another ``jc``: nothing is copied, so nothing can drift apart
        s, o, r, d, info = types.FunctionType(A.RocketLandingEnv.step.__code__, {**vars(A), "jc": core}, "step")(self, state, action, key, params)
        return (s, o, r, d, dict(info, converged=left[0] < CONVERGED)), left[0]

    def equation_residual(self, state, action, key, params):
        """What the network leaves over in the equations at the end of this step: largest of 16 entries, each in units of the natural size of the force."""
        return fly_one(self, state, action, key, params)[1]

    def step(self, state, action, key, params):
        return fly_one(self, state, action, key, params)[0]
    return type("RocketPinnEnv", (A.RocketLandingEnv,), {"step": step, "equation_residual": equation_residual, "is_surrogate": True, "__module__": A.__name__})(role="twin", **kw)

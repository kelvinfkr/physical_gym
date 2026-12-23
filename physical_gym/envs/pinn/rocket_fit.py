# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Training of the rocket network on the equations of motion of the twin (``rocket.residual``). The start states are written down, not simulated: no step of the twin
is used."""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...mbrl.common import adam_init, adam_update
from ..rocket_landing import jax_core as jc
from ..rocket_landing import params as P
from .rocket import DT, Period, Sizes, init, residual


def descent(h):
    """Speed at height h of a vehicle of nominal mass that enters at 1,250 m/s and only drag slows down (Allen and Eggers' closed form, constant drag coefficient 1.2,
    exponential atmosphere with a scale height of 7 km). It sets the range of the training speeds, nothing else; no simulated flight went into it."""
    p = P.default_params()
    beta = (p.veh.m_dry + p.scn.m_prop0) / (1.2 * p.veh.area)
    return 1250.0 * jnp.exp(-jc.isa(h)[2] * 7000.0 / (2.0 * beta))


def sample(key) -> Period:
    """A period drawn from wide independent ranges. No step of the twin is used. About a third of the draws are flights that have gone wrong: climbing or
    falling in any direction, turned away from the flow, tumbling, tanks empty, propellant far out of place."""
    veh = P.Vehicle()
    k = jax.random.split(key, 38)
    n = lambda i, *s: jax.random.normal(k[i], s)
    u = lambda i, a, b, *s: jax.random.uniform(k[i], s, jnp.float32, a, b)
    lu = lambda i, a, b: jnp.exp(u(i, math.log(a), math.log(b)))
    pick = lambda i, share: u(i, 0.0, 1.0) < share
    unit = lambda v: v / jnp.sqrt(jnp.sum(v * v) + 1e-9)
    wild = pick(24, 0.35)
    h = lu(0, 8.0, 42000.0)
    fall = descent(h)
    speed = fall * u(1, 0.0, 1.3) ** jnp.where(pick(2, 0.5), 1.0, 0.3)
    speed = jnp.where(wild & pick(2, 0.6), lu(1, 3.0, 350.0), speed)
    az, down = u(3, 0.0, 2 * math.pi), jnp.minimum(jnp.abs(0.25 * n(4)), 1.0)
    d = jnp.stack([jnp.sin(down) * jnp.cos(az), jnp.sin(down) * jnp.sin(az), -jnp.cos(down)])
    d = jnp.where(wild, unit(n(25, 3)), d)
    w = jnp.clip((speed - 20.0) / 40.0, 0.0, 1.0)
    axis = -w * d + (1.0 - w) * jnp.array([0.0, 0.0, 1.0])
    axis = jnp.where(wild, jnp.where(pick(26, 0.4), axis, jnp.where(pick(26, 0.7), d, unit(n(27, 3)))), axis)
    axis = axis + n(5, 3) * jnp.where(wild, 0.25, jnp.where(pick(6, 0.85), 0.06, 0.25))
    q = jc.quat_from_axis(unit(axis), u(7, -math.pi, math.pi))
    om = n(8, 3) * jnp.array([1.0, 1.0, 0.3]) * jnp.where(wild, lu(9, 0.02, 3.0), lu(9, 0.005, 0.3))
    prop = jnp.where(pick(28, 0.1), jnp.where(pick(29, 0.5), 0.0, 300.0 * u(10, 0.0, 1.0)), 17000.0 * u(10, 0.0, 1.0))
    prop = jnp.where(pick(32, 0.06), 40.0 * u(10, 0.0, 1.0), jnp.where(pick(33, 0.2), jnp.maximum(13500.0 + 2200.0 * n(33), 0.0), prop))      # about to run dry; the prior
    share = veh.of_ratio / (1.0 + veh.of_ratio)
    slosh = n(11, 4) * jnp.array([1.0, 1.0, 1.5, 1.5]) * jnp.where(wild, lu(12, 0.03, 20.0), lu(12, 0.003, 1.5))
    kind = u(13, 0.0, 1.0)                                         # engine: off, running, lighting up, shutting down
    thr = jnp.where(kind < 0.4, 0.0, jnp.where(kind < 0.8, u(14, 0.35, 1.0), jnp.where(kind < 0.9, 0.35 * u(14, 0.0, 1.0), jnp.where(pick(36, 0.4), lu(14, 0.005, 0.1), u(14, 0.0, 1.0)))))
    cmd = jnp.where((kind < 0.4) | (kind > 0.9), 0.0, u(15, veh.throttle_min, 1.0))
    delay = jnp.where((kind > 0.8) & (kind < 0.86), DT * u(16, 0.0, 1.0), 0.0)
    thr = jnp.where(delay > 0.0, 0.0, thr)
    gm, fm = veh.gimbal_max, veh.fin_max
    gim = jnp.clip(lu(30, 0.003, 0.2) * n(17, 2), -gm, gm)
    fin = jnp.clip(lu(31, 0.01, 0.6) * n(18, 4), -fm, fm)
    to = lambda i, x, m: jnp.clip(jnp.where(pick(12 + i, 0.75), x + 0.25 * m * n(i, *x.shape), m * jnp.sign(n(i, *x.shape))), -m, m)
    rcs = jnp.where(pick(19, 0.5), 0.0, jnp.where(u(20, 0.0, 1.0, 3) < 0.5, u(21, -1.0, 1.0, 3), jnp.sign(n(21, 3))))
    y = jnp.concatenate([jnp.array([0.0, 0.0]), h[None], speed * d, q, om, prop * jnp.stack([share, 1.0 - share]), slosh, jnp.zeros(4), thr[None], gim, fin])
    c = jc.Ctrl(cmd, to(22, gim, gm), to(23, fin, fm), rcs, jnp.zeros(()))
    kk = jax.random.split(k[0], 4)
    e = jax.random.normal(kk[0], (3,))
    hid = jc.Hidden(jnp.exp(0.18 * e[0]), jnp.exp(0.3 * e[1]), jnp.exp(0.025 * e[2]), jnp.zeros(()))
    return Period(y, c, hid, 10.0 * jax.random.normal(kk[1], (2,)), delay)


class FitConfig(NamedTuple):
    sizes: Sizes = Sizes()
    iterations: int = 1_500_000
    batch: int = 2048
    lr: float = 2e-3
    unit: float = 0.02               # residuals count squared below this size and linearly above, so that rare flights gone wrong do not rule the fit


def fit(cfg: FitConfig, key):
    """-> (network, loss curve of 100 numbers)"""
    with jax.default_matmul_precision("highest"):                    # recent GPUs otherwise multiply in a reduced format
        return _fit(cfg, key)


def _fit(cfg, key):
    veh, model = P.Vehicle(), jc.TWIN
    k0, _, k2 = jax.random.split(key, 3)
    net = init(k0, cfg.sizes)
    opt = adam_init(net)

    def loss(net, key):
        k0, k1 = jax.random.split(key)
        p = jax.vmap(sample)(jax.random.split(k0, cfg.batch))
        # half of the times are the end of the period, the only one the environment asks for
        t = DT * jnp.where(jnp.arange(cfg.batch) % 2 == 0, 1.0, jax.random.uniform(k1, (cfg.batch,), minval=0.02))
        r = jnp.abs(jax.vmap(lambda p, t: residual(net, cfg.sizes, p, t, veh, model))(p, t)) / cfg.unit
        return jnp.mean(jnp.where(r < 1.0, r * r, 2.0 * r - 1.0))

    def update(c, x):
        net, opt = c
        it, key = x
        l, g = jax.value_and_grad(loss)(net, key)
        lr = cfg.lr * jnp.minimum(1.0, it / 200.0) * (0.5 * (1.0 + jnp.cos(jnp.pi * it / cfg.iterations)) * 0.999 + 0.001)
        net, opt, _ = adam_update(net, jax.tree.map(jnp.nan_to_num, g), opt, lr, b1=0.9, b2=0.99, max_grad_norm=1.0)
        return (net, opt), l

    n = cfg.iterations // 100
    its, keys = jnp.arange(cfg.iterations), jax.random.split(k2, cfg.iterations)
    chunk = lambda c, x: (lambda o: (o[0], o[1].mean()))(jax.lax.scan(update, c, x))
    c, curve = jax.lax.scan(chunk, (net, opt), (its[:n * 100].reshape(100, n), keys[:n * 100].reshape(100, n, *keys.shape[1:])))
    if cfg.iterations % 100:                                # the rest, so that exactly the requested number is done
        c, _ = chunk(c, (its[n * 100:], keys[n * 100:]))
    return c[0], curve

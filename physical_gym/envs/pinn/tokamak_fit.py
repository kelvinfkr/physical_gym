# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Training of the force-balance network from the Grad-Shafranov residual.

``make_pool`` runs the twin under a controller with exploration noise and keeps what drives each equilibrium: conductor currents, linked flux,
profile. The loss is evaluated at drives made up from the pool, by mixing two entries and adding random coil-current and profile changes. They need
no solution, only the residual (one sweep of the solver each); the solutions that the twin found are not used.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...mbrl.common import adam_init, adam_update
from .tokamak import Balance, Drive


class Pool(NamedTuple):
    c: jax.Array           # [N, C]
    Psi: jax.Array
    beta0: jax.Array
    alpha_m: jax.Array
    alpha_n: jax.Array
    R_p: jax.Array
    axis: jax.Array
    ep: jax.Array          # [N] episode, for the inverse matrix
    Ainv: jax.Array        # [E, C, C]
    norm: tuple            # centre and spread of the drive coordinates


def make_pool(bal: Balance, env, policy, key, episodes: int, steps: int, every: int = 5, noise: float = 0.15, kick: float = 1.0) -> Pool:
    """Closed-loop discharges of ``env`` (its solver should be converged). Twin steps used: episodes * steps.
    ``kick``: initial disturbance, log-uniform between the nominal size and ``kick`` times it over the episodes; large
    values bring displaced and lost plasmas into the pool. After the loss of a plasma its last good entry fills the rest of its place, so a pool with
    many losses consists mostly of repeated extremes."""
    p0 = env.default_params()
    p = jax.vmap(lambda x: p0._replace(kick_At=p0.kick_At * x))(kick ** jnp.linspace(0.0, 1.0, episodes))
    k0, k1 = jax.random.split(key)
    s, o = jax.vmap(env.reset)(jax.random.split(k0, episodes), p)

    def f(c, k):
        s, o, ca = c

        def g(c, k):
            s, o, ca = c
            k1, k2, k3 = jax.random.split(k, 3)
            a, ca = policy.apply(None, ca, o, jnp.zeros(episodes, bool), k1)
            a = jnp.clip(a + noise * jax.random.normal(k3, a.shape), -1, 1)
            s2, o2, _, _, info = jax.vmap(env.step)(s, a, jax.random.split(k2, episodes), p)
            return (s2, o2, ca), (s, a, s2, info["lost"])
        c, (s, a, s2, lost) = jax.lax.scan(g, c, jax.random.split(k, every))
        s, a, s2 = jax.tree.map(lambda x: x[-1], (s, a, s2))

        def rec(s, a, s2):
            v = jnp.zeros(env.nC).at[:env.ncoil].set(a * env.v_max)
            d = bal.drive(s.pl, v, env._profile(s2), s.Ainv)
            return d._replace(Ainv=jnp.zeros(()))
        return c, (jax.vmap(rec)(s, a, s2), lost.any(0))

    _, (d, lost) = jax.lax.scan(f, (s, o, policy.init_carry(episodes)), jax.random.split(k1, steps // every))
    bad = jnp.cumsum(lost, 0) > 0                                # a lost discharge is replaced by its last good entry
    last = jnp.maximum(jnp.sum(~bad, 0) - 1, 0)
    t = jnp.where(bad, last[None], jnp.arange(steps // every)[:, None])
    fill = lambda x: x[t, jnp.arange(episodes)[None]].reshape((-1,) + x.shape[2:])
    ep = jnp.broadcast_to(jnp.arange(episodes), t.shape).reshape(-1)
    pool = Pool(*(fill(x) for x in d[:7]), ep, s.Ainv, None)
    x = jax.lax.map(lambda i: bal.coordinates(pick(pool, i)), jnp.arange(ep.shape[0]), batch_size=256)
    return pool._replace(norm=(x.mean(0), jnp.maximum(x.std(0), 3e-3)))


def pick(pool: Pool, i) -> Drive:
    return Drive(pool.c[i], pool.Psi[i], pool.beta0[i], pool.alpha_m[i], pool.alpha_n[i], pool.R_p[i], pool.axis[i], pool.Ainv[pool.ep[i]])


def perturb(bal: Balance, pool: Pool, key, size: float = 1.0) -> Drive:
    """A new drive near the operating region, written down without solving anything."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    i, j = jax.random.randint(k1, (2,), 0, pool.c.shape[0])
    a, b = pick(pool, i), pick(pool, j)
    m = size * jax.random.uniform(k2) * jnp.asarray([1.0, 1.0])          # how far to go: mixing, noise
    k = 12                                                               # leading coil-flux modes
    dc = bal.back[:, :k] @ (pool.norm[1][:k] * jax.random.normal(k3, (k,)) * m[1])
    c = a.c + m[0] * (b.c - a.c) + dc
    z = jax.random.normal(k4, (3,)) * m[0]
    w = bal.env.w0
    Psi = a.Psi + m[0] * (b.Psi - a.Psi) + w @ (bal.fac.M_gc[bal.idx] @ dc) + 0.05 * pool.norm[1][bal.sizes.modes] * bal.span / 20.0 * z[0]
    return a._replace(c=c, Psi=Psi, beta0=jnp.clip(a.beta0 + 0.05 * z[1], 0.0, 0.95), alpha_n=jnp.clip(a.alpha_n + 0.1 * z[2], 0.6, 4.0))


class FitConfig(NamedTuple):
    iterations: int = 20_000
    batch: int = 256
    lr: float = 1e-3
    size: float = 1.0          # reach of the made-up drives


def fit(bal: Balance, cfg: FitConfig, pool: Pool, key):
    k0, k1 = jax.random.split(key)
    net = bal.init(k0, pool.norm)
    opt = adam_init(net)

    def loss(net, k):
        T = bal.trunk(net)
        d = jax.vmap(lambda k: perturb(bal, pool, k, cfg.size))(jax.random.split(k, cfg.batch))
        e = jax.vmap(lambda d: bal.equation_loss(net, d, T))(d)
        return jnp.mean(e)

    def update(c, x):
        net, opt = c
        it, k = x
        l, g = jax.value_and_grad(loss)(net, k)
        g = jax.tree.map(jnp.nan_to_num, g)
        g["norm"] = jax.tree.map(jnp.zeros_like, g["norm"])
        lr = cfg.lr * jnp.minimum(1.0, it / 200.0) * (0.5 * (1 + jnp.cos(jnp.pi * it / cfg.iterations)) + 1e-3)
        net, opt, _ = adam_update(net, g, opt, lr, b1=0.9, b2=0.99, max_grad_norm=10.0)
        return (net, opt), l

    def chunk(c, x):
        c, l = jax.lax.scan(update, c, x)
        return c, jnp.mean(l)

    m = cfg.iterations // 100
    its, keys = jnp.arange(cfg.iterations), jax.random.split(k1, cfg.iterations)
    c, curve = jax.lax.scan(chunk, (net, opt), (its[:m * 100].reshape(m, 100), keys[:m * 100].reshape(m, 100, *keys.shape[1:])))
    if cfg.iterations % 100:                                # the rest, so that exactly the requested number is done
        c, last = chunk(c, (its[m * 100:], keys[m * 100:]))
        curve = jnp.append(curve, last)
    return c[0], curve

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Direct shooting on a knot plan: gradient of the simulated cost with respect to the actions.

``adam``      projected Adam ("Adam", ICLR 2015, arXiv:1412.6980,
              Algorithm 1 with b2 = 0.99 instead of 0.999 and a projection on the action box);
``newton``    projected Newton on the condensed problem: the full Hessian over the plan (K d directions, forward over
              reverse), eigenvalues replaced by their absolute values, step from the box QP, parallel line search.

The cost is the mean over ``m`` starting states and parameter sets (scenarios) that share one plan, so belief
uncertainty enters the plan. The best plan seen is returned, never a worse one than the starting plan.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .boxqp import box_qp
from .problem import Problem, simulate


class ShootingSolution(NamedTuple):
    us: jax.Array
    cost: jax.Array
    cost0: jax.Array


def scenario_cost(prob: Problem, hold: int, interp: str):
    """cost(w, xs, ps): mean over scenarios with a leading axis."""
    def cost(w, xs, ps):
        return jnp.mean(jax.vmap(lambda x, p: simulate(prob, x, p, w, hold, interp))(xs, ps))
    return cost


def make_shooting(prob: Problem, method: str = "adam", hold: int = 1, interp: str = "hold", iterations: int = 20,
                  lr: float = 0.05, damping: float = 1e-4, step_sizes: int = 8, b1: float = 0.9, b2: float = 0.99):
    cost = scenario_cost(prob, hold, interp)
    vg = jax.value_and_grad(cost)
    alphas = 0.5 ** jnp.arange(step_sizes)

    def adam(xs, ps, w):
        def body(c, t):
            w, m, v, best, wb, first = c
            val, g = vg(w, xs, ps)
            val = jnp.where(jnp.isfinite(val), val, jnp.inf)
            better = val < best
            best, wb = jnp.where(better, val, best), jnp.where(better, w, wb)
            first = jnp.where(t == 1, val, first)
            g = jnp.nan_to_num(g)
            m, v = b1 * m + (1 - b1) * g, b2 * v + (1 - b2) * g * g
            w = jnp.clip(w - lr * (m / (1 - b1**t)) / (jnp.sqrt(v / (1 - b2**t)) + 1e-8), -1.0, 1.0)
            return (w, m, v, best, wb, first), None
        z, inf = jnp.zeros_like(w), jnp.asarray(jnp.inf, w.dtype)
        (w, _, _, best, wb, first), _ = jax.lax.scan(body, (w, z, z, inf, w, inf), jnp.arange(1, iterations + 1))
        last = cost(w, xs, ps)
        ok = last < best
        return ShootingSolution(jnp.where(ok, w, wb), jnp.where(ok, last, best), first)

    def newton(xs, ps, w):
        shape, n = w.shape, w.size
        f = lambda v: cost(v.reshape(shape), xs, ps)
        gf = jax.grad(f)

        def body(c, _):
            v, val, lam = c
            g = jnp.nan_to_num(gf(v))
            H = jnp.nan_to_num(jax.vmap(lambda e: jax.jvp(gf, (v,), (e,))[1])(jnp.eye(n, dtype=v.dtype)))
            s, V = jnp.linalg.eigh(0.5 * (H + H.T))
            H = (V * (jnp.abs(s) + lam * jnp.maximum(jnp.max(jnp.abs(s)), 1e-12))) @ V.T
            dv, _ = box_qp(H, g, -1.0 - v, 1.0 - v, jnp.zeros(n, v.dtype))
            cand = v + alphas[:, None] * dv
            cs = jax.vmap(f)(cand)
            cs = jnp.where(jnp.isfinite(cs), cs, jnp.inf)
            i = jnp.argmin(cs)
            ok = cs[i] < val
            lam = jnp.clip(jnp.where(ok & (i < 2), lam / 4.0, lam * 4.0), 1e-7, 1e3)
            return (jnp.where(ok, cand[i], v), jnp.where(ok, cs[i], val), lam), None
        v = w.reshape(-1)
        c0 = f(v)
        c0 = jnp.where(jnp.isfinite(c0), c0, 1e30)
        (v, val, _), _ = jax.lax.scan(body, (v, c0, jnp.asarray(damping, w.dtype)), None, length=iterations)
        return ShootingSolution(v.reshape(shape), val, c0)

    if method not in ("adam", "newton"):
        raise ValueError(f"unknown method {method!r}")
    return adam if method == "adam" else newton

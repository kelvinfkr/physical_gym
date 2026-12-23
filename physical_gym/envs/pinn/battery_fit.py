# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Training of the battery network, and its errors against the twin.

The loss is what is left over when a predicted step is inserted into the equations of the twin (``battery.residual``): no twin step and no
label is used. Two thirds of the states come from charges that the network runs itself under random commands, one third is written down
without a simulation.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...mbrl.common import adam_init, adam_update
from . import battery as B

Q_END = 0.88      # Ah
T_MAX = 330


class FitConfig(NamedTuple):
    sizes: B.Sizes = B.Sizes()
    iterations: int = 20_000
    batch: int = 2048
    lr: float = 2e-3
    analytic_share: float = 0.33  # part of the collocation states written down analytically
    redraw: float = 0.1          # probability per step that the random charging command changes level


# ---- random charging commands ---------------------------------------------------------------------------
def _command(key, last, redraw, i_max):
    k1, k2, k3 = jax.random.split(key, 3)
    new = jnp.minimum(jax.random.uniform(k1, maxval=1.15), 1.0) * i_max
    lvl = jnp.where(jax.random.uniform(k2) < redraw, new, last)
    return lvl, jnp.clip(lvl + 0.02 * i_max * jax.random.normal(k3), 0.0, i_max)


class Walker(NamedTuple):
    s: dict
    theta: jax.Array
    level: jax.Array
    q: jax.Array
    t: jax.Array


def _walker(key):
    k1, k2 = jax.random.split(key)
    s, th = B.sample_start(k1)
    return Walker(s, th, B.constants().i_max * jax.random.uniform(k2), jnp.float32(0.0), jnp.int32(0))


def _advance(w: Walker, s2, i, level, key):
    q = w.q + i * B.constants().dt / 3600.0
    end = (q >= Q_END + 0.03) | (w.t >= T_MAX) | ~B.sane(s2)
    fresh = _walker(key)
    keep = Walker(s2, w.theta, level, q, w.t + 1)
    return jax.tree.map(lambda a, b: jnp.where(end, a, b), fresh, keep)


# ---- training ---------------------------------------------------------------------------------------------
def fit(cfg: FitConfig, key):
    """One training run -> (net, loss curve, one mean per 100 iterations)."""
    k_net, k_w, k_run = jax.random.split(key, 3)
    net = B.init(k_net, cfg.sizes)
    opt = adam_init(net)
    im = B.constants().i_max
    n_a = int(cfg.batch * cfg.analytic_share)
    n_w = cfg.batch - n_a
    ws = jax.vmap(_walker)(jax.random.split(k_w, n_w))

    def loss_fn(net, s, i, th):
        p = jax.vmap(lambda s, i, th: B.apply(net, s, i, th, cfg.sizes))(s, i, th)
        r = jax.vmap(B.residual)(s, i, th, p)
        return sum(jnp.mean(B.huber(x)) for x in r), p

    def update(c, x):
        net, opt, ws = c
        it, key = x
        k1, k2, k3, k4 = jax.random.split(key, 4)
        # the network's own charges (it must be right where it goes) and states written down without a simulation
        sa, tha = jax.vmap(B.sample_state)(jax.random.split(k2, n_a))
        cat = lambda a, b: jnp.concatenate([a, b])
        lvl, i = jax.vmap(lambda k, l: _command(k, l, cfg.redraw, im))(jax.random.split(k1, cfg.batch), cat(ws.level, im * jax.random.uniform(k3, (n_a,))))
        s, th = jax.tree.map(cat, ws.s, sa), cat(ws.theta, tha)
        (l, p), g = jax.value_and_grad(loss_fn, has_aux=True)(net, s, i, th)
        ws = jax.vmap(_advance)(ws, jax.tree.map(lambda v: v[:n_w], p.s), p.i[:n_w], lvl[:n_w], jax.random.split(k4, n_w))
        g = jax.tree.map(jnp.nan_to_num, g)
        lr = cfg.lr * jnp.minimum(1.0, it / 200.0) * (0.5 * (1.0 + jnp.cos(jnp.pi * it / cfg.iterations)) * 0.999 + 0.001)
        net, opt, _ = adam_update(net, g, opt, lr, b1=0.9, b2=0.99, max_grad_norm=10.0)
        return (net, opt, ws), l

    def chunk(c, x):
        c, l = jax.lax.scan(update, c, x)
        return c, jnp.mean(l)

    n = cfg.iterations // 100
    its, keys = jnp.arange(cfg.iterations), jax.random.split(k_run, cfg.iterations)
    c, curve = jax.lax.scan(chunk, (net, opt, ws), (its[:n * 100].reshape(n, 100), keys[:n * 100].reshape(n, 100, *keys.shape[1:])))
    if cfg.iterations % 100:                                # the rest, so that exactly the requested number is done
        c, last = chunk(c, (its[n * 100:], keys[n * 100:]))
        curve = jnp.append(curve, last)
    return c[0], curve


# ---- errors against the twin ----------------------------------------------------------------------------------
FAMILIES = ("constant", "two-level", "steps", "taper", "white")


def command_plan(key, family: int, n=T_MAX):
    """An open-loop current plan. "steps" resembles the training commands; the others are not seen in training."""
    im = B.constants().i_max
    k1, k2, k3 = jax.random.split(key, 3)
    u = jax.random.uniform(k1, (4,))
    t = jnp.arange(n)
    const = jnp.full((n,), (0.35 + 0.65 * u[0]) * im)
    two = jnp.where(t < 10 + 100 * u[1], (0.4 + 0.6 * u[0]) * im, (0.25 + 0.5 * u[2]) * im)
    seg = jnp.repeat(0.2 + 0.8 * jax.random.uniform(k2, (n // 10 + 1,)), 10)[:n] * im
    tap = im * ((0.7 + 0.3 * u[0]) - (0.3 + 0.35 * u[1]) * jnp.minimum(t / (100.0 + 80.0 * u[2]), 1.0))
    wh = im * (0.2 + 0.8 * jax.random.uniform(k3, (n,)))
    return jnp.stack([const, two, seg, tap, wh])[family]


def _costs():
    c = B.adapter()._COST
    return c["c_age"], c["c_viol"], c["T_lim"]


def rollout(step, s0, theta, plan):
    """Open-loop charge with ``step(s, i_cmd, theta) -> Prediction`` until 80 % or the deadline; cost as in the env."""
    ca, cv, Tl = _costs()
    m = B.constants().dt / 60.0

    def f(c, i_cmd):
        s, q, on = c
        p = step(s, i_cmd, theta)
        q2 = q + p.i * B.constants().dt / 3600.0
        lost = (p.s["q_sei"] - s["q_sei"] + p.s["q_pl"] - s["q_pl"]) * 1e6
        cost = m + ca * lost + cv * m * ((p.phi < 0).astype(jnp.float32) + (s["Ts"] - 273.15 > Tl))
        out = {"V": p.V, "phi": p.phi, "Ts": p.s["Ts"], "Tc": p.s["Tc"], "i": p.i, "q": q2, "on": on, "lost": lost * on}
        on2 = on & (q2 < Q_END)
        s2 = jax.tree.map(lambda a, b: jnp.where(on, a, b), p.s, s)
        return (s2, jnp.where(on, q2, q), on2), (out, cost * on)

    (_, q, on), (out, cost) = jax.lax.scan(f, (s0, jnp.float32(0.0), jnp.bool_(True)), plan)
    return out, jnp.sum(cost) + 30.0 * on


class TestSet(NamedTuple):
    s0: dict
    theta: jax.Array
    plan: jax.Array
    family: jax.Array
    ref: dict
    J: jax.Array
    one: tuple            # (s, i_cmd, theta, label) along the reference charges
    twin_steps: int


def test_set(key, cells=100, plans_per_family=1, spread: float = 1.0) -> TestSet:
    """Reference charges of the twin for cells from its prior. ``spread`` > 1 pushes the parameters outwards: 1.0 is
    the prior itself, 3.5 / 2.5 or more puts them outside the training box."""
    A = B.adapter()
    env = A.BatteryFastChargeEnv(role="twin")
    nf = len(FAMILIES)
    fam = jnp.tile(jnp.repeat(jnp.arange(nf), plans_per_family), cells)
    n = fam.shape[0]
    k1, k2 = jax.random.split(key)
    kc = jnp.repeat(jax.random.split(k1, cells), nf * plans_per_family, axis=0)

    def start(k):
        cell = env._draw(k)
        th = B.cell_theta(cell)
        if spread != 1.0:                    # every parameter at the same distance outside, random sign
            lo, hw = B.theta_box()
            th = lo + spread * hw * jnp.where(jax.random.bernoulli(k, 0.5, lo.shape), 1.0, -1.0)
            cell = B.with_theta(cell, th)
        return A.initial_state(cell), th

    s0, th = jax.vmap(start)(kc)
    plan = jax.vmap(command_plan)(jax.random.split(k2, n), fam)
    ref, J = jax.vmap(lambda s, t, p: rollout(B.twin_step, s, t, p))(s0, th, plan)

    def states(s, t, p):
        def f(s, i):
            y = B.twin_step(s, i, t)
            return y.s, (s, i, t, y)
        return jax.lax.scan(f, s, p)[1]
    one = jax.vmap(states)(s0, th, plan)
    return TestSet(s0, th, plan, fam, ref, J, one, n * plan.shape[1])


def _rms(x, w):
    return jnp.sqrt(jnp.sum(jnp.clip(x, -1e4, 1e4) ** 2 * w) / jnp.maximum(jnp.sum(w), 1.0))


def errors(step, ts: TestSet):
    """One-step and open-loop errors of ``step`` against the twin."""
    on = ts.ref["on"].astype(jnp.float32)
    P = B.adapter().P_CAL
    s, i, th, y = ts.one
    p = jax.vmap(jax.vmap(step))(s, i, th)
    mx = lambda k, m: jnp.max(jnp.abs(p.s[k] - y.s[k]), -1) / m
    out = {"one/V_mV": _rms(p.V - y.V, on) * 1e3, "one/margin_mV": _rms(p.phi - y.phi, on) * 1e3,
           "one/current_A": _rms(p.i - y.i, on), "one/Ts_K": _rms(p.s["Ts"] - y.s["Ts"], on),
           "one/Tc_K": _rms(p.s["Tc"] - y.s["Tc"], on), "one/graphite_max": _rms(mx("cn", P["cmax_n"]), on),
           "one/lfp_max": _rms(mx("cp", P["cmax_p"]), on), "one/salt_max": _rms(mx("ce", P["c_e0"]), on)}
    r, J = jax.vmap(lambda s, t, p: rollout(step, s, t, p))(ts.s0, ts.theta, ts.plan)
    # a charge that leaves the physical region is counted as diverged, not averaged into the errors
    div = ~(jnp.isfinite(J) & jnp.all(jnp.isfinite(r["V"]) & (jnp.abs(r["V"] - 3.0) < 3.0), 1))
    r = jax.tree.map(lambda x: jnp.where(jnp.isfinite(x), x, 0), r)
    J = jnp.where(div, 60.0, jnp.nan_to_num(J))
    w = on * r["on"] * ~div[:, None]          # both charges still running
    out.update({"roll/diverged": jnp.mean(div.astype(jnp.float32)), "roll/V_mV": _rms(r["V"] - ts.ref["V"], w) * 1e3, "roll/margin_mV": _rms(r["phi"] - ts.ref["phi"], w) * 1e3,
                "roll/current_A": _rms(r["i"] - ts.ref["i"], w), "roll/Ts_K": _rms(r["Ts"] - ts.ref["Ts"], w),
                "roll/Tc_K": _rms(r["Tc"] - ts.ref["Tc"], w), "roll/charge_mAh": _rms(r["q"] - ts.ref["q"], w) * 1e3,
                "roll/lost_rel": jnp.mean(jnp.abs(r["lost"].sum(1) - ts.ref["lost"].sum(1)) / ts.ref["lost"].sum(1)),
                "cost/abs_err": jnp.mean(jnp.abs(J - ts.J)), "cost/p95_err": jnp.percentile(jnp.abs(J - ts.J), 95),
                "cost/mean": jnp.mean(ts.J), "cost/bias": jnp.mean(J - ts.J)})
    fam = {f"cost_err/{f}": jnp.sum(jnp.abs(J - ts.J) * (ts.family == k)) / jnp.sum(ts.family == k)
           for k, f in enumerate(FAMILIES)}
    return {**out, **fam}

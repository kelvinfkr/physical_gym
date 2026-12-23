# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Calibration of the battery twin on plant charges.

Each episode uses a different cell. Estimate the centre and spread of the 14 cell parameters
from voltage and surface temperature during charges with a perturbed current profile.
``published=True`` also uses the lithium loss and the plating flag from the reward.
The controller sees only the instruments.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core import fast

from physical_gym.mbrl.plant import VecPlant
from .battery import BatteryPrior, _load, initial_model_state, model_params, profile_action, twin_prior
from .sysid import fit_population

SD_V, SD_T, SD_LOSS, W_PLATING = 0.005, 0.35, 0.05, 0.004


def registered_prior(A, published: bool = False):
    """(centre, spread between cells, prior sd of the centre), T_amb replaced by the initial excess temperature.
    Spread and uncertainty of the centre: the twin's registered prior. The SEI and plating rates leave no
    trace in voltage and temperature and stay as the twin has them; with the published terms they get a generic log sd of 0.2 between
    cells and 0.4 for the centre."""
    pr, n = twin_prior(A), list(A.THETA)
    mu, sd = np.array(pr.centre), np.array(pr.sd)
    sd_mu = sd.copy()
    for k in ("k_sei", "i0_pl") if published else ():
        sd[n.index(k)], sd_mu[n.index(k)] = 0.2, 0.4
    j = n.index("T_amb")
    mu[j], sd[j] = pr.excess
    sd_mu[j] = sd[j]
    return tuple(jnp.asarray(x, jnp.float32) for x in (mu, sd, sd_mu))


def explore(pair, A, key, budget: int):
    """Charges on the plant. Returns padded records, one per (possibly unfinished) episode, and the steps taken."""
    E = max(1, int(round(budget / 170)))
    T = budget // E
    vp = VecPlant(pair.plant, E)
    q, u = profile_action(A)
    k1, k2, k3 = jax.random.split(key, 3)
    st, obs = vp.reset(k1)
    amp = jax.random.uniform(k2, (E, 2), minval=0.0, maxval=1.0)

    def act(o, amp):
        i = 0.5 * (fast.interp(o["charge_Ah"], jnp.asarray(q, jnp.float32), jnp.asarray(u, jnp.float32)) + 1.0)
        i = i * (0.75 + 0.4 * amp[0]) * (1.0 + 0.15 * jnp.sin(40.0 * o["charge_Ah"] + 6.28 * amp[1]))
        return jnp.clip(2.0 * i - 1.0, -1.0, 1.0)[None]

    def step(c, k):
        st, o = c
        a = jax.vmap(act)(o, amp)
        st, o2, _, d, info = vp.step(st, a, k)
        rec = {"T0": o["surface_temp_C"], "first": o["time"] == 0.0, "i": info["terminal_obs"]["current_A"],
               "v": info["terminal_obs"]["voltage_V"], "Ts": info["terminal_obs"]["surface_temp_C"],
               "loss": info["costs"]["lithium_loss"], "plating": info["violations"]["plating_margin"]}
        return (st, o2), rec
    (st, _), rec = jax.jit(lambda c, ks: jax.lax.scan(step, c, ks))((st, obs), jax.random.split(k3, T))
    rec = jax.tree.map(np.asarray, rec)
    out = []
    for e in range(E):
        starts = list(np.flatnonzero(rec["first"][:, e])) + [T]
        for a, b in zip(starts[:-1], starts[1:]):
            r = {k: np.zeros(A.N_MAX, np.float32) for k in ("i", "v", "Ts", "loss", "plating", "on")}
            for k in ("i", "v", "Ts", "loss", "plating"):
                r[k][:b - a] = rec[k][a:b, e]
            r["on"][:b - a] = 1.0
            out.append(dict(r, T0=np.float32(rec["T0"][a, e])))
    return jax.tree.map(lambda *x: jnp.asarray(np.stack(x)), *out), int(st.real_steps)


def make_residual(A, every: int = 3, published: bool = False):
    """Free-running simulation of a recorded charge under its measured current -> normalised errors."""
    n, C = list(A.THETA), A._COST
    j = n.index("T_amb")

    def simulate(th, r):
        T0 = r["T0"] + 273.15
        th = th.at[j].set(T0 - A.P_CAL["T_amb"] - th[j])                 # the fitted entry is the excess temperature
        th = th.at[10].set(jnp.maximum(th[10], 0.002 - A.P_CAL["x0"]))

        def body(s, x):
            i, v = x
            P = model_params(A, th, s["Tc"])
            s2, al = A.M.step(P, A.make_ops(P, None, A.DT), s, -i, A.DT)
            loss = (s2["q_sei"] - s["q_sei"] + s2["q_pl"] - s["q_pl"]) * 1e6 * C["c_age"]
            return s2, (al["V"], s2["Ts"] - 273.15, loss, al["phi_sep"])
        with jax.default_matmul_precision("highest"):
            return jax.lax.scan(body, initial_model_state(A, th, T0), (r["i"], r["v"]))[1]

    def residual(th, r):
        v, Ts, loss, phi = simulate(th, r)
        on = r["on"] / jnp.sqrt(1.0 * every)                              # neighbouring errors are not independent
        ev = on * (v - r["v"]) / SD_V * ((r["v"] > 2.5) & (r["v"] < 3.595))
        eT = on * (Ts - r["Ts"]) / SD_T
        if not published:
            return jnp.concatenate([ev, eT])
        el = on * (loss - r["loss"]) / (SD_LOSS * jnp.maximum(r["loss"], 1e-3) + 1e-3)
        # violated: margin should be below 0; not violated: above. Hinge in units of W_PLATING
        ep = on * jax.nn.relu(jnp.where(r["plating"] > 0.5, phi, -phi)) / W_PLATING
        return jnp.concatenate([ev, eT, el, ep])
    return residual, simulate


def calibrate(pair, prob, key, budget: int, rounds: int = 6, published: bool = False):
    A = _load()
    base = twin_prior(A)
    if budget < 50:
        return base, 0, {"cells": 0}
    data, steps = explore(pair, A, key, budget)
    mu0, sd0, sd_mu = registered_prior(A, published)
    residual, simulate = make_residual(A, published=published)
    on = np.asarray(data["on"]).sum(1)
    weight = jnp.asarray(np.minimum(on / 100.0, 1.0), jnp.float32)
    mu, sd, th, _ = fit_population(residual, data, weight, mu0, sd0, sd_mu, rounds=rounds)
    v, Ts, _, _ = jax.jit(jax.vmap(simulate))(th, data)
    ok = np.asarray(data["on"]) * (np.asarray(data["v"]) > 2.7) * (np.asarray(data["v"]) < 3.58)
    rms = lambda e, w: float(np.sqrt(np.sum(w * np.nan_to_num(np.asarray(e)) ** 2) / max(w.sum(), 1.0)))
    ev, eT = rms(v - data["v"], ok), rms(Ts - data["Ts"], np.asarray(data["on"]))
    j = list(A.THETA).index("T_amb")
    prior = BatteryPrior(mu.at[j].set(0.0), sd.at[j].set(0.0), jnp.stack([mu[j], sd[j]]),
                         jnp.float32(max(ev, 0.003)), jnp.float32(max(eT, 0.2)))      # floors: the noise of the instruments
    names = list(A.THETA) + ["ln_E_D"]
    names[j] = "excess"
    rep = {"cells": int(len(on)), "centre": dict(zip(names, np.asarray(mu).round(5).tolist())),
           "spread": dict(zip(names, np.asarray(sd).round(5).tolist())), "voltage_rms_V": ev, "temperature_rms_K": eT}
    return prior, steps, rep

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Baseline policies.  They receive observations only; the planner uses the calibrated vehicle and the analysed winds, never the plant."""

import jax
import jax.numpy as jnp

from ...core import Policy, fast

from . import analysis as A, balloon as B, planner as M, seeker as K, windgen as G
from .estimator import VEH, Site, vehicle
from .grid import GT, GX, GZ, multilinear
from .planner import action_of

# StationSeeker: best of 600 settings on tuning flights
RULE = dict(
    half_radius=26.92932198417058,
    k1=0.2552170283444982,
    close_w=1.5317573255201644,
    far_w=0.5518599832276221,
    g_unknown=0.11450654405503885,
    k2=0.027301036411627934,
    k3=0.0006503417424101485,
)
MPC = dict(gamma_h=4.0, soft_km=12.0)  # best of 32 settings on tuning flights
# "go there and stay": best of 36 settings on tuning flights, 10,223,616 plant steps
STAY = dict(belief=dict(h=2.0, end=1.0, move=0.0), full=dict(h=1.0, end=1.0, move=0.0))
# from a larger search: 115 settings on 512 flights each ("full": 45); "sensors": on the published forecast, chosen for it
STAY_OVER_CAP = dict(belief=dict(h=1.5, end=0.5, move=0.0), sensors=dict(h=1.5, end=4.0, move=0.0), full=dict(h=1.5, end=1.0, move=0.01))
# hPa; change in hPa per half hour under full commands, from 256 flights of the twin
RATE_P = jnp.array([52.0, 57.0, 65.0, 75.0, 85.0, 95.0, 105.0, 115.0, 125.0, 135.0, 138.0])
RATE_UP = jnp.array([0.3, 1.5, 3.0, 5.8, 6.6, 7.3, 9.3, 11.5, 11.8, 13.2, 13.2])
RATE_DOWN = jnp.array([7.2, 7.2, 6.9, 7.0, 7.1, 7.8, 9.0, 8.3, 7.4, 5.0, 1.0])


def random():
    """Uniform random targets."""

    return Policy(
        lambda pp, carry, obs, done, key: (jax.random.uniform(key, obs["pressure"].shape + (1,), minval=-1.0, maxval=1.0), carry),
        lambda n: (),
    )


def idle():
    """Do nothing: keep the altitude of the first reading."""
    return Policy(
        lambda pp, carry, obs, done, key: (lambda c: (jnp.clip(c, -1.0, 1.0)[:, None], c))(
            jnp.where(done, action_of(jnp.log(100.0 * obs["pressure"])), carry)
        ),
        lambda n: jnp.zeros(n, jnp.float32),
    )


def station_seeker(trust=False, **par):
    """StationSeeker (Bellemare et al. 2020): fly to the level with the best score; one decision per step.  Default parameters: RULE;
    station_seeker(**seeker.SeekerParams()._asdict()) gives the published ones.  trust: treat the wind column as
    certain (observations without a reconstruction).  policy_params may hold a SeekerParams with one value per flight (parameter search)."""
    q0 = K.SeekerParams(**(par or RULE))
    z = jnp.log(K.LEVELS)

    def f(o, q):
        w, unc = o["column_wind"][0], o["column_uncertainty"][0] * (0.0 if trust else 1.0)
        g = lambda v: fast.interp(z, GZ, v)
        level = K.best_level(q, *o["position"], 100.0 * o["pressure"], g(w[:, 0]), g(w[:, 1]), g(unc))
        return jnp.clip(action_of(jnp.log(level)), -1.0, 1.0)[None]

    return Policy(
        lambda pp, carry, obs, done, key: (jax.vmap(f, (0, None if pp is None else 0))(obs, q0 if pp is None else pp), carry), lambda n: ()
    )


def _stay_plans(o, k):
    """Service [48, k] and distance [48, k] of k plans "go to an altitude and stay", in half hours over a day, for one observation."""
    p0, x0 = o["pressure"], o["position"]
    tgt = jnp.linspace(jnp.log(52.0), jnp.log(138.0), k)
    tgt = jnp.exp(tgt)
    W = jnp.concatenate([o["column_wind"][..., None], o["column_gradient"]], -1)
    lead = fast.interp((jnp.arange(48) + 0.5) * 0.5, A.LEADS, jnp.arange(5.0))
    i = jnp.clip(jnp.floor(lead).astype(int), 0, 3)
    u = (lead - i)[:, None, None, None]
    W = W[i] * (1 - u) + W[i + 1] * u  # [48, level, 2, 3]

    def go(c, W):
        p, x = c
        q = p + jnp.clip(tgt - p, -fast.interp(p, RATE_P, RATE_UP), fast.interp(p, RATE_P, RATE_DOWN))
        z = (jnp.log(50.0 * (p + q)) - GZ[0]) / (GZ[1] - GZ[0])
        j = jnp.clip(jnp.floor(z).astype(int), 0, len(GZ) - 2)
        u = (z - j)[:, None, None]
        w = W[j] * (1 - u) + W[j + 1] * u
        w = w[..., 0] + (w[..., 1:] * (jnp.clip(x - x0, -450.0, 450.0) / 100.0)[:, None]).sum(-1)
        d = jnp.linalg.norm(jnp.stack([x + h * w for h in (0.3, 0.9, 1.5)]) + 1e-6, axis=-1)
        return (q, x + 1.8 * w), (jnp.where(d < 50.0, 1.0, 0.4 * 2.0 ** (-jnp.maximum(d - 50.0, 0.0) / 100.0)).mean(0), d[1])

    return jax.lax.scan(go, (jnp.full(k, p0), jnp.broadcast_to(x0, (k, 2))), W)[1]


def stay_plan(obs_level="belief", k=21, table=None, **par):
    """The strongest rule: every half hour, for each of k altitudes, follow the wind column of the observation as if the balloon went there and
    stayed; take the altitude with the best  sum w service + end * sum w exp(-distance / 100 km) - move * |change of target|,  w ~ exp(-t / h).
    It uses no wind samples and no vehicle parameters, only the climb rates above.  policy_params: None or [flight, 3] values of (h, end, move).
    table: STAY (default) or STAY_OVER_CAP."""
    q0 = jnp.array(
        [v for v in {**(STAY if table is None else table)["sensors" if obs_level.startswith("sensors") else obs_level], **par}.values()]
    )
    act = jnp.linspace(1.0, -1.0, k)
    t = 0.5 * jnp.arange(48)

    def f(o, q):
        g, d = _stay_plans(o, k)
        w = jnp.exp(-t / q[0])
        w = w / w.sum()
        return act[jnp.argmax(w @ g + q[1] * w @ jnp.exp(-d / 100.0) - q[2] * jnp.abs(act - o["target"]))][None]

    return Policy(
        lambda pp, carry, obs, done, key: (jax.vmap(f, (0, None if pp is None else 0))(obs, q0 if pp is None else pp), carry), lambda n: ()
    )


def with_estimator(policy, est):
    """Runs the flight computer inside the policy: raw readings in, `policy` sees the readings merged with the reconstruction."""

    def one(b, a, o, first, k):
        ka, kb, kc = jax.random.split(k, 3)
        prior = jax.tree.map(lambda x, y: jnp.where(first, x, y), est.init(ka), est.predict(b, a, None, kb))
        b = est.update(prior, o, kc)[0]
        return b, {**o, **est.entries(b)}

    def apply(pp, carry, obs, done, key):
        b, a, inner = carry
        k1, k2 = jax.random.split(key)
        if "vehicle" in obs:
            o = obs
        else:
            b, o = jax.vmap(one)(b, a, obs, done, jax.random.split(k1, done.shape[0]))
        a, inner = policy.apply(pp, inner, o, done, k2)
        return a, (b, a, inner)

    return Policy(
        apply, lambda n: (jax.vmap(lambda _: est.init(jax.random.PRNGKey(0)))(jnp.arange(n)), jnp.zeros((n, 1)), policy.init_carry(n))
    )


def wind_samples(o, key, n):
    """n wind fields [n, 2, lead, level, y, x] on the planner's grid around the balloon: analysed wind, linear in x and y (held beyond 450 km),
    plus errors scaled by the analysis uncertainty. Unlike the twin's errors, these do not drift with the background wind."""
    lead = fast.interp(GT, A.LEADS, jnp.arange(5.0))
    column = jnp.concatenate([o["column_wind"][..., None], o["column_gradient"]], -1).reshape(5, -1)
    column = jax.vmap(lambda i: multilinear(jnp.moveaxis(column, 0, 1), (i,)))(lead).reshape(len(GT), len(GZ), 2, 3)
    m = jnp.moveaxis(column, 2, 0)
    unc = jax.vmap(lambda i: multilinear(o["column_uncertainty"].T, (i,)))(lead)
    r = jnp.clip(GX, -450.0, 450.0) / 100.0
    # rows run from north to south
    mean = m[..., 0][..., None, None] - m[..., 2][..., None, None] * r[:, None] + m[..., 1][..., None, None] * r
    T, Z, Y, X = jnp.meshgrid(GT, GZ, -GX, GX, indexing="ij")
    q = jnp.stack([X, Y, Z, T], -1).reshape(-1, 4)
    sd = jnp.sqrt(jnp.clip(unc, 0.0, 1.0))[None, :, :, None, None]

    def draw(k):
        b = G._bank(k, G.twin_error_components())
        ph = q @ b.w.T
        return (jnp.cos(ph) @ b.a[:, :, 0] + jnp.sin(ph) @ b.a[:, :, 1]).T.reshape((2,) + T.shape)

    return mean + sd * jax.lax.map(draw, jax.random.split(key, n))


def gradient_mpc(nsamp=8, iters=25, batch=64, **par):
    """Gradient MPC (planner.py): every step, 24 hourly target pressures optimised by Adam from 15 starts on
    the expected service over `nsamp` wind samples; the first target is flown.  Winds, ballonet and
    vehicle parameters come from the reconstruction.  Carry: the previous plan.  Policy parameters: None, or a dict of MpcParams floats with
    one value per flight (used to compare settings in one batch).  The wind samples are drawn for `batch` flights at a time (memory); the
    optimiser runs all flights together, because its cost is the latency of the time scans."""
    base = M.MpcParams(**(par or MPC), iters=iters)

    def f(o, plan, first, key, over, S):
        q = base._replace(**over)
        lnp = jnp.log(100.0 * o["pressure"])
        plan = jnp.where(first, lnp, plan)
        prev = fast.interp(jnp.arange(M.NK) + 0.5, jnp.arange(M.NK), plan)
        ks, kp = jax.random.split(key)
        dT = o["vehicle"][5]
        veh = vehicle(o["vehicle"][1:5])
        site = Site(o["station"][0], o["station"][1], o["utc_day"], o["forecast_temperature"] + dT)
        s0 = B.State(1000.0 * o["vehicle"][0], o["gas_temperature"], jnp.clip(o["charge"], 0.0, 1.0) * VEH.batt_wh, lnp, *o["position"])
        plan, _, _ = M.solve(prev, s0, S, site, o["utc_hour"], veh, q, *o["position"], *o["position"], kp)
        return action_of(plan[:1]), plan

    def apply(pp, carry, obs, done, key):
        ks = jax.random.split(key, done.shape[0])
        S = jax.lax.map(lambda a: wind_samples(a[0], jax.random.split(a[1])[0], nsamp), (obs, ks), batch_size=batch)
        return jax.vmap(f)(obs, carry, done, ks, pp or {}, S)

    return Policy(apply, lambda n: jnp.zeros((n, M.NK), jnp.float32))

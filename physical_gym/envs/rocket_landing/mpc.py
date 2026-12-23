# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Model-predictive guidance on the twin (`baselines()["twin_mpc"]`), planned to touchdown with the full equations of motion.

The prediction model is `rocket-landing-twin-v2` with smooth events: body dynamics, slosh, actuator lags, thrust back-pressure and the
inner attitude loop.

Decision vector: 14 tilt knots on a height grid (two axes), the four numbers that shape the braking curve and with it the ignition height,
and the lateral aim point of the terminal law.  Between plans the vehicle flies the parametrised law on its instruments, so throttle and the
last seconds stay in closed loop, in the prediction as well as in flight.
Objective: the scored costs themselves (propellant, touchdown terms, vehicle loss with smoothed limits) plus a weak penalty on the parameters.
Solver: damped Gauss-Newton with forward-mode Jacobians; a step is accepted only if the cost falls.

Plans start from the reconstructed state (estimator.py).  A plan costs far more than a rule: one replanning takes 0.65 s on an L40S, against a decision
interval of 0.1 s, so this controller could not run in real time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...core import fast
from ...core.rollout import Policy
from . import estimator, policies
from . import jax_core as jc
from .params import Params, default_params

HK = np.array([0.0, 60.0, 200.0, 500.0, 900.0, 1400.0, 2100.0, 3000.0, 4200.0, 6000.0, 9000.0, 14000.0, 22000.0, 40000.0])
NK = len(HK)
DIM = 2 * NK + 6
DEG = math.pi / 180.0
UNIT = np.array([3.0 * DEG] * (2 * NK) + [0.05, 3.0, 0.5, 0.2] + [5.0, 5.0])      # one unit of theta in physical units


@dataclass(frozen=True)
class MPCConfig:
    """Settings: the best of 36 on 128 twin episodes."""
    iters: int = 2              # Gauss-Newton iterations per plan
    iters_first: int = 12       # at the first decision
    every: int = 5              # decisions between plans while coasting
    every_burn: int = 3         # and during the burn
    reg: float = 0.003          # weight on theta^2
    dampings: tuple = (1e-3, 1e-2, 1e-1, 1.0)
    tilt_max: float = 12.0      # deg
    spread: float = 1.0         # the plan is scored on several futures this many belief sd apart; 0: the belief mean alone
    futures: int = 5            # 3: expected, worse and better braking; 5: also drift to either side
    td_weight: float = 1.0      # weight of the touchdown term inside the plan, relative to the reward
    loss_weight: float = 1.0    # weight of the vehicle-loss term inside the plan
    u_max: float = 0.97         # largest throttle the braking curve may be planned with; the rest is reserve


# futures: rows of multiples of the belief sd in the order of estimator.FIELDS[:10] (propellant, ln axial, ln normal, ln thrust,
# wind east, wind north, slosh x 4).  Rows 2 and 3 brake worse and better than expected, rows 4 and 5 drift both ways.
FUTURES = np.array([[0.0] * 10, [0.7, -1, 0, -1, 0, 0, 0, 0, 0, 0], [-0.7, 1, 0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0.7, 0, 1, 1, 0, 0, 0, 0], [0, 0, -0.7, 0, -1, -1, 0, 0, 0, 0]])


class Ctx(NamedTuple):
    """What a plan hands to the law besides its parameters."""
    est: policies.Est           # multipliers of the nominal tables and wind
    curve: policies.Curve
    m_end: jax.Array


class MPCCarry(NamedTuple):
    """Memory of the controller."""
    theta: jax.Array
    ctx: Ctx
    est: policies.Est
    belief: estimator.Belief
    started: jax.Array
    ask: jax.Array
    tick: jax.Array


def gains_of(theta, u_max=0.97) -> policies.RuleGains:
    """Gains of the terminal law under the plan `theta`."""
    g = policies.TWIN_GAINS          # the planner may use nothing that was tuned on the plant
    d = theta[2 * NK:2 * NK + 4] * UNIT[2 * NK:2 * NK + 4]
    return g._replace(u_ref=jnp.clip(g.u_ref + d[0], 0.6, u_max), v_soft=jnp.clip(g.v_soft + d[1], 3.0, 30.0), a_soft=jnp.clip(g.a_soft + d[2], 1.0, 6.0), h_lead=g.h_lead + d[3])


def make_ctx(veh, theta, est, m_end, u_max=0.97) -> Ctx:
    """Braking curve that belongs to `theta`."""
    return Ctx(est, policies.braking_curve(veh, gains_of(theta, u_max), est, m_end, jc.TWIN), m_end)


def law(veh, theta, ctx: Ctx, o, tilt_max):
    """The parametrised guidance law: action from instruments."""
    g, est, cv = gains_of(theta), ctx.est, ctx.curve
    pos, vel, hgt = o["nav_pos"], o["nav_vel"], o["height"]
    m = veh.m_dry + 1000.0 * o["propellant_book"]
    sink = -vel[2]
    lit = o["burn_time"] > 0.0
    k = theta[:2 * NK].reshape(NK, 2)
    x = fast.interp(hgt, jnp.asarray(HK, hgt.dtype), jnp.arange(NK, dtype=hgt.dtype))
    knot = jnp.stack([fast.interp(x, jnp.arange(NK, dtype=x.dtype), k[:, i]) for i in range(2)]) * 3.0 * DEG
    lim = tilt_max * DEG
    knot = lim * jnp.tanh(knot / lim)
    rot = jc.quat_to_mat(o["attitude"])
    thr = policies.throttle_for(veh, g, est, cv, hgt, pos[2], sink, jnp.sqrt(jnp.sum(vel ** 2)) + 1e-6, m, rot[2, 2], o["legs"], jc.TWIN)
    ask = jnp.clip((fast.interp(sink, cv.v, cv.h) + g.h_lead * sink - hgt) / 400.0, -1.0, 1.0)
    ask = jnp.where(lit, 1.0, ask)
    # terminal law of policies.rule_act towards the aim point
    va = vel - jnp.concatenate([estimator.sounding_wind(o["sounding"], pos[2]) + est.wind, jnp.zeros(1, vel.dtype)])
    sa = jnp.sqrt(jnp.sum(va ** 2)) + 1e-6
    hat = -va / sa
    loss, drag, q, mach = policies.axial(veh, pos[2], sa, o["legs"], jc.TWIN)
    f_thr = est.k_thr * jnp.maximum(o["chamber_pressure"] * veh.f_vac - loss, 0.0)
    ca = jc.ca_body(jc.TWIN, mach, o["legs"])
    qa = q * veh.area
    tt = jnp.maximum(fast.interp(sink, cv.v, cv.t), g.t_min)
    a_now = (rot @ o["specific_force"])[:2]
    aim = theta[2 * NK + 4:] * UNIT[2 * NK + 4:]
    vl = vel[:2] + g.t_lead * a_now
    pl = pos[:2] - aim + g.t_lead * vel[:2] + 0.5 * g.t_lead ** 2 * a_now
    a_tot = -12.0 * pl / tt ** 2 - 6.0 * vl / tt
    a_poly = a_tot - (f_thr + est.k_acc * drag) / m * hat[:2]
    eff = (f_thr - qa * (policies.C_LAT - ca)) / m
    e = a_poly * eff / (eff ** 2 + 4.0)
    a_mag = g.alpha_max_deg * DEG
    e = e * jnp.minimum(1.0, a_mag / (jnp.sqrt(jnp.sum(e ** 2)) + 1e-9))
    slow = jnp.clip((sa - 15.0) / 15.0, 0.0, 1.0)
    z0, up = jnp.zeros(1, vel.dtype), jnp.array([0.0, 0.0, 1.0], vel.dtype)
    z_air, z_thr = hat + jnp.concatenate([e, z0]), up + jnp.concatenate([a_tot * m / jnp.maximum(f_thr, 0.6 * m * 9.81), z0])
    z = slow * z_air + (1 - slow) * z_thr + jnp.concatenate([knot, z0])
    z = z / jnp.sqrt(jnp.sum(z ** 2))
    lt = g.tilt_max_deg * DEG * jnp.clip(0.25 + (hgt - 3.0) / 25.0, 0.25, 1.0)
    zl = jnp.sqrt(z[0] ** 2 + z[1] ** 2 + 1e-12)
    sc = jnp.minimum(1.0, jnp.sin(lt) / zl)
    zt = jnp.stack([z[0] * sc, z[1] * sc, jnp.sqrt(1.0 - (zl * sc) ** 2)])
    w = jnp.where(lit, jnp.clip((g.v_terminal + 5.0 - sink) / 10.0, 0.0, 1.0), 0.0)      # blend over 10 m/s of sink rate
    tilt = w * policies.tilt_action(vel, zt) + (1.0 - w) * knot
    return jnp.concatenate([jnp.clip(tilt, -15.0 * DEG, 15.0 * DEG), jnp.stack([thr, ask])])


def measured_thrust(veh, o, mean, est):
    """Belief mean with the thrust multiplier that reproduces the measured thrust-to-mass ratio once the engine has burnt for 1.5 s.

    `est.k_thr` is the accelerometer's ratio relative to nominal thrust over the metered mass; the plan uses the believed mass."""
    r = (veh.m_dry + 1000.0 * mean[0]) / (veh.m_dry + 1000.0 * o["propellant_book"])
    return mean.at[3].set(jnp.where(o["burn_time"] > 1.5, jnp.log(est.k_thr * r), mean[3]))


class Planner:
    """Rollouts of the smooth twin under the law, and the optimiser."""

    def __init__(self, params: Params | None = None, cfg: MPCConfig = MPCConfig(), n_sub: int = 1):
        from .env import RocketLandingEnv
        p = params or default_params()
        self.p, self.cfg = p, cfg
        env = RocketLandingEnv(role="twin", obs_level="sensors_ideal", smooth=True, physics=replace(p, scn=replace(p.scn, n_sub=n_sub)))
        env.gusts = False
        self.env, self.prm = env, env.nominal_params()

    # ---- start state
    def state_from_belief(self, o, mean, ask):
        """Twin state from instruments and the reconstruction (order: estimator.FIELDS)."""
        from .env import Avionics, Inst, RocketState
        ty, z = mean.dtype, jnp.zeros((), mean.dtype)
        f = self.p.veh.of_ratio / (1 + self.p.veh.of_ratio)
        m = 1000.0 * jnp.maximum(mean[0], 0.05)
        y = jnp.concatenate([mean[10:16], o["attitude"] / jnp.linalg.norm(o["attitude"]), o["body_rate"], jnp.stack([m * f, m * (1 - f)]), mean[6:10], jnp.zeros(4, ty),
                             jnp.maximum(o["chamber_pressure"], 0.0)[None], o["gimbal_angle"], o["fin_angle"]]).astype(ty)
        s = o["sounding"]
        r = lambda a: jnp.sqrt(jnp.sum(a ** 2) + 1e-12)
        prof = jnp.stack([r(s[:2]), jnp.arctan2(s[1], s[0]), r(s[2:]), jnp.arctan2(s[3], s[2])]).astype(ty)
        inst = Inst(jnp.exp(mean[1]), jnp.exp(mean[2]), jnp.exp(mean[3]), z, m, z + f, prof, prof, z + 1.0, z + 8.0)
        lit = o["burn_time"] > 0.0
        t = o["time"].astype(ty)
        av = Avionics(o["nav_pos"], o["nav_vel"], 1000.0 * o["propellant_book"], o["height"], o["attitude_cmd"], jnp.zeros(2, ty), lit, lit & (o["engine"] < 0.5),
                      t - o["burn_time"], lit.astype(jnp.int32), o["legs"], ask)
        gust = mean[4:6] - estimator.sounding_wind(s, y[2])
        return self.finish(self.on_height(RocketState(y, t, jc.zero_ctrl(ty), gust, jnp.zeros(3, ty), None, inst, None, av), o["height"]))

    def futures(self, o, mean, sd, ask):
        """Planning states [K, ...]: the belief mean and, if cfg.spread > 0, other members of its spread."""
        z = jnp.asarray(FUTURES[:self.cfg.futures] * self.cfg.spread if self.cfg.spread > 0 else np.zeros((1, 10)), mean.dtype)
        return jax.vmap(lambda a: self.state_from_belief(o, mean.at[:10].add(a * sd[:10]), ask))(z)

    def on_height(self, st, height):
        """Put the twin's reference point so that its feet are `height` above the deck.

        The state's position is the centre of mass of the non-sloshing part, which the twin (no kerosene slosh) places
        elsewhere along the body than the plant does."""
        z = height + self.env._book(st.y[13] + st.y[14])[2] - self.p.veh.s_foot + self.p.plat.deck_height
        return st._replace(y=st.y.at[2].set(z), av=st.av._replace(pos=st.av.pos.at[2].set(z)))

    def finish(self, st):
        """Noise-free instrument sample for a planning state."""
        ctrl = jc.zero_ctrl(st.y.dtype)._replace(throttle=jnp.where(st.av.lit, 1.0, 0.0), legs=st.av.legs)
        sens, _ = self.env._measure(st.y, st.t, ctrl, st.gust, jnp.zeros(3, st.y.dtype), st.sea, st.inst, jax.random.PRNGKey(0))
        return st._replace(ctrl=ctrl, sens=sens, gps_bias=jnp.zeros(3, st.y.dtype))

    # ---- objective
    def weigh(self, costs):
        """Sum of the costs with the weights used in planning."""
        return costs["propellant"] + self.cfg.td_weight * costs["touchdown"] + self.cfg.loss_weight * costs["vehicle_loss"]

    def rollout(self, theta, st, est, m_end):
        """(cost, touchdown vector, propellant left, steps).  Forward-mode differentiable."""
        env, veh = self.env, self.p.veh
        ctx = make_ctx(veh, theta, est, m_end, self.cfg.u_max)
        key = jax.random.PRNGKey(0)

        def body(c):
            s, cost, done, n = c
            a = law(veh, theta, ctx, env._instruments(s), self.cfg.tilt_max)
            s, _, _, d, info = env.step(s, a, key, self.prm._replace(inst=st.inst))
            return s, cost + self.weigh(info["costs"]), d, n + 1

        s, cost, _, n = jax.lax.while_loop(lambda c: ~c[2] & (c[3] < 1500), body, (st, jnp.zeros((), st.y.dtype), jnp.zeros((), bool), jnp.zeros((), jnp.int32)))
        y = s.y
        zb = jc.quat_to_mat(y[6:10])[:2, 2]
        lim = jc.LIMITS
        td = jnp.concatenate([y[5:6] / lim["v_vert"], y[3:5] / lim["v_lat"], zb / DEG / lim["tilt_deg"], y[10:12] / DEG / lim["rate_dps"], y[:2] / 26.0])
        return cost, td, (y[13] + y[14]) / 1000.0, n

    def objective(self, theta, st, est, m_end):
        """Mean cost over the futures `st` [K, ...]; touchdown vectors of all of them; propellant left in the first."""
        c, td, prop, n = jax.vmap(lambda s: self.rollout(theta, s, est, m_end))(st)
        return c.mean() + self.cfg.reg * jnp.sum(theta ** 2), td.reshape(-1), prop[0], n

    def solve(self, theta, st, est, m_end, iters):
        """`iters` Gauss-Newton steps from `theta`: (theta, cost, propellant left, history of the cost)."""
        lam = jnp.asarray(self.cfg.dampings, theta.dtype)
        f = lambda t: self.objective(t, st, est, m_end)

        def step(c, _):
            th, best, prop = c

            def jvp(v):
                (_, td, _, _), (dc, dtd, _, _) = jax.jvp(f, (th,), (v,))
                return dc, dtd, td
            g, J, td = jax.vmap(jvp)(jnp.eye(DIM, dtype=th.dtype))
            g, J, td = jnp.nan_to_num(g), jnp.nan_to_num(J), td[0]
            w = 2.0 / (1.0 + td ** 2) + 10.0 * jnp.exp(-0.5 * ((jnp.abs(td) - 1.0) / 0.4) ** 2)      # log1p curvature, stiffer near a limit
            H = (J * w) @ J.T * (9.0 / td.shape[0]) + 2.0 * self.cfg.reg * jnp.eye(DIM, dtype=th.dtype)
            tr = jnp.trace(H) / DIM

            def cand(l):
                d = -jnp.linalg.solve(H + (l * tr + 1e-6) * jnp.eye(DIM, dtype=th.dtype), g)
                return th + jnp.clip(jnp.nan_to_num(d), -2.0, 2.0)
            ths = jax.vmap(cand)(lam)
            cs, _, ps, _ = jax.vmap(f)(ths)
            cs = jnp.where(jnp.isfinite(cs), cs, jnp.inf)
            i = jnp.argmin(cs)
            ok = cs[i] < best
            return (jnp.where(ok, ths[i], th), jnp.where(ok, cs[i], best), jnp.where(ok, ps[i], prop)), jnp.where(ok, cs[i], best)

        c0, _, p0, _ = f(theta)
        c0 = jnp.where(jnp.isfinite(c0), c0, jnp.inf)
        (theta, cost, prop), hist = jax.lax.scan(step, (theta, c0, p0), None, length=iters)
        return theta, cost, prop, jnp.concatenate([c0[None], hist])


def mpc_policy(cfg: MPCConfig = MPCConfig(), members: int = 64, params: Params | None = None) -> Policy:
    """The planner as a policy.  With `obs="belief"` it uses the reconstruction in the observation, otherwise it runs its own filter."""
    pr = params or default_params()
    pl = Planner(pr, cfg)
    flt = estimator.BoosterFilter(params, estimator.FilterConfig(members=members))
    veh = pr.veh

    def estimate(c: MPCCarry, o, k):
        k0, k1, k2 = jax.random.split(k, 3)
        fresh = flt.start(k0, o)[0]
        b = flt.analysis(flt.forecast(c.belief, o, k1), o, k2)[0]
        b = jax.tree.map(lambda x, y: jnp.where(c.started, x, y), b, fresh)
        q = flt.summary(b)
        return b, (q["mean"], q["std"])

    def apply(pp, carry: MPCCarry, obs, done, key):
        n = obs["time"].shape[0]
        if "belief_mean" in obs:
            belief, mean = carry.belief, (obs["belief_mean"], obs["belief_std"])
        else:
            belief, mean = jax.vmap(estimate)(carry, obs, jax.random.split(key, n))
        m = veh.m_dry + 1000.0 * obs["propellant_book"]
        est = jax.vmap(lambda e, o, mm: policies.update_estimates(veh, e, o, mm, model=jc.TWIN))(carry.est, obs, m)
        burning = obs["burn_time"] > 0.0
        due = jnp.where(burning, (carry.tick % cfg.every_burn == 0) & (obs["height"] > 5.0), carry.tick % cfg.every == 0)
        first = jnp.any(carry.tick == 0)

        def states(c, o, mu, e):
            mean, sd = mu
            sd = sd.at[3].set(jnp.where(o["burn_time"] > 1.5, 0.003, sd[3]))       # error of the measured ratio on twin episodes
            return pl.futures(o, measured_thrust(veh, o, mean, e), sd, c.ask)

        def replan(iters):
            st = jax.vmap(states)(carry, obs, mean, est)

            def one(c, s, e, d):
                th, _, prop, _ = pl.solve(c.theta, s, e, c.ctx.m_end, iters)
                m_end = veh.m_dry + 1000.0 * jnp.clip(prop, 0.0, 13.0)
                new = make_ctx(veh, th, e, m_end, cfg.u_max)
                return jax.tree.map(lambda a, b: jnp.where(d, a, b), (th, new), (c.theta, c.ctx))
            return jax.vmap(one)(carry, st, est, due)
        k = jnp.where(first, 2, jnp.where(jnp.any(due), 1, 0))
        theta, ctx = jax.lax.switch(k, [lambda: (carry.theta, carry.ctx), lambda: replan(cfg.iters), lambda: replan(cfg.iters_first)])
        a = jax.vmap(lambda t, c, o: law(veh, t, c, o, cfg.tilt_max))(theta, ctx, obs)
        return a, MPCCarry(theta, ctx, est, belief, jnp.ones(n, bool), a[:, 3], carry.tick + 1)

    def init(n):
        c = init_carry(flt)
        return jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), c)
    return Policy(apply, init)


def init_carry(flt) -> MPCCarry:
    """Memory at the start of an episode."""
    r = policies.rule_init()
    z = jnp.zeros(())
    return MPCCarry(jnp.zeros(DIM), Ctx(r.est, r.curve, z + default_params().veh.m_dry + 6000.0), r.est, flt.init(jax.random.PRNGKey(0)), jnp.zeros((), bool), z - 1.0,
                    jnp.zeros((), jnp.int32))

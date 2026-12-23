# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Receding-horizon loop shared by the planners of this package.

Each control step: (1) update the belief from the new readings and the action applied last; (2) if a new plan is due,
take scenarios from the belief, predict them over the computing delay, and improve the shifted previous plan;
(3) apply the action of the plan in force. With ``delay = 1`` a plan computed from the reading at step k acts from
step k + 1 on: the controller pays one control period for computing. The first plan of an episode is computed
from the first reading before the episode starts to move.

Nothing here touches the plant: the inputs are observations, the controller's own actions and twin parameters.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp

from physical_gym.core import spaces as S
from physical_gym.core.env import tree_where
from physical_gym.core.rollout import Policy
from .problem import Problem, make_problem, plan_value, shift_plan, simulate, split_state


@dataclass
class LoopConfig:
    horizon: int = 25              # decisions in the plan
    hold: int = 1                  # control steps between two decisions
    interp: str = "hold"           # "hold" or "linear" between decisions
    replan: int = 1                # control steps between two solves
    delay: int = 1                 # control steps a solve takes (0 = instantaneous)
    scenarios: int = 1             # 1: belief mean (certainty equivalence); m > 1: m draws from the belief share one plan
    first_candidates: int = 64     # plans screened at the start of an episode
    first_starts: int = 4          # best of them that are optimised
    first_iterations: int = 0      # iterations of the first solve; 0: same as later solves
    later_starts: int = 1          # plans optimised in every later solve: the shifted old plan and, beyond 1, the best of the
                                   # screened starting plans, so that the controller can leave a local optimum
    problem_options: Any = None    # dict for the problem factory
    num_checkpoints: int = 1
    solve_batch: int = 0           # plants solved side by side; 0: all. Limits the memory, does not change the plans


class Plan(NamedTuple):
    w: jax.Array         # [K, d] decisions
    zs: jax.Array        # [K, n] nominal states at the decisions (iLQR), else zeros of width 0
    gains: jax.Array     # [K, d, n]
    cost: jax.Array      # predicted cost of the plan
    c0: jax.Array        # clock at the start of the plan
    dc: jax.Array        # clock per planning step


class LoopState(NamedTuple):
    belief: Any
    k: jax.Array         # control steps since the start of the episode
    last: jax.Array      # action applied last
    plan: Plan
    du: jax.Array        # feedback correction of the decision in force


class Solver(NamedTuple):
    first: Callable      # (xs, ps, w) -> (w, zs, gains, cost)
    next: Callable       # same
    feedback: bool = False


def default_candidates(cfg: LoopConfig, d: int):
    """Constant plans plus smooth random ones; fixed, so that a controller is a deterministic function."""
    from ..planners import colored_noise
    k = cfg.horizon
    n = cfg.first_candidates
    n_const = min(9, n) if d == 1 else 1
    const = jnp.linspace(-0.9, 0.9, n_const) if n_const > 1 else jnp.zeros(1)
    out = [jnp.broadcast_to(const[:, None, None], (n_const, k, d))]
    if n > n_const:
        z = colored_noise(jax.random.PRNGKey(0), 2.0, (n - n_const, d), k)
        out.append(jnp.clip(0.7 * jnp.moveaxis(z, -1, -2), -1.0, 1.0))
    return jnp.concatenate(out)


def _mean_state(members):
    return jax.tree.map(lambda x: jnp.mean(x, 0) if jnp.issubdtype(x.dtype, jnp.floating) else x[0], members)


class Belief(NamedTuple):
    """Where planning states come from: the estimator's belief, or the observation when the state is observed."""
    init: Any            # memory of one environment
    track: Callable      # (belief, last action, k, obs, first, key, pp) -> belief
    starts: Callable     # (pp, belief, obs, k, key) -> m planning states with parameters (xs, ps)
    shapes: Any          # xs of ``starts`` as shapes
    unflatten: Callable  # flat observation batch -> observation pytree


def make_belief(pair, prob: Problem, m: int = 1) -> Belief:
    twin, est, space = pair.twin, prob.estimator, pair.plant.observation_space()
    key0 = jax.random.PRNGKey(0)
    one = lambda pp: pp if m == 1 else jax.tree.map(lambda x: x[0], pp)

    def track(belief, last, k, obs, first, key, pp):
        if est is None:
            return belief
        if hasattr(est, "observe"):          # filter whose prior is part of the policy parameters
            return est.observe(belief, obs, first, key, one(pp))
        b0, _ = est.start(key, obs)
        b1, _ = est.advance(belief, twin.decode(last), obs, k, key)
        return tree_where(first, b0, b1)

    def starts(pp, belief, obs, k, key):
        k1, _ = jax.random.split(key)
        ks = jnp.broadcast_to(jax.random.PRNGKey(17), (m, 2))      # one disturbance realisation for every plan
        if est is None:
            s = prob.from_obs(obs, one(pp), k)
            ss = jax.tree.map(lambda x: jnp.broadcast_to(x, (m,) + jnp.shape(x)), s)
        elif m == 1:
            mean = est.mean_state(belief) if hasattr(est, "mean_state") else _mean_state(est.ensemble(belief, k1, 32))
            ss = jax.tree.map(lambda x: x[None], mean)
        else:
            ss = est.ensemble(belief, k1, m)
        pm = jax.tree.map(lambda x: x[None], pp) if m == 1 else pp
        return jax.vmap(prob.start)(ss, pm, ks)

    def unflatten(obs):
        if not isinstance(obs, (dict, tuple)) and isinstance(space, (S.Dict, S.Tuple)):
            from ..planners import unflatten_obs
            return jax.vmap(lambda x: unflatten_obs(space, x))(obs)
        return obs

    p0 = prob.params
    pp0 = p0 if m == 1 else jax.tree.map(lambda x: jnp.broadcast_to(x, (m,) + jnp.shape(x)), p0)
    obs0 = jax.eval_shape(lambda: pair.plant.reset(key0)[1])      # shapes only
    if est is None:
        belief0 = ()
    elif hasattr(est, "observe"):
        belief0 = est.blank()
    else:
        belief0 = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), jax.eval_shape(
            lambda o: est.start(key0, o)[0], obs0))
    shapes = jax.eval_shape(lambda b, o: starts(pp0, b, o, jnp.int32(0), key0), belief0, obs0)
    return Belief(belief0, track, starts, shapes[0], unflatten)


class Controller(NamedTuple):
    carry0: LoopState        # one environment
    batch: Callable          # (pp, carry, obs, first, key) -> (u [E, d], carry)
    problem: Problem


def make_controller(pair, cfg: LoopConfig, build: Callable, problem: Problem | None = None) -> Controller:
    """``build(prob, cfg) -> Solver``. ``pp`` of the returned loop is a pytree of twin parameters for one plant, or
    for the scenarios with a leading axis of length ``cfg.scenarios``."""
    prob = make_problem(pair, cfg.problem_options) if problem is None else problem
    solver = build(prob, cfg)
    d, m = prob.act_dim, cfg.scenarios
    belief_ = make_belief(pair, prob, m)
    starts = belief_.starts
    cands = prob.candidates if prob.candidates is not None else default_candidates(cfg, d)

    tick = prob.tick or (lambda x, u, p: prob.step(x, u, p)[0])
    timed = prob.clock is None

    def clock(xs, k):
        return jnp.asarray(k, jnp.float32) if timed else jnp.mean(jax.vmap(prob.clock)(xs))

    def based(xs, k):
        """States ready for a new plan, with the plan's origin and step size."""
        if prob.rebase is not None:
            xs = jax.vmap(prob.rebase)(xs)
        return xs, clock(xs, k), jnp.float32(1.0) if prob.unit is None else jnp.mean(jax.vmap(prob.unit)(xs))

    def where_in(plan, c):
        """Position of clock value c inside a plan, in planning steps."""
        return jnp.maximum((c - plan.c0) / plan.dc, 0.0)

    def screened(xs, ps, n):
        """The n cheapest starting plans."""
        c = jax.vmap(lambda w: jnp.mean(jax.vmap(lambda x, p: simulate(prob, x, p, w, cfg.hold, cfg.interp))(xs, ps)))(cands)
        return cands[jax.lax.top_k(-jnp.where(jnp.isfinite(c), c, jnp.inf), min(n, cands.shape[0]))[1]]

    def best_of(plans):
        i = jnp.argmin(jnp.where(jnp.isfinite(plans[3]), plans[3], jnp.inf))
        return jax.tree.map(lambda x: x[i], plans)

    def first_plan(xs, ps):
        xs, c0, dc = based(xs, 0)
        return Plan(*best_of(jax.vmap(lambda w: solver.first(xs, ps, w))(screened(xs, ps, cfg.first_starts))), c0, dc)

    def later_plan(xs, ps, k, old, du):
        """Prediction over the computing delay with the plan in force, then a new solve from the shifted old plan."""
        for i in range(cfg.delay):
            u = jnp.clip(plan_value(old.w, where_in(old, clock(xs, k + i)), cfg.hold, cfg.interp) + du, -1.0, 1.0)
            xs = jax.vmap(lambda x, p: tick(x, u, p))(xs, ps)
        xs, c0, dc = based(xs, k + cfg.delay)
        w = shift_plan(old.w, where_in(old, c0), dc / old.dc, cfg.hold, cfg.interp)
        if cfg.later_starts <= 1:
            return Plan(*solver.next(xs, ps, w), c0, dc)
        ws = jnp.concatenate([w[None], screened(xs, ps, cfg.later_starts - 1)])
        return Plan(*best_of(jax.vmap(lambda w: solver.next(xs, ps, w))(ws)), c0, dc)

    # -- shapes of the memory
    x0_shape = jax.tree.map(lambda x: jnp.zeros(x.shape[1:], x.dtype), belief_.shapes)
    split = split_state(x0_shape)
    n = split.size if solver.feedback else 0
    zero_plan = Plan(jnp.zeros((cfg.horizon, d)), jnp.zeros((cfg.horizon, n)), jnp.zeros((cfg.horizon, d, n)),
                     jnp.float32(0.0), jnp.float32(0.0), jnp.float32(1.0))
    carry0 = LoopState(belief_.init, jnp.int32(0), jnp.zeros(d), zero_plan, jnp.zeros(d))

    if solver.feedback and not timed:
        raise ValueError("feedback between solves needs a plan over control steps")

    def correction(plan, xs, j, du):
        if not solver.feedback:
            return du
        j = jnp.round(j).astype(jnp.int32)
        i = jnp.clip(j // cfg.hold, 0, cfg.horizon - 1)
        z = jax.vmap(split.vec)(xs)[0]
        new = plan.gains[i] @ (z - plan.zs[i])
        return jnp.where(j % cfg.hold == 0, jnp.where(jnp.isfinite(new), new, 0.0), du)

    def over_plants(f, *a):
        if cfg.solve_batch and cfg.solve_batch < jax.tree.leaves(a)[0].shape[0]:
            return jax.lax.map(lambda x: f(*x), a, batch_size=cfg.solve_batch)
        return jax.vmap(f)(*a)

    def batch(pp, carry, obs, first, key, idle=None):
        e = first.shape[0]
        obs = belief_.unflatten(obs)
        ks = jax.vmap(lambda i: jax.random.split(i, 2))(jax.random.split(key, e))
        fresh = jax.tree.map(lambda x: jnp.broadcast_to(x, (e,) + jnp.shape(x)), carry0)
        belief = jax.vmap(lambda *a: belief_.track(*a, pp))(carry.belief, carry.last, carry.k, obs, first, ks[:, 0])
        c = jax.vmap(tree_where)(first, fresh, carry)
        xs, ps = jax.vmap(lambda b, o, k, kk: starts(pp, b, o, k, kk))(belief, obs, c.k, ks[:, 1])

        plan = jax.lax.cond(jnp.any(first), lambda: jax.vmap(tree_where)(first, over_plants(first_plan, xs, ps), c.plan),
                            lambda: c.plan)
        due = ~first & (c.k % cfg.replan == 0)
        if idle is not None:
            due = due & ~idle
        new = jax.lax.cond(jnp.any(due), lambda: jax.vmap(tree_where)(
            due, over_plants(later_plan, xs, ps, c.k, plan, c.du), plan), lambda: plan)
        use = new if cfg.delay == 0 else plan
        j = jax.vmap(lambda x, k, pl: where_in(pl, clock(x, k)))(xs, c.k, use)
        du = jax.vmap(correction)(use, xs, j, c.du)
        u = jax.vmap(lambda pl, j, v: jnp.clip(plan_value(pl.w, j, cfg.hold, cfg.interp) + v, -1.0, 1.0))(use, j, du)
        if cfg.delay:
            du = jnp.where(due[:, None], 0.0, du)
        return u, LoopState(belief, c.k + 1, u, new, du)

    if cfg.delay not in (0, 1):
        raise ValueError("delay must be 0 or 1 control steps")
    if not 1 <= cfg.replan <= cfg.horizon * cfg.hold:
        raise ValueError("replan must lie inside the horizon")
    return Controller(carry0, batch, prob)


def as_core_policy(pair, ctrl: Controller, pp) -> Policy:
    """The controller as a batched ``physical_gym.core.Policy`` on the environment's own action space.
    ``rollout(auto_reset=False)`` keeps flagging a finished episode as ``done``; a problem that recognises a first
    observation (``starts_episode``) spends no search on finished episodes."""
    fresh = ctrl.problem.starts_episode

    def apply(params, carry, obs, done, key):
        first = done if fresh is None else done & jax.vmap(fresh)(obs)
        idle = done & ~first
        if ctrl.problem.finished is not None:
            idle = idle | (jax.vmap(ctrl.problem.finished)(obs) & ~first)
        u, carry = ctrl.batch(pp if params is None else params, carry, obs, first, key, idle)
        return jax.vmap(pair.twin.decode)(u), carry
    return Policy(apply, lambda n: jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), ctrl.carry0))

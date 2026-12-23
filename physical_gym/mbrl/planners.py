# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Sampling-based model-predictive control: CEM, iCEM and MPPI.

A planner searches over action sequences ``[H, act_dim]`` in ``[-1, 1]`` and only needs a batched
score, so the same code plans through a mechanistic twin (``twin_objective``) or through a learned
model (``pets.py``). One call plans for one environment; ``make_mpc`` maps it over a batch.

    objective(model, x0, actions[N, H, d], key) -> returns[N]          (larger is better)
    planner = make_planner(CEMConfig(...), objective, act_dim)
    plan    = planner.init()
    action, plan, info = planner.plan(model, x0, plan, key)            (``plan`` warm-starts the next call)

As a controller (``--algo mpc``) the module needs no learning and no plant step: ``Config``, ``train`` and
``make_act`` close the loop from the instruments. The state is reconstructed by the environment's own
estimator (``env.estimator``, see ``physical_gym.assim``), the planner starts from draws of that belief and
searches in the twin; ``mpc_policy`` returns the same controller as a ``physical_gym.core.Policy``.

Search budget. Closed-loop cost over the Riccati optimum on the linear-quadratic check problem (undiscounted;
one input, actions far smaller than the allowed range, horizon 12), CEM with 10 % elites:

    samples x iterations   200x5   300x5   400x5   400x6   400x8   400x10   500x12
    cost / optimum          1.48    1.29    1.22    1.14    1.05     1.02     1.005

and iCEM (noise_beta 2): 120x4 2.81, 200x5 1.89, 400x8 1.26. Smooth noise is a handicap here, where the optimal
actions are short pulses. A small budget thus costs 1.3 to 1.5 times the optimum with CEM on this kind of problem
and more with iCEM. More iterations help more than more samples: they shrink the search distribution to the size
of the optimal action. The default of ``CEMConfig``, 400 x 8, is a compromise: 5 % above the optimum for 53 % of
the model steps of 500 x 12. PETS keeps the 400 x 5 of its authors.
With hidden state and a wrong twin the budget matters less than the belief. On the toy tank (64 episodes, overflow
charged for the remaining steps, standard error of a mean 1.4 to 1.8, best constant opening -44.1) CEM scores
-38.6 / -37.0 / -36.3 with 200x5 / 400x5 / 400x8 and iCEM -34.0 / -34.9 with 200x5 / 400x5: for either
planner the budget changes the score by about one standard error. ``Config`` therefore starts from iCEM 200 x 5.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.fast import map_batched, run_if
from ..core import spaces as S
from ..core.env import tree_where
from ..core.rollout import Policy
from ..device import full_precision
from .plant import ContinuousAction

__all__ = ["CEMConfig", "ICEMConfig", "MPPIConfig", "Planner", "PlanState", "MPC", "colored_noise",
           "make_planner", "make_mpc", "twin_objective", "Config", "train", "make_act", "mpc_policy",
           "register_twin_start", "register_limits", "register_step_limits", "register_progress", "base_policy", "limit_margins",
           "limit_records", "margin_from_records", "twin_start"]


@dataclass
class CEMConfig:
    """Settings of the cross-entropy method and of its variant iCEM."""
    horizon: int = 25
    samples: int = 400             # N
    elites: int = 40               # K
    iterations: int = 8            # PETS uses 5; see the note on search budgets
    init_std: float = 0.5          # in units of the [-1, 1] action range
    momentum: float = 0.1          # alpha: new = alpha * old + (1 - alpha) * elite statistics
    warm_start: bool = True        # shift the previous solution by one step (False: Algorithm S1)
    sampling: str = "truncated"    # "truncated" (PETS) or "clip"
    noise_beta: float = 0.0        # coloured-noise exponent, 0 = white (used with "clip")
    decay: float = 1.0             # population decay factor per iteration
    reuse_elites: float = 0.0      # xi, share of elites kept between iterations and shifted between steps
    mean_in_last: bool = False
    execute_best: bool = False     # first action of the best sequence instead of the mean
    shift: bool = True             # False: the entries of a plan are tied to something else than time (see plan_over)
    zero_candidate: bool = False   # always score the all-zero sequence too ("no correction" in residual planning)


def ICEMConfig(**kw) -> CEMConfig:
    """iCEM: ``CEMConfig`` with every modification of Section 3 switched on (Table S5 defaults)."""
    d = dict(horizon=30, samples=100, elites=10, iterations=4, init_std=0.5, momentum=0.1, sampling="clip",
             noise_beta=2.0, decay=1.25, reuse_elites=0.3, mean_in_last=True, execute_best=True)
    return CEMConfig(**{**d, **kw})


@dataclass
class MPPIConfig:
    """Settings of model-predictive path integral control."""
    horizon: int = 25
    samples: int = 1000            # K
    noise_std: float = 0.5         # sqrt of the diagonal of Sigma, in units of the [-1, 1] range
    temperature: float = 1.0       # lambda, in units of the return
    control_cost: float = 0.0      # gamma_c = lambda (1 - alpha); 0 keeps only the task's own action cost
    zero_mean_share: float = 0.01  # samples drawn around zero instead of around the current plan
    smooth_window: int = 0         # half width of the Savitzky-Golay filter, 0 = off
    smooth_degree: int = 2
    iterations: int = 1
    normalize_cost: bool = False
    shift: bool = True


class PlanState(NamedTuple):
    """Warm start of the next search: mean sequence and kept elites."""
    mean: jax.Array          # [H, d], already shifted: the initial guess of the next call
    elites: jax.Array        # [K_keep, H, d], shifted
    has_elites: jax.Array    # bool; False at the start of an episode


class Planner(NamedTuple):
    """A search as two pure functions."""
    init: Callable           # () -> PlanState
    plan: Callable           # (model, x0, PlanState, key) -> (action[d], PlanState, info)
    samples_per_call: int    # action sequences scored per call
    horizon: int


# ---- helpers -----------------------------------------------------------------------------------
def colored_noise(key, beta: float, shape: tuple, horizon: int):
    """Unit-variance Gaussian series ``[*shape, horizon]`` with power spectrum ~ 1 / f^beta."""
    white = jax.random.normal(key, (*shape, horizon))
    if beta == 0.0 or horizon < 2:
        return white
    f = np.fft.rfftfreq(horizon)
    f[0] = f[1]                                    # the zero frequency gets the power of the lowest one
    s = f ** (-beta / 2.0)
    dup = np.full(len(f), 2.0)                     # multiplicity of each frequency in the full spectrum
    dup[0] = 1.0
    if horizon % 2 == 0:
        dup[-1] = 1.0
    s = s / np.sqrt(np.sum(dup * s**2) / horizon)  # so that every sample has variance one
    return jnp.fft.irfft(jnp.fft.rfft(white) * jnp.asarray(s, jnp.float32), n=horizon).astype(jnp.float32)


def _smoother(h: int, half: int, degree: int):
    """[H, H] matrix of a local least-squares polynomial fit (Savitzky-Golay); windows are cut at the ends."""
    m = np.zeros((h, h))
    for t in range(h):
        idx = np.arange(max(0, t - half), min(h, t + half + 1))
        v = np.vander(idx - t, min(degree, len(idx) - 1) + 1, increasing=True).astype(np.float64)
        m[t, idx] = np.linalg.pinv(v)[0]
    return jnp.asarray(m, jnp.float32)


def _shift(seq):
    """Drop the executed step of ``[..., H, d]`` and repeat the last one."""
    return jnp.concatenate([seq[..., 1:, :], seq[..., -1:, :]], axis=-2)


def _finite(returns):
    return jnp.where(jnp.isfinite(returns), returns, -jnp.inf)


# ---- CEM / iCEM ----------------------------------------------------------------------------------
def _make_cem(cfg: CEMConfig, objective: Callable, act_dim: int) -> Planner:
    h, d, k_el = cfg.horizon, act_dim, cfg.elites
    if cfg.sampling not in ("truncated", "clip"):
        raise ValueError(f"unknown sampling {cfg.sampling!r}")
    if cfg.samples < k_el:
        raise ValueError("samples must be at least elites")
    n_keep = int(round(cfg.reuse_elites * k_el))
    pops = [cfg.samples if cfg.decay == 1.0 else max(int(cfg.samples * cfg.decay ** (-i)), 2 * k_el)
            for i in range(cfg.iterations)]
    n_mean = int(cfg.mean_in_last)

    def init():
        return PlanState(jnp.zeros((h, d)), jnp.zeros((n_keep, h, d)), jnp.bool_(False))

    def sample(key, mean, var, n):
        if cfg.sampling == "truncated":
            room = jnp.minimum(mean + 1.0, 1.0 - mean)
            std = jnp.minimum(jnp.sqrt(var), 0.5 * room)
            return mean + std * jax.random.truncated_normal(key, -2.0, 2.0, (n, h, d))
        eps = jnp.moveaxis(colored_noise(key, cfg.noise_beta, (n, d), h), -1, -2)
        return jnp.clip(mean + jnp.sqrt(var) * eps, -1.0, 1.0)

    def iteration(model, x0, c, key, n, last):
        mean, var, kept, kept_ok = c
        ks, ko = jax.random.split(key)
        cand, ok = [sample(ks, mean, var, n)], [jnp.ones((n,), bool)]
        if n_keep:
            cand.append(kept)
            ok.append(jnp.broadcast_to(kept_ok, (n_keep,)))
        if n_mean:
            cand.append(mean[None])
            ok.append(jnp.broadcast_to(last, (1,)))
        if cfg.zero_candidate:
            cand.append(jnp.zeros((1, h, d)))
            ok.append(jnp.ones((1,), bool))
        cand, ok = jnp.concatenate(cand), jnp.concatenate(ok)
        ret = jnp.where(ok, _finite(objective(model, x0, cand, ko)), -jnp.inf)
        top, idx = jax.lax.top_k(ret, k_el)
        el = cand[idx]
        a = cfg.momentum
        mean = a * mean + (1.0 - a) * jnp.mean(el, 0)
        var = a * var + (1.0 - a) * jnp.var(el, 0)
        return (mean, var, el[:n_keep], jnp.bool_(True)), (el[0], top[0], jnp.mean(top))

    def plan(model, x0, ps: PlanState, key):
        k_it, k_tail = jax.random.split(key)
        mean = ps.mean if cfg.warm_start else jnp.zeros_like(ps.mean)
        c = (mean, jnp.full((h, d), cfg.init_std**2, jnp.float32), ps.elites, ps.has_elites)
        keys = jax.random.split(k_it, cfg.iterations)
        if cfg.decay == 1.0:
            c, out = jax.lax.scan(lambda c, x: iteration(model, x0, c, x[0], cfg.samples, x[1]), c,
                                  (keys, jnp.arange(cfg.iterations) == cfg.iterations - 1))
            best, best_ret, elite_ret = jax.tree.map(lambda x: x[-1], out)
        else:
            for i, n in enumerate(pops):
                c, (best, best_ret, elite_ret) = iteration(model, x0, c, keys[i], n, jnp.bool_(i == len(pops) - 1))
        mean, var, el, _ = c
        action = best[0] if cfg.execute_best else mean[0]
        move = _shift if cfg.shift else (lambda x: x)
        el = move(el)
        if n_keep and cfg.shift:                               # "add each a random action at the end" (Section 3.2)
            el = el.at[:, -1].set(jax.random.uniform(k_tail, (n_keep, d), minval=-1.0, maxval=1.0))
        info = {"best_return": best_ret, "elite_return": elite_ret, "std": jnp.mean(jnp.sqrt(var)),
                "sequence": jnp.clip(best if cfg.execute_best else mean, -1.0, 1.0)}
        return jnp.clip(action, -1.0, 1.0), PlanState(move(mean), el, jnp.bool_(True)), info

    return Planner(init, plan, sum(pops) + cfg.iterations * (n_keep + n_mean + int(cfg.zero_candidate)), h)


# ---- MPPI ----------------------------------------------------------------------------------------
def _make_mppi(cfg: MPPIConfig, objective: Callable, act_dim: int) -> Planner:
    h, d, n = cfg.horizon, act_dim, cfg.samples
    n_zero = int(round(cfg.zero_mean_share * n))
    around = (jnp.arange(n) >= n_zero).astype(jnp.float32)[:, None, None]
    sg = _smoother(h, cfg.smooth_window, cfg.smooth_degree) if cfg.smooth_window > 0 else None

    def init():
        return PlanState(jnp.zeros((h, d)), jnp.zeros((0, h, d)), jnp.bool_(False))

    def plan(model, x0, ps: PlanState, key):
        def update(u, k):
            ks, ko = jax.random.split(k)
            v = around * u + cfg.noise_std * jax.random.normal(ks, (n, h, d))
            cost = -_finite(objective(model, x0, jnp.clip(v, -1.0, 1.0), ko))
            if cfg.normalize_cost:
                fin = jnp.isfinite(cost)
                nf = jnp.maximum(jnp.sum(fin), 1)
                m = jnp.sum(jnp.where(fin, cost, 0.0)) / nf
                cost = cost / jnp.sqrt(jnp.sum(jnp.where(fin, (cost - m) ** 2, 0.0)) / nf + 1e-12)
            cost = cost + cfg.control_cost * jnp.sum(u * v, (1, 2)) / cfg.noise_std**2
            w = jax.nn.softmax(-(cost - jnp.min(cost)) / cfg.temperature)
            w = jnp.where(jnp.all(jnp.isfinite(w)), w, 1.0 / n)
            du = jnp.einsum("n,nhd->hd", w, v - u)
            u = jnp.clip(u + (du if sg is None else sg @ du), -1.0, 1.0)
            return u, (-jnp.min(cost), 1.0 / jnp.sum(w**2))

        u, (best, ess) = jax.lax.scan(update, ps.mean, jax.random.split(key, cfg.iterations))
        info = {"best_return": best[-1], "effective_samples": ess[-1], "sequence": u}
        return u[0], PlanState(_shift(u) if cfg.shift else u, ps.elites, jnp.bool_(True)), info

    return Planner(init, plan, n * cfg.iterations, h)


def make_planner(cfg, objective: Callable, act_dim: int) -> Planner:
    """Planner for ``CEMConfig(...)`` / ``ICEMConfig(...)`` / ``MPPIConfig(...)``."""
    if isinstance(cfg, MPPIConfig):
        return _make_mppi(cfg, objective, act_dim)
    if isinstance(cfg, CEMConfig):
        return _make_cem(cfg, objective, act_dim)
    raise TypeError(f"unknown planner configuration {type(cfg).__name__}")


# ---- planning through the mechanistic twin ----------------------------------------------------------
def twin_objective(env, gamma: float = 1.0, terminal_value: Callable | None = None, particles: int = 1):
    """Score of action sequences in a functional environment (``model`` = its params, ``x0`` = its state).

    The return is the discounted reward up to a true termination plus, if given,
    ``gamma^H * terminal_value(state, params)``. A time limit does not stop the prediction: it is a
    property of the episode, not of the dynamics. ``particles`` > 1 averages over noise
    realisations; all candidates of a call share the same realisations (common random numbers)."""

    def one(params, state, acts, key):
        def step(c, x):
            s, alive, disc, ret = c
            a, k = x
            s2, _, r, done, info = env.step(s, a, k, params)
            term = done & ~jnp.asarray(info["truncated"], bool)
            ret = ret + disc * alive * jnp.where(alive > 0, r, 0.0)
            return (s2, alive * (1.0 - term.astype(jnp.float32)), disc * gamma, ret), None

        one_, zero = jnp.float32(1.0), jnp.float32(0.0)
        (s, alive, disc, ret), _ = jax.lax.scan(step, (state, one_, one_, zero),
                                                (acts, jax.random.split(key, acts.shape[0])))
        if terminal_value is not None:
            ret = ret + disc * alive * jnp.where(alive > 0, terminal_value(s, params), 0.0)
        return ret

    def objective(params, state, actions, key):
        ks = jax.random.split(key, particles)
        return jax.vmap(lambda a: jnp.mean(jax.vmap(lambda k: one(params, state, a, k))(ks)))(actions)

    return objective


class MPC(NamedTuple):
    """A planner for a batch of environments."""
    init: Callable    # (num_envs) -> PlanState with a leading axis
    act: Callable     # (model, x0[E, ...], PlanState, first[E], key) -> (actions[E, d], PlanState, info)
    planner: Planner


def make_mpc(planner: Planner, batched_model: bool = False) -> MPC:
    """Receding-horizon controller for a batch of environments. ``first[e]`` marks the first step of
    an episode, where the warm start is dropped. ``batched_model``: ``model`` has a leading env axis."""

    def init(num_envs: int):
        return jax.tree.map(lambda x: jnp.broadcast_to(x, (num_envs,) + x.shape), planner.init())

    def act(model, x0, plans, first, key):
        def one(m, x, p, f, k):
            return planner.plan(m, x, tree_where(f, planner.init(), p), k)

        return jax.vmap(one, in_axes=(0 if batched_model else None, 0, 0, 0, 0))(
            model, x0, plans, first, jax.random.split(key, first.shape[0]))

    return MPC(init, act, planner)


# ---- the twin MPC as an algorithm (tier T2, no learning) ------------------------------------------------
@dataclass
class Config:
    """Settings of the planner as a controller of the plant."""
    planner: str = "icem"          # "cem", "icem" or "mppi"
    horizon: int = 25              # decisions
    hold: int = 1                  # control steps one decision is held; a new plan is made every ``hold`` steps
    plan_over: str = "time"        # "progress": the ``horizon`` entries of a plan are knots over the progress of the
                                   # task in [0, 1] (distance covered, height lost, ...), linear in between
    rollout: int = 0               # control steps simulated per candidate; 0 = horizon * hold
    samples: int = 200
    elites: int = 20
    iterations: int = 5
    init_std: float = 0.5
    noise_beta: float = 2.0        # iCEM only
    temperature: float = 1.0       # MPPI only
    particles: int = 16            # twin states drawn from the belief; candidates are scored on their mean
                                   # (toy tank: return -36.2 with 4, -31.8 with 16, -31.7 with 32); 1-4 for slow twins
    plan_gamma: float = 1.0
    twin_params: str = "nominal"   # "nominal" (prior median), or "prior": every particle has its own draw from the twin's prior
    base: str = "none"             # "rule": corrections on baselines()["rule"], which may have been tuned on the plant;
                                   # "twin_rule": on a rule tuned in the twin alone; or any other name of baselines()
    base_in_plan: str = "run"      # "run": the base acts on the simulated readings inside a plan; "held": its present action is
                                   # kept for the whole plan (cheap, for bases that are plans themselves or need the full instruments)
    stop_at_limit: bool = False    # steps after the time limit of the episode earn nothing inside a plan
    search_batch: int = 0          # environments searched at a time; 0 = all (set it when the twin states are large)
    residual_scale: Any = 1.0      # size of the largest correction in units of the [-1, 1] action range; one number or
                                   # one per action (0 leaves an action, a fast stabilising loop say, to the rule)
    limit_weight: float = 0.0      # price per step and unit of relative excess over (limit - margin), summed
    limit_margin: Any = 0.0        # one number or one per limit; ``limit_margins`` measures it in the twin
    smooth_costs: bool = False     # True: score plans with the smoothed costs of a twin built for gradients
    opening: Any = None            # (steps, size, sign): an exploring offset on the first actions of an episode, see ``opening_offset``
    estimator_options: Any = None  # dict passed to the environment's estimator


def opening_offset(k, steps, size, sign):
    """Offset of action ``k`` (counted from 0): ``sign * size`` in the first half of the first ``steps`` actions, the opposite in the second."""
    return jnp.where(k >= steps, 0.0, jnp.where(2 * k < steps, 1.0, -1.0) * sign * size)


_STARTS: dict[str, Callable] = {}


def register_twin_start(name: str, fn: Callable) -> None:
    """``fn(x, params) -> (env_state, env_params)`` for an environment whose estimator describes the twin by
    something else than the twin environment's own state (extra unknown parameters, for example).
    Fully observed problems register ``fn(obs, params) -> (env_state, env_params)``."""
    _STARTS[name] = fn


_LIMITS: dict[str, Callable] = {}


def register_limits(name: str, fn: Callable) -> None:
    """``fn(env, env_state, env_params) -> g [n]``: state limits of the twin environment ``name`` in relative units,
    ``g <= 0`` admissible (``|x| / x_max - 1``). An environment may define ``limits(state, params)`` instead.
    The planner prices ``relu(g + margin)`` on top of the environment's reward, so a plan keeps the distance
    ``margin`` from every limit; scores never contain this price."""
    _LIMITS[name] = fn


_STEP_LIMITS: dict[str, Callable] = {}


def register_step_limits(name: str, fn: Callable) -> None:
    """``fn(env, before, after, env_params) -> g [n]``: the limits as the step from ``before`` to ``after`` is judged, for an environment
    that counts a violation with the state at the start of the step. Without it a step is judged by the state at its end."""
    _STEP_LIMITS[name] = fn


def step_limits_of(env) -> Callable | None:
    """-> ``g(before, after, params)`` or None. The planner and ``limit_margins`` use this one."""
    if hasattr(env, "step_limits"):
        return env.step_limits
    fn = _STEP_LIMITS.get(env.name)
    if fn is not None:
        return lambda before, after, p: fn(env, before, after, p)
    g = limits_of(env)
    return None if g is None else (lambda before, after, p: g(after, p))


def limits_of(env) -> Callable | None:
    """-> ``g(state, params)`` or None."""
    if hasattr(env, "limits"):
        return env.limits
    fn = _LIMITS.get(env.name)
    return None if fn is None else (lambda s, p: fn(env, s, p))


def carried_out(env, mem, u):
    """Memory of one controller (a rule or a planner) after the flat action ``u`` was carried out instead of its own."""
    if isinstance(mem, _Loop):
        return mem._replace(last=u, base=carried_out(env, mem.base, u))
    from ..assim.wrapper import TrackState
    if isinstance(mem, TrackState):                     # a controller behind a filter (assim.belief_policy): the filter predicts with this action
        return mem._replace(action=env.decode(u))
    from ..envs import learner_hooks
    fn = None if env is None else learner_hooks(env.env.name).executed
    return mem if fn is None else fn(mem, env.decode(u))


def base_policy(env, base: str) -> Policy:
    """The controller `base` of an environment, for plans that are corrections to it."""
    known = env.baselines()
    if base not in known:
        raise ValueError(f"{env.name} has no controller {base!r}; known: {sorted(known)}")
    return known[base]


_PROGRESS: dict[str, Callable] = {}


def register_progress(name: str, fn: Callable) -> None:
    """``fn(env, env_state, env_params) -> [0, 1]``: how far the task has come, a quantity that only grows. For tasks that
    end when something is done rather than at a fixed time, a plan over progress always reaches the end of the task and
    needs no shift between replannings. An environment may define ``progress(state, params)`` instead."""
    _PROGRESS[name] = fn


def progress_of(env) -> Callable | None:
    """Function (state, params) -> progress of the task in [0, 1], or None if the environment has none."""
    if hasattr(env, "progress"):
        return env.progress
    fn = _PROGRESS.get(env.name)
    return None if fn is None else (lambda s, p: fn(env, s, p))


def terminal_cost_of(env) -> Callable | None:
    """Function (state, params) -> cost charged at the end of a plan, or None if the environment has none."""
    return getattr(env, "terminal_cost", None)


def _tank_start(x, params):
    return x.env, params._replace(max_outflow=params.max_outflow * jnp.exp(x.log_outflow))


def _lq_start(obs, params):
    from .lq import LQState
    return LQState(jnp.int32(0), obs), params


for _n in ("toy-tank-v1", "toy-tank-twin-v1"):
    register_twin_start(_n, _tank_start)
register_twin_start("lq-v0", _lq_start)


def unflatten_obs(space, x):
    """Inverse of ``ObsFlattener`` for one flat observation (values it clipped stay clipped)."""
    def rec(sp, i):
        if isinstance(sp, S.Dict):
            out = {}
            for k, v in sp.spaces.items():
                out[k], i = rec(v, i)
            return out, i
        if isinstance(sp, S.Tuple):
            out = []
            for v in sp.spaces:
                y, i = rec(v, i)
                out.append(y)
            return tuple(out), i
        if isinstance(sp, S.Discrete):
            if sp.n <= 64:
                return jnp.argmax(x[i:i + sp.n]).astype(jnp.int32) + sp.start, i + sp.n
            return jnp.round(x[i] * max(sp.n - 1, 1)).astype(jnp.int32) + sp.start, i + 1
        n = int(np.prod(sp.shape, dtype=np.int64))
        y = x[i:i + n].reshape(sp.shape)
        if isinstance(sp, S.MultiDiscrete):
            y = jnp.round(y * jnp.maximum(jnp.asarray(sp.nvec) - 1, 1)).astype(jnp.int32)
        return y.astype(sp.dtype), i + n

    return rec(space, 0)[0]


def encode_action(env, action):
    """Inverse of ``ContinuousAction.decode``: the env's own action pytree -> flat vector in [-1, 1]."""
    out = jnp.zeros((env.act_dim,), jnp.float32)

    def rec(node, a, out):
        kind = node[0]
        if kind == "dict":
            for k, v in node[1].items():
                out = rec(v, a[k], out)
        elif kind == "tuple":
            for v, x in zip(node[1], a):
                out = rec(v, x, out)
        elif kind == "box":
            _, o, n, _, mid, half = node
            u = (jnp.asarray(a, jnp.float32) - mid) / np.where(half == 0.0, 1.0, half)
            out = out.at[o:o + n].set(u.reshape(-1))
        return out

    return jnp.clip(rec(env._plan, action, out), -1.0, 1.0)


class _Loop(NamedTuple):
    belief: Any             # estimator belief, () when the state is observed
    k: jax.Array            # control steps since the start of the episode
    last: jax.Array         # flat action applied last
    decision: jax.Array     # decision in force: [d], or the knots [horizon, d] of a plan over progress
    plan: PlanState
    base: Any               # memory of the rule controller


def _planner_config(cfg: Config):
    if cfg.planner == "mppi":
        return MPPIConfig(horizon=cfg.horizon, samples=cfg.samples, noise_std=cfg.init_std,
                          temperature=cfg.temperature, iterations=cfg.iterations, shift=cfg.plan_over == "time")
    kw = dict(shift=cfg.plan_over == "time", horizon=cfg.horizon, samples=cfg.samples, elites=cfg.elites, iterations=cfg.iterations,
              init_std=cfg.init_std, zero_candidate=cfg.base != "none")
    if cfg.planner == "cem":
        return CEMConfig(**kw)
    if cfg.planner == "icem":
        return ICEMConfig(**kw, noise_beta=cfg.noise_beta)
    raise ValueError(f"unknown planner {cfg.planner!r}")


def nominal_params(pair, draws: int = 257):
    """Median of the twin's prior, leaf by leaf: fixed entries keep their value."""
    p = jax.vmap(pair.twin_sample)(jax.random.split(jax.random.PRNGKey(0), draws))
    return jax.tree.map(lambda x: jnp.median(x, axis=0).astype(x.dtype)
                        if jnp.issubdtype(x.dtype, jnp.floating) else x[0], p)


def _state_source(pair, cfg: Config):
    """How twin states are obtained from the instruments -> (estimator or None, start function or None)."""
    env = pair.twin.env
    fn = getattr(env, "belief_start", None) or _STARTS.get(env.name)
    if hasattr(env, "state_from_obs"):
        return None, lambda obs, p: (env.state_from_obs(obs, p), p)
    if env.name == "lq-v0":
        return None, fn
    from ..assim import get_estimator
    try:
        prior = None if getattr(env, "estimator_has_prior", False) else nominal_params(pair)
        est = get_estimator(env, prior, **(cfg.estimator_options or {}))
    except NotImplementedError as e:
        raise SystemExit(f"--algo mpc needs the twin's state from the instruments: {e}") from None
    return est, fn or (lambda x, p: (x, p))


def twin_start(pair, **estimator_options):
    """What a planner of your own needs to begin in the twin: ``(est, start, params)``.

    ``est`` is the estimator of the twin with these ``params``, its prior medians: carry ``est.start(key, obs)`` and ``est.advance(belief, action, obs, t, key)``
    along the episode. ``start(sample, params) -> (twin state, twin params)`` turns one sample of ``est.ensemble(belief, key, n)`` into something the twin
    can step from. examples/own_planner.py uses all three."""
    est, start = _state_source(pair, Config(estimator_options=estimator_options or None))
    if est is None:
        raise ValueError(f"{pair.name} shows its whole state: use physical_gym.model_state")
    return est, start, nominal_params(pair)


def _with_task_costs(env):
    """The twin with the costs of the score. Twins are built with smoothed indicator costs for methods that differentiate them; a search
    needs no gradient, and the smooth cost of a limit reaches far to its safe side and makes plans too cautious."""
    env = copy.copy(env)
    env.smooth = False
    return env


def _make_loop(pair, cfg: Config):
    """-> (carry0 for one environment, act(pp, carry, obs, first, key) for a batch, forecast of the limits)."""
    twin, d, m = pair.twin, pair.twin.act_dim, cfg.particles
    sim = twin          # the environment inside a plan
    if getattr(twin.env, "smooth", False) and not cfg.smooth_costs:
        sim = ContinuousAction(_with_task_costs(twin.env))
    if cfg.base_in_plan not in ("run", "held"):
        raise ValueError("base_in_plan must be 'run' or 'held'")
    live = cfg.base != "none" and cfg.base_in_plan == "run"
    scale = jnp.asarray(cfg.residual_scale, jnp.float32)
    limits = step_limits_of(twin.env)
    if cfg.limit_weight and limits is None:
        raise ValueError(f"limit_weight is set but {twin.env.name} declares no limits (see register_limits)")
    margin = jnp.asarray(cfg.limit_margin, jnp.float32)
    terminal = terminal_cost_of(twin.env)
    if cfg.plan_over not in ("time", "progress"):
        raise ValueError("plan_over must be 'time' or 'progress'")
    progress = progress_of(twin.env) if cfg.plan_over == "progress" else None
    if cfg.plan_over == "progress" and progress is None:
        raise ValueError(f"{twin.env.name} declares no progress (see register_progress)")

    def at(knots, x):
        x = jnp.clip(x, 0.0, 1.0) * (cfg.horizon - 1)
        i = jnp.clip(x.astype(jnp.int32), 0, max(cfg.horizon - 2, 0))
        w = x - i
        return (1.0 - w) * knots[i] + w * knots[jnp.minimum(i + 1, cfg.horizon - 1)]
    est, start = _state_source(pair, cfg)
    base = None if cfg.base == "none" else base_policy(twin.env, cfg.base)

    def base_action(mem, obs, first, key):
        """Rule action of one environment as a flat vector, and the rule's new memory."""
        a, mem = base.apply(None, jax.tree.map(lambda x: x[None], mem), jax.tree.map(lambda x: x[None], obs),
                            jnp.asarray(first)[None], key)
        return encode_action(twin, jax.tree.map(lambda x: x[0], a)), jax.tree.map(lambda x: x[0], mem)

    def compose(decision, mem, obs, first, key):
        if base is None:
            return decision, mem
        a, mem = base_action(mem, obs, first, key)
        u = jnp.clip(a + scale * decision, -1.0, 1.0)
        return u, carried_out(twin, mem, u)

    def score(starts, x0, actions, key):
        obs0, mem0, first0, held, age = x0
        ks = jax.random.split(key, m)

        def one(acts, st, k):
            s, p = st

            def step(c, x):
                s, obs, mem, first, alive, disc, ret = c
                i, kk = x
                k1, k2 = jax.random.split(kk)
                a = acts[i // cfg.hold] if progress is None else at(acts, progress(s, p))
                if live or base is None:
                    u, mem = compose(a, mem, obs, first, k1)
                else:
                    u = jnp.clip(held + scale * a, -1.0, 1.0)
                before = s
                s, o, r, done, info = sim.step(s, u, k2, p)
                obs = o if live else obs                # without a base nothing reads the simulated instruments
                if cfg.limit_weight:
                    r = r - cfg.limit_weight * jnp.sum(jax.nn.relu(limits(before, s, p) + margin))
                ret = ret + disc * alive * jnp.where(alive > 0, r, 0.0)
                over = done if cfg.stop_at_limit else done & ~jnp.asarray(info["truncated"], bool)
                if cfg.stop_at_limit and est is None:   # a state made from the readings starts its own clock at 0
                    over = over | (age + i + 1 >= pair.episode_steps)
                alive = alive * (1.0 - over.astype(jnp.float32))
                return (s, obs, mem, jnp.bool_(False), alive, disc * cfg.plan_gamma, ret), None

            n = cfg.rollout or cfg.horizon * cfg.hold
            c0 = (s, obs0 if live else (), mem0, first0, jnp.float32(1.0), jnp.float32(1.0), jnp.float32(0.0))
            s, _, _, _, alive, disc, ret = jax.lax.scan(step, c0, (jnp.arange(n), jax.random.split(k, n)))[0]
            return ret if terminal is None else ret - disc * alive * jnp.where(alive > 0, terminal(s, p), 0.0)

        return jax.vmap(lambda a: jnp.mean(jax.vmap(lambda st, k: one(a, st, k))(starts, ks)))(actions)

    planner = make_planner(_planner_config(cfg), score, d)

    def track(c: _Loop, obs, first, key):
        if est is None:
            return c.belief
        b0, _ = est.start(key, obs)
        b1, _ = est.advance(c.belief, twin.decode(c.last), obs, c.k, key)
        return tree_where(first, b0, b1)

    def starts(pp, belief, obs, key):
        if est is None:
            return jax.vmap(lambda p: start(obs, p))(pp)
        return jax.vmap(start)(est.ensemble(belief, key, m), pp)

    def forecast(pp, belief, obs, mem, first, decision, key):
        """Limits of one environment over the ``hold`` steps of a decision, from the draws of the belief the planner
        would use: [hold, particles, n]."""
        k1, k2 = jax.random.split(key)

        def one(s, p, k):
            def step(c, k):
                s, obs, mem, first = c
                ka, kb = jax.random.split(k)
                u, mem = compose(decision if progress is None else at(decision, progress(s, p)), mem, obs, first, ka)
                after, obs, *_ = twin.step(s, u, kb, p)
                return (after, obs, mem, jnp.bool_(False)), limits(s, after, p)
            return jax.lax.scan(step, (s, obs, mem, first), jax.random.split(k, cfg.hold))[1]
        s, p = starts(pp, belief, obs, k1)
        return jnp.moveaxis(jax.vmap(one)(s, p, jax.random.split(k2, m)), 0, 1)

    space = pair.plant.observation_space()
    key0 = jax.random.PRNGKey(0)
    belief0 = () if est is None else jax.tree.map(
        lambda x: jnp.zeros(x.shape, x.dtype),
        jax.eval_shape(lambda: est.start(key0, twin.reset(key0, pair.twin_sample(key0))[1])[0]))
    mem0 = () if base is None else jax.tree.map(lambda x: x[0], base.init_carry(1))
    carry0 = _Loop(belief0, jnp.int32(0), jnp.zeros(d),
                   jnp.zeros(d) if progress is None else jnp.zeros((cfg.horizon, d)), planner.init(), mem0)

    def act(pp, carry, obs, first, key):
        e = first.shape[0]
        if not isinstance(obs, (dict, tuple)) and isinstance(space, (S.Dict, S.Tuple)):
            obs = jax.vmap(lambda x: unflatten_obs(space, x))(obs)
        k = jax.vmap(lambda i: jax.random.split(i, 4))(jax.random.split(key, e))
        fresh = jax.tree.map(lambda x: jnp.broadcast_to(x, (e,) + jnp.shape(x)), carry0)
        belief = jax.vmap(track)(carry, obs, first, k[:, 0])
        c = jax.vmap(tree_where)(first, fresh, carry)
        due = c.k % cfg.hold == 0

        def search(_):
            def one(b, o, mem, f, pl, k1, k2, age):
                held = () if live or base is None else base_action(mem, o, f, k1)[0]
                a, pl, info = planner.plan(starts(pp, b, o, k1), (o, mem, f, held, age), pl, k2)
                return (a if progress is None else info["sequence"]), pl
            xs = (belief, obs, c.base, first, c.plan, k[:, 1], k[:, 2], c.k)
            new = map_batched(lambda x: one(*x), xs, cfg.search_batch) if cfg.search_batch else jax.vmap(one)(*xs)
            return jax.vmap(tree_where)(due, new, (c.decision, c.plan))

        decision, plan = run_if(jnp.any(due), lambda: search(None), (c.decision, c.plan))
        a = decision
        if progress is not None:             # where the task stands now, mean over the belief
            a = jax.vmap(lambda b, o, kn, kk: at(kn, jnp.mean(jax.vmap(progress)(*starts(pp, b, o, kk)))))(
                belief, obs, decision, k[:, 1])
        u, mem = jax.vmap(compose)(a, c.base, obs, first, k[:, 3])
        if cfg.opening is not None:          # the planner does not foresee it, the estimator is told the action that was carried out
            u = jnp.clip(u + opening_offset(c.k, *cfg.opening)[:, None], -1.0, 1.0)
            mem = jax.vmap(lambda m, x: carried_out(twin, m, x))(mem, u)
        return u, _Loop(belief, c.k + 1, u, decision, plan, mem)

    return carry0, act, forecast


def limit_records(pair, cfg: Config, key, episodes: int = 32, steps: int | None = None) -> dict:
    """Closed loop on twin instances drawn from the prior, with the twin's noise and the estimator in the loop; the
    plant is not used. At every replanning the limits are forecast over the ``hold`` steps of the decision.
    Returns ``real [T, E, n]``, ``pred [T, E, particles, n]`` (forecast of step t made at its replanning),
    ``alive [T, E]``."""
    twin, limits, h = pair.twin, step_limits_of(pair.twin.env), cfg.hold
    if limits is None:
        raise ValueError(f"{twin.env.name} declares no limits (see register_limits)")
    carry0, act, forecast = _make_loop(pair, cfg)
    pp = train(pair, cfg, key, 0)[0]
    n = int(pair.episode_steps if steps is None else steps)

    def run(key):
        k0, k1, k2 = jax.random.split(key, 3)
        ps = jax.vmap(pair.twin_sample)(jax.random.split(k0, episodes))
        s, obs = jax.vmap(twin.reset)(jax.random.split(k1, episodes), ps)
        up = lambda t: jax.tree.map(lambda x: jnp.broadcast_to(x, (episodes,) + jnp.shape(x)), t)
        g0 = jax.eval_shape(jax.vmap(limits), s, s, ps)
        c0 = (s, obs, up(carry0), jnp.ones(episodes, bool), jnp.zeros((episodes, h, cfg.particles) + g0.shape[1:]))

        def step(c, x):
            s, obs, mem, alive, pred = c
            i, k = x
            ka, kf, ks = jax.random.split(k, 3)
            first = jnp.full((episodes,), i == 0)
            base0 = jax.vmap(tree_where)(first, up(carry0).base, mem.base)
            u, mem = act(pp, mem, obs, first, ka)
            pred = jax.lax.cond(i % h == 0, lambda: jax.vmap(
                lambda b, o, bm, f, d, kk: forecast(pp, b, o, bm, f, d, kk))(
                mem.belief, obs, base0, first, mem.decision, jax.random.split(kf, episodes)), lambda: pred)
            after, obs, _, done, _ = jax.vmap(twin.step)(s, u, jax.random.split(ks, episodes), ps)
            return (after, obs, mem, alive & ~done, pred), (jax.vmap(limits)(s, after, ps), pred[:, i % h], alive)

        return jax.lax.scan(step, c0, (jnp.arange(n), jax.random.split(k2, n)))[1]

    real, pred, alive = jax.jit(run)(key)
    return {"real": np.asarray(real), "pred": np.asarray(pred), "alive": np.asarray(alive)}


def margin_from_records(rec: dict, hold: int, quantile: float = 0.95, forecast: str = "mean", per: str = "step",
                        near: float | None = 0.25) -> np.ndarray:
    """Distance to keep per limit: ``quantile`` of realised minus forecast limit, never negative.

    forecast "mean" compares with the mean over the belief draws, what the planner's score averages over; "draw" with
    a single draw, which counts the spread of the belief a second time. per "step" takes every step, "decision"
    the largest miss within a decision. near keeps only steps forecast within that relative distance of the limit:
    a miss far from the limit, during the first steps of the filter for instance, says nothing about violations."""
    real, pred, alive = rec["real"], rec["pred"], rec["alive"]
    fc = pred.mean(2) if forecast == "mean" else pred[:, :, 0]
    miss = np.where(alive[..., None], real - fc, np.nan)
    if near is not None:
        miss = np.where(fc > -near, miss, np.nan)
    if per == "decision":
        if len(miss) % hold:
            miss = np.pad(miss, ((0, -len(miss) % hold), (0, 0), (0, 0)), constant_values=np.nan)
        w = miss.reshape((-1, hold) + miss.shape[1:])
        some = np.isfinite(w).any(1)
        miss = np.where(some, np.max(np.where(np.isfinite(w), w, -np.inf), 1), np.nan)
    out = []
    for j in range(miss.shape[-1]):
        v = miss[..., j][np.isfinite(miss[..., j])]
        out.append(max(float(np.quantile(v, quantile)), 0.0) if len(v) else 0.0)
    return np.asarray(out)


def limit_margins(pair, cfg: Config, key, episodes: int = 32, quantile: float = 0.95, steps: int | None = None, **kw):
    """Margins measured in the twin alone (``limit_records`` + ``margin_from_records``).
    Returns ``(margin [n], share of twin episodes that exceed a limit)``."""
    rec = limit_records(pair, cfg, key, episodes, steps)
    over = np.any((rec["real"] > 0.0).any(-1) & rec["alive"], 0).mean()
    return margin_from_records(rec, cfg.hold, quantile, **kw), float(over)


@full_precision
def train(pair, cfg: Config, key, budget: int):
    """Nothing is learned: the "policy" is the set of twin parameters the planner uses (one per particle).
    No plant step is taken."""
    if cfg.twin_params == "prior":
        pp = jax.vmap(pair.twin_sample)(jax.random.split(key, cfg.particles))
    elif cfg.twin_params == "nominal":
        pp = jax.tree.map(lambda x: jnp.broadcast_to(x, (cfg.particles,) + jnp.shape(x)),
                          nominal_params(pair))
    else:
        raise ValueError("twin_params must be 'nominal' or 'prior'")
    usage = {"real_steps": 0, "twin_steps": 0, "num_checkpoints": 1, "checkpoint_real_steps": [0]}
    return pp, jax.tree.map(lambda x: x[None], pp), {}, usage


def make_act(pair, cfg: Config):
    """``(act_fn, init_carry)`` for one environment, for the referee. With ``hold`` > 1 a referee that maps
    this over episodes searches at every step and keeps the result only when due; ``mpc_policy`` does not."""
    carry0, batch, _ = _make_loop(pair, cfg)

    def act(pp, carry, obs, first, key):
        up = lambda t: jax.tree.map(lambda x: jnp.asarray(x)[None], t)
        u, carry = batch(pp, up(carry), up(obs), jnp.asarray(first)[None], key)
        return u[0], jax.tree.map(lambda x: x[0], carry)

    return act, carry0


def mpc_policy(pair, cfg: Config | None = None, key=None) -> Policy:
    """The controller as a batched ``physical_gym.core.Policy`` on the environment's own action space."""
    cfg = Config() if cfg is None else cfg
    params = train(pair, cfg, jax.random.PRNGKey(0) if key is None else key, 0)[0]
    carry0, batch, _ = _make_loop(pair, cfg)

    def apply(pp, carry, obs, done, key):
        u, carry = batch(params if pp is None else pp, carry, obs, done, key)
        return jax.vmap(pair.twin.decode)(u), carry

    return Policy(apply, lambda n: jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), carry0))

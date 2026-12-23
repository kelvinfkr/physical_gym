# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Sampling planners for the twin."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core.fast import run_if
from physical_gym.core import spaces as S
from physical_gym.core.env import tree_where
from physical_gym.core.rollout import Policy
from physical_gym.mbrl.plant import ContinuousAction


@dataclass
class CEMConfig:
    horizon: int = 25
    samples: int = 400             # N
    elites: int = 40               # K
    iterations: int = 8            # PETS uses 5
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
    mean: jax.Array          # [H, d], already shifted: the initial guess of the next call
    elites: jax.Array        # [K_keep, H, d], shifted
    has_elites: jax.Array    # bool; False at the start of an episode


class Planner(NamedTuple):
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


class MPC(NamedTuple):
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
    planner: str = "icem"          # "cem", "icem" or "mppi"
    horizon: int = 25              # decisions
    hold: int = 1                  # control steps one decision is held; a new plan is made every ``hold`` steps
    plan_over: str = "time"        # "progress": the ``horizon`` entries of a plan are knots over the progress of the
                                   # task in [0, 1] (charge delivered, height lost, ...), linear in between
    rollout: int = 0               # control steps simulated per candidate; 0 = horizon * hold
    samples: int = 200
    elites: int = 20
    iterations: int = 5
    init_std: float = 0.5
    noise_beta: float = 2.0        # iCEM only
    temperature: float = 1.0       # MPPI only
    particles: int = 16            # twin states drawn from the belief; candidates are scored on their mean
    plan_gamma: float = 1.0
    twin_params: str = "nominal"   # "nominal" (prior median), or "prior": every particle has its own draw from the twin's prior
    base: str = "none"             # "rule": corrections on baselines()["rule"], which may have been tuned on the plant;
                                   # "twin_rule": on a rule tuned in the twin alone; or any name of register_base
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


_LIMITS: dict[str, Callable] = {}


def register_limits(name: str, fn: Callable) -> None:
    """``fn(env, env_state, env_params) -> g [n]``: state limits of the twin environment ``name`` in relative units,
    ``g <= 0`` admissible (``|x| / x_max - 1``). An environment may define ``limits(state, params)`` instead.
    The planner prices ``relu(g + margin)`` on top of the environment's reward, so a plan keeps the distance
    ``margin`` from every limit; scores never contain this price."""
    _LIMITS[name] = fn


def step_limits_of(env) -> Callable | None:
    """-> ``g(before, after, params)`` or None."""
    if hasattr(env, "step_limits"):
        return env.step_limits
    g = limits_of(env)
    return None if g is None else (lambda before, after, p: g(after, p))


def limits_of(env) -> Callable | None:
    """-> ``g(state, params)`` or None."""
    if hasattr(env, "limits"):
        return env.limits
    fn = _LIMITS.get(env.name)
    return None if fn is None else (lambda s, p: fn(env, s, p))


_BASES: dict[tuple[str, str], Callable] = {}


def register_base(name: str, base: str, fn: Callable) -> None:
    """``fn(env) -> Policy``: a controller that ``Config(base=...)`` can correct, besides those of ``env.baselines()``. It reads the
    observation only. "twin_rule" selects a rule tuned in the twin alone."""
    _BASES[name, base] = fn


def carried_out(env, mem, u):
    """Memory of one controller (a rule or a planner) after the flat action ``u`` was carried out instead of its own."""
    if isinstance(mem, _Loop):
        return mem._replace(last=u, base=carried_out(env, mem.base, u))
    from physical_gym.assim.wrapper import TrackState
    if isinstance(mem, TrackState):                     # a controller behind a filter (assim.belief_policy): the filter predicts with this action
        return mem._replace(action=env.decode(u))
    from physical_gym.envs import learner_hooks
    fn = None if env is None else learner_hooks(env.env.name).executed
    return mem if fn is None else fn(mem, env.decode(u))


def base_policy(env, base: str) -> Policy:
    if (env.name, base) in _BASES:
        return _BASES[env.name, base](env)
    known = env.baselines()
    if base not in known:
        raise ValueError(f"{env.name} has no controller {base!r}; known: {sorted(known) + sorted(b for n, b in _BASES if n == env.name)}")
    return known[base]


def progress_of(env) -> Callable | None:
    return getattr(env, "progress", None)


def terminal_cost_of(env) -> Callable | None:
    return getattr(env, "terminal_cost", None)


def _coil_limits(env, s, p):
    return jnp.abs(s.pl.I[:env.ncoil]) / env.i_max - 1.0


for _n in ("tokamak-v2", "tokamak-twin-v2", "tokamak-lsn-v2", "tokamak-lsn-twin-v2", "tokamak-pinn-v2"):
    register_limits(_n, _coil_limits)


def _battery_twin_profile(env):
    """Current profile tuned in the battery twin."""
    import json
    from physical_gym.envs.battery_fastcharge import env as A, planner
    d = json.loads((A.HERE / "data" / "env_profile_twin_v1.json").read_text())
    if d["tuned_on"] != "twin":
        raise ValueError("this profile was not tuned in the twin")
    return planner.profile(d["theta"])


for _n in ("battery-fastcharge-v1", "battery-fastcharge-twin-v1", "battery-fastcharge-pinn-v1"):
    register_base(_n, "twin_rule", _battery_twin_profile)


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
    fn = getattr(env, "belief_start", None)
    if hasattr(env, "state_from_obs"):
        return None, lambda obs, p: (env.state_from_obs(obs, p), p)
    from physical_gym.assim import get_estimator
    try:
        est = get_estimator(env, nominal_params(pair), **(cfg.estimator_options or {}))
    except NotImplementedError as e:
        raise SystemExit(f"MPC needs the twin's state from the instruments: {e}") from None
    return est, fn or (lambda x, p: (x, p))


def _with_task_costs(env):
    """The twin with the costs of the score. Twins are built with smoothed indicator costs for methods that differentiate them; a search
    needs no gradient, and the smooth cost of a limit reaches far to its safe side (battery: 4 mV) and makes plans too cautious."""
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
        raise ValueError(f"{twin.env.name} declares no progress")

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
                ret = ret + disc * alive * r
                over = done if cfg.stop_at_limit else done & ~jnp.asarray(info["truncated"], bool)
                if cfg.stop_at_limit and est is None:   # a state made from the readings starts its own clock at 0
                    over = over | (age + i + 1 >= pair.episode_steps)
                alive = alive * (1.0 - over.astype(jnp.float32))
                return (s, obs, mem, jnp.bool_(False), alive, disc * cfg.plan_gamma, ret), None

            n = cfg.rollout or cfg.horizon * cfg.hold
            c0 = (s, obs0 if live else (), mem0, first0, jnp.float32(1.0), jnp.float32(1.0), jnp.float32(0.0))
            s, _, _, _, alive, disc, ret = jax.lax.scan(step, c0, (jnp.arange(n), jax.random.split(k, n)))[0]
            return ret if terminal is None else ret - disc * alive * terminal(s, p)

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
            new = jax.lax.map(lambda x: one(*x), xs, batch_size=cfg.search_batch) if cfg.search_batch else jax.vmap(one)(*xs)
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
    """``(act_fn, init_carry)`` for one environment, for scoring. With ``hold`` > 1, mapping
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

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Scoring and isolation tools for state reconstruction, one call each.

    r = evaluate_reconstruction(env, params, est, policy, key, num_envs=256, num_steps=200)
    print(r["table"])
    assert_isolated(env, params, est, policy, key)

``env`` is the plant with obs_level="sensors" (not sealed: scoring needs the truth; the estimator does
not get it). The truth is ``env.belief_truth(state, params)`` or the ``truth`` argument: a function
returning the true value of every entry of ``est.fields``, in the same order.
"""
from __future__ import annotations

import types
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.env import Env, Wrapper, flatten_tree, tree_where
from ..core.rollout import as_policy, random_policy, with_own_keys
from .protocol import BeliefEstimator
from .wrapper import BeliefEnv

Z90 = 1.6448536


def _truth_fn(env, truth):
    fn = truth if truth is not None else getattr(env, "belief_truth", None)
    if fn is None:
        raise ValueError("pass truth=fn(state, params) or define env.belief_truth")
    return fn


def _record(env, params, est, policy, key, num_envs, num_steps, truth, hold, policy_params, policy_sees, sample_params):
    """Closed-loop episodes without auto-reset. Arrays [T+1, N, ...]; ``alive`` marks samples up to and
    including the last observation of the episode."""
    benv = BeliefEnv(env, est)
    policy = as_policy(policy)
    k0, k1 = jax.random.split(key)
    per_env = sample_params is not None
    if per_env:                                                   # one plant instance per episode
        policy = with_own_keys(policy)
        params = jax.vmap(sample_params)(jax.random.split(jax.random.fold_in(key, 1), num_envs))
    pa = 0 if per_env else None
    st, bobs = jax.vmap(benv.reset, in_axes=(0, pa))(jax.random.split(k0, num_envs), params)

    def sample(st, bobs, alive, act):
        raw = {k: v for k, v in bobs.items() if not k.startswith("belief_")}
        sm = jax.vmap(est.summary)(st.belief)
        out = {"mean": sm["mean"], "std": sm["std"], "alive": alive, "truth": jax.vmap(truth, in_axes=(0, pa))(st.env_state, params),
               "x": jnp.concatenate([jax.vmap(flatten_tree)(raw), jax.vmap(flatten_tree)(act)], 1)}
        if "q05" in sm:
            out.update(q05=sm["q05"], q95=sm["q95"])
        if hold is not None:
            out["hold"] = jax.vmap(hold)(raw["sensors"] if set(raw) == {"sensors"} else raw)
        return out

    def body(c, k):
        st, bobs, alive, first, carry = c
        ka, ks = jax.random.split(k)
        o = bobs if policy_sees == "belief" else {k_: v for k_, v in bobs.items() if not k_.startswith("belief_")}
        if policy_sees != "belief" and set(o) == {"sensors"}:
            o = o["sensors"]
        a, carry = policy.apply(policy_params, carry, o, first, ka)
        st1, bobs1, r, d, info = benv.step_batch(st, a, jax.random.split(ks, num_envs), params, per_env)
        st1, bobs1 = tree_where(alive, st1, st), tree_where(alive, bobs1, bobs)      # hold after the end
        s = sample(st1, bobs1, alive, a)
        return (st1, bobs1, alive & ~d, jnp.zeros(num_envs, bool), carry), (s, info["assim"], alive)

    one = jax.tree.map(lambda v: v[0], params) if per_env else params
    a0 = jax.tree.map(jnp.zeros_like, jax.vmap(env.action_space(one).sample)(jax.random.split(k0, num_envs)))
    s0 = sample(st, bobs, jnp.ones(num_envs, bool), a0)
    c0 = (st, bobs, jnp.ones(num_envs, bool), jnp.ones(num_envs, bool), policy.init_carry(num_envs))
    _, (s, stats, _) = jax.lax.scan(body, c0, jax.random.split(k1, num_steps))
    rec = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), s0, s)
    rec["stats"] = stats
    return rec


def _diagnostics(stats, alive):
    w = alive.astype(jnp.float32)
    n = jnp.where(alive, stats.get("n_used", jnp.ones_like(w)), 0).astype(jnp.float32)

    def average(v, weights):
        v = jnp.asarray(v, jnp.float32)
        a = weights.reshape(weights.shape + (1,) * (v.ndim - 2))
        return jnp.where(a > 0, v * a, 0.0).sum((0, 1)) / jnp.maximum(weights.sum(), 1)
    return {k: average(v, n if k == "nis" else w) for k, v in stats.items()}


def _lagged(x, lags):
    """[T, N, F] -> [T, N, F * len(lags)], each lag clipped to the start of the episode."""
    t = jnp.arange(x.shape[0])
    return jnp.concatenate([x[jnp.maximum(t - l, 0)] for l in lags], -1)


def _ridge(train_x, train_y, w, test_x, lambdas, folds=5):
    """Ridge regression [T, N, F] -> [T, N, n]; penalty chosen per target on folds that keep whole
    episodes together, then refitted on all training episodes."""
    T, N, F = train_x.shape
    sw = w.sum()
    mx = (train_x * w[..., None]).sum((0, 1)) / sw
    sx = jnp.sqrt((((train_x - mx) ** 2) * w[..., None]).sum((0, 1)) / sw)
    use = sx > 1e-6 * (1.0 + jnp.abs(mx))
    sx = jnp.where(use, sx, 1.0)
    my = (train_y * w[..., None]).sum((0, 1)) / sw
    sy = jnp.maximum(jnp.sqrt((((train_y - my) ** 2) * w[..., None]).sum((0, 1)) / sw), 1e-30)
    X = (train_x - mx) / sx * use * jnp.sqrt(w)[..., None]
    Y = (train_y - my) / sy * jnp.sqrt(w)[..., None]
    f = jnp.arange(N) % folds
    XX = jax.vmap(lambda i: jnp.einsum("tnf,tng,n->fg", X, X, (f == i).astype(X.dtype)))(jnp.arange(folds))
    XY = jax.vmap(lambda i: jnp.einsum("tnf,tny,n->fy", X, Y, (f == i).astype(X.dtype)))(jnp.arange(folds))
    lam = jnp.asarray(lambdas, X.dtype) * sw

    def fit(A, B, l):
        return jnp.linalg.solve(A + l * jnp.eye(F, dtype=X.dtype), B)

    def cv(l):
        def one(i):
            W = fit(XX.sum(0) - XX[i], XY.sum(0) - XY[i], l)
            e = (Y - X @ W) * (f == i)[None, :, None]
            return (e**2).sum((0, 1))
        return jax.lax.map(one, jnp.arange(folds)).sum(0)
    err = jax.lax.map(cv, lam)                                             # [n_lambda, n]
    err = jnp.where(jnp.isfinite(err), err, jnp.inf)
    best = jnp.argmin(err, 0)
    Ws = jax.lax.map(lambda l: fit(XX.sum(0), XY.sum(0), l), lam)          # [n_lambda, F, n]
    W = jnp.take_along_axis(Ws, best[None, None, :], 0)[0]
    return ((test_x - mx) / sx * use) @ W * sy + my, jnp.asarray(lambdas)[best], my


def evaluate_reconstruction(env: Env, params, est: BeliefEstimator, policy=None, key=None, *, num_envs: int = 256,
                            num_steps: int = 200, warmup: int = 0, truth: Callable | None = None, hold: Callable | None = None,
                            policy_params=None, policy_sees: str = "sensors", train_envs: int | None = None,
                            sample_params: Callable | None = None, batch: int | None = None,
                            lags=(0, 1, 2, 4, 8, 16), lambdas=(1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1), bootstrap: int = 500) -> dict:
    """Reconstruction error, interval coverage and improvement over not reconstructing.

    Baselines on the same samples:
      hold   ``hold(obs)`` [n]: the latest reading of each field, NaN where no instrument reads it (default:
             ``env.belief_hold``); unread fields use the mean over the training episodes
      ridge  linear regression from lagged readings and actions, fitted on ``train_envs`` separate episodes WITH
             the true values as labels, which a real plant would not have: a demanding baseline

    ``sample_params(key)`` draws a plant instance for every episode (otherwise all use ``params``). ``batch`` runs the
    episodes in groups of that size (it must divide both counts) when all of them do not fit in memory.
    Samples are weighted equally over time steps >= warmup of running episodes. Intervals in the result are
    95 % bootstrap intervals over episodes. Returns a dict of per-field arrays plus "table" (markdown).
    """
    if warmup < 0 or warmup > num_steps or num_envs < 1 or (train_envs is not None and train_envs < 1):
        raise ValueError("need training and test episodes and 0 <= warmup <= num_steps")
    key = jax.random.PRNGKey(0) if key is None else key
    policy = random_policy(env, params) if policy is None else policy
    truth, hold = _truth_fn(env, truth), hold if hold is not None else getattr(env, "belief_hold", None)
    train_envs = num_envs if train_envs is None else train_envs
    k_te, k_tr, k_bs = jax.random.split(key, 3)
    run = jax.jit(lambda k, n: _record(env, params, est, policy, k, n, num_steps, truth, hold, policy_params, policy_sees, sample_params),
                  static_argnums=1)

    def episodes(k, n):
        if batch is None or n <= batch:
            return run(k, n)
        if n % batch:
            raise ValueError(f"batch={batch} does not divide {n} episodes")
        parts = [run(q, batch) for q in jax.random.split(k, n // batch)]
        return jax.tree.map(lambda *v: jnp.concatenate(v, 1), *parts)
    te, tr = episodes(k_te, num_envs), episodes(k_tr, train_envs)
    for name, data in (("training", tr), ("test", te)):
        if not bool(data["alive"][warmup].any()):
            raise ValueError(f"no {name} samples after warmup")
    partial = not bool(te["alive"][warmup].all())
    stats = _diagnostics(te.pop("stats"), te["alive"][1:] & (jnp.arange(1, num_steps + 1) >= warmup)[:, None])
    tr.pop("stats")

    @jax.jit
    def score(te, tr):
        t_ok = (jnp.arange(num_steps + 1) >= warmup)[:, None]
        w, wt = (te["alive"] & t_ok).astype(jnp.float32), (tr["alive"] & t_ok).astype(jnp.float32)
        y = te["truth"]
        rid, lam, my = _ridge(_lagged(tr["x"], lags), tr["truth"], wt, _lagged(te["x"], lags), lambdas)
        h = jnp.broadcast_to(my, y.shape)
        read = jnp.zeros(y.shape[-1], bool)
        if "hold" in te:
            read = jnp.any(jnp.isfinite(te["hold"]) & (w[..., None] > 0), (0, 1))
            h = jnp.where(jnp.isfinite(te["hold"]), te["hold"], h)
        lo = te.get("q05", te["mean"] - Z90 * te["std"])
        hi = te.get("q95", te["mean"] + Z90 * te["std"])
        counts = w.sum(0)[:, None]
        center = y[warmup] + ((y - y[warmup]) * w[..., None]).sum(0) / jnp.maximum(counts, 1)
        per_ep = {"n": counts, "se": ((te["mean"] - y) ** 2 * w[..., None]).sum(0),
                  "se_hold": ((h - y) ** 2 * w[..., None]).sum(0), "se_ridge": ((rid - y) ** 2 * w[..., None]).sum(0),
                  "cover": (((y >= lo) & (y <= hi)) * w[..., None]).sum(0), "std": (te["std"] * w[..., None]).sum(0),
                  "bias": ((te["mean"] - y) * w[..., None]).sum(0),
                  "yy": ((y - center) ** 2 * w[..., None]).sum(0)}

        def metrics(idx):
            a = {k: v[idx].sum(0) for k, v in per_ep.items()}
            n = jnp.maximum(a["n"], 1.0)
            offset = center[idx] - center[idx[0]]
            delta = offset - (offset * counts[idx]).sum(0) / n
            sd = jnp.sqrt((a["yy"] + (delta**2 * counts[idx]).sum(0)) / n)
            rm = lambda k: jnp.sqrt(a[k] / n)
            return {"rmse": rm("se"), "rmse_hold": rm("se_hold"), "rmse_ridge": rm("se_ridge"), "coverage90": a["cover"] / n,
                    "bias": a["bias"] / n, "mean_std": a["std"] / n, "truth_sd": sd,
                    "gain_vs_hold": 1 - rm("se") / rm("se_hold"), "gain_vs_ridge": 1 - rm("se") / rm("se_ridge")}
        point = metrics(jnp.arange(num_envs))
        draws = jax.random.randint(k_bs, (bootstrap, num_envs), 0, num_envs)
        bs = jax.vmap(metrics)(draws)
        if partial:
            valid = counts[draws].sum(1) > 0
            bs = {k: jnp.where(valid, v, jnp.nan) for k, v in bs.items()}
        quantile = jnp.nanquantile if partial else jnp.quantile
        ci = {k: quantile(v, jnp.array([0.025, 0.975]), axis=0) for k, v in bs.items()}
        return point, ci, lam, read

    point, ci, lam, read = jax.device_get(score(te, tr))
    out = {k: np.asarray(v) for k, v in point.items()}
    out.update(ci95=ci, ridge_lambda=lam, hold_is_reading=read, fields=[f.name for f in est.fields], units=[f.unit for f in est.fields],
               kinds=[f.kind for f in est.fields], stats=jax.device_get(stats), num_envs=num_envs, num_steps=num_steps,
               warmup=warmup, train_envs=train_envs, episodes_alive_at_end=float(np.mean(np.asarray(te["alive"])[-1])))
    out["table"] = _table(out)
    return out


def _table(r) -> str:
    rows = ["| quantity | unit | RMSE | last reading / mean | ridge | gain vs hold | gain vs ridge | 90 % coverage (95 % CI) |", "|---|---|---|---|---|---|---|---|"]
    for i, n in enumerate(r["fields"]):
        lo, hi = r["ci95"]["coverage90"][:, i]
        tag = "" if r["hold_is_reading"][i] else " (mean)"
        if r["truth_sd"][i] < 1e-3 * r["rmse"][i]:                      # same true value in every episode: labels give it away
            base = "| constant | constant | n/a | n/a | "
        else:
            base = (f"| {r['rmse_hold'][i]:.3g}{tag} | {r['rmse_ridge'][i]:.3g} | {100 * r['gain_vs_hold'][i]:.0f} % | "
                    f"{100 * r['gain_vs_ridge'][i]:.0f} % | ")
        rows.append(f"| {n} | {r['units'][i]} | {r['rmse'][i]:.3g} {base}"
                    f"{100 * r['coverage90'][i]:.1f} % ({100 * lo:.1f}-{100 * hi:.1f}) |")
    return "\n".join(rows)


# ---- isolation ---------------------------------------------------------------------------------
class _TapeState(NamedTuple):
    k: jax.Array
    hidden: Any              # the plant's state, true or scrambled


class _Tape(Wrapper):
    """Emits recorded observations whatever its hidden state and parameters are."""

    def __init__(self, env, obs, hidden, reward, context):
        super().__init__(env)
        self._o, self._h, self._r, self._c = obs, hidden, reward, context

    def __getattr__(self, name):
        if name == "public_context":
            if self.__dict__.get("_c") is None:
                raise AttributeError(name)
            return lambda state, params: self._c
        return super().__getattr__(name)

    def reset(self, key, params):
        return _TapeState(jnp.int32(0), jax.tree.map(lambda v: v[0], self._h)), jax.tree.map(lambda v: v[0], self._o)

    def step(self, state, action, key, params):
        k = state.k + 1
        at = lambda tree: jax.tree.map(lambda v: v[k], tree)
        return _TapeState(k, at(self._h)), at(self._o), self._r[k - 1], jnp.bool_(False), {"truncated": jnp.bool_(False)}


def _garbage(tree, key, mode):
    """Same structure and dtypes, unrelated content: "nan" (floats become NaN) or "random"."""
    leaves, td = jax.tree.flatten(tree)
    out = []
    for i, v in enumerate(leaves):
        v = jnp.asarray(v)
        k = jax.random.fold_in(key, i)
        if jnp.issubdtype(v.dtype, jnp.floating):
            out.append(jnp.full_like(v, jnp.nan) if mode == "nan" else 10.0 * jax.random.normal(k, v.shape, v.dtype))
        elif v.dtype == jnp.bool_:
            out.append(jax.random.bernoulli(k, 0.5, v.shape))
        elif jnp.issubdtype(v.dtype, jnp.integer):
            out.append(jax.random.randint(k, v.shape, 0, 100).astype(v.dtype))
        else:
            out.append(v)
    return jax.tree.unflatten(td, out)


def _holds_reference(root, target, limit=200_000) -> bool:
    """Whether ``target`` can be reached from ``root`` through attributes, containers and closures."""
    seen, stack = set(), [root]
    while stack and len(seen) < limit:
        o = stack.pop()
        if o is target:
            return True
        if id(o) in seen or isinstance(o, (str, bytes, int, float, bool, type(None), type, types.ModuleType, np.ndarray, jax.Array)):
            continue
        seen.add(id(o))
        if isinstance(o, dict):
            stack.extend(o.values())
        elif isinstance(o, (list, tuple, set, frozenset)):
            stack.extend(o)
        elif isinstance(o, types.FunctionType):
            stack.extend(c.cell_contents for c in (o.__closure__ or ()) if _filled(c))
            stack.extend(o.__defaults__ or ())
        elif isinstance(o, types.MethodType):
            stack.extend((o.__self__, o.__func__))
        else:
            stack.extend(getattr(o, "__dict__", {}).values())
            stack.extend(getattr(o, a) for a in ("func", "args", "keywords", "__wrapped__") if hasattr(o, a) and not isinstance(o, Env))
    return False


def _filled(cell):
    try:
        cell.cell_contents
        return True
    except ValueError:
        return False


def check_isolation(env: Env, params, est: BeliefEstimator, policy=None, key=None, *, num_steps: int = 40, cut: int | None = None) -> dict:
    """Does the reconstruction depend on anything but the public record?

    One episode is recorded (observations, actions, public context). The estimator then runs on that record
    inside an environment whose hidden state and parameters are (a) the true ones, (b) NaN, (c) random
    numbers. Results:
      hidden_state_ignored   (a), (b) and (c) agree bit for bit: every summary and the final belief
      causal                 changing the readings from step ``cut`` on leaves every earlier summary unchanged
      uses_readings          and does change the later ones
      no_plant_reference     the estimator holds no reference to the plant object
      finite                 all summaries are finite
    """
    key = jax.random.PRNGKey(0) if key is None else key
    policy = as_policy(random_policy(env, params) if policy is None else policy)
    k0, k1, k2, k3 = jax.random.split(key, 4)
    s, o = env.reset(k0, params)
    ctx_fn = getattr(env, "public_context", None)
    ctx = None if ctx_fn is None else ctx_fn(s, params)
    b = lambda t: jax.tree.map(lambda x: x[None], t)

    def body(c, k):
        s, o, first, carry = c
        ka, ks = jax.random.split(k)
        a, carry = policy.apply(None, carry, b(o), first, ka)
        a = jax.tree.map(lambda x: x[0], a)
        s1, o1, r, d, _ = env.step(s, a, ks, params)
        return (s1, o1, jnp.zeros(1, bool), carry), (s1, o1, a, r)
    _, (ss, os, acts, rs) = jax.jit(lambda c, ks: jax.lax.scan(body, c, ks))(
        (s, o, jnp.ones(1, bool), policy.init_carry(1)), jax.random.split(k1, num_steps))
    cat = lambda a, c: jax.tree.map(lambda u, v: jnp.concatenate([jnp.asarray(u)[None], v]), a, c)
    hidden, obs = cat(s, ss), cat(o, os)

    @jax.jit
    def replay(obs, hidden, par):
        tape = BeliefEnv(_Tape(env, obs, hidden, rs, ctx), est)
        st, _ = tape.reset(k2, par)

        def f(st, inp):
            a, k = inp
            st, *_ = tape.step(st, a, k, par)
            return st, est.summary(st.belief)
        s0 = est.summary(st.belief)
        st, sm = jax.lax.scan(f, st, (acts, jax.random.split(k3, num_steps)))
        return cat(s0, sm), st.belief

    ref = jax.device_get(replay(obs, hidden, params))
    same = True
    for mode in ("nan", "random"):
        got = jax.device_get(replay(obs, _garbage(hidden, k2, mode), _garbage(params, k3, mode)))
        same &= all(np.array_equal(u, v, equal_nan=np.issubdtype(np.asarray(u).dtype, np.floating))
                    for u, v in zip(jax.tree.leaves(ref), jax.tree.leaves(got)))
    cut = num_steps // 2 if cut is None else cut
    late = jnp.arange(num_steps + 1) >= cut

    def bump(v):
        if not jnp.issubdtype(v.dtype, jnp.floating):
            return v
        n = jax.random.normal(k1, v.shape, v.dtype) * (0.1 * jnp.std(v, axis=0) + 0.01 * jnp.abs(v).mean(0))
        return jnp.where(late.reshape((-1,) + (1,) * (v.ndim - 1)), v + n, v)
    pert = jax.device_get(replay(jax.tree.map(bump, obs), hidden, params))[0]
    pre = all(np.array_equal(np.asarray(u)[:cut], np.asarray(v)[:cut], equal_nan=True) for u, v in zip(jax.tree.leaves(ref[0]), jax.tree.leaves(pert)))
    return {"hidden_state_ignored": bool(same), "causal": bool(pre), "uses_readings": bool(np.any(np.asarray(ref[0]["mean"])[cut:] != np.asarray(pert["mean"])[cut:])),
            "no_plant_reference": not _holds_reference(est, env.unwrapped),
            "finite": bool(all(np.all(np.isfinite(ref[0][k])) for k in ("mean", "std")))}


def assert_isolated(env, params, est, policy=None, key=None, **kw) -> dict:
    """`check_isolation`, but a failed check raises AssertionError."""
    r = check_isolation(env, params, est, policy, key, **kw)
    bad = [k for k, v in r.items() if not v]
    if bad:
        raise AssertionError(f"{env.name}: reconstruction fails {bad}")
    return r


# ---- rewards are not an instrument -------------------------------------------------------------
class ScrambledFeedback(Wrapper):
    """The same plant with rewards and every entry of ``info`` replaced by random numbers. Readings, state and
    ends of episodes are untouched."""

    def _swap(self, r, info, key):
        k0, k1 = jax.random.split(jax.random.fold_in(key, 0xFEED))
        return _garbage(r, k0, "random"), _garbage(info, k1, "random")

    def step(self, state, action, key, params):
        s, obs, r, d, info = self.env.step(state, action, key, params)
        r, info = self._swap(r, info, key)
        return s, obs, r, d, info

    @property
    def step_batch(self):
        inner = getattr(self.env, "step_batch", None)
        if inner is None:
            return None

        def step(states, actions, keys, params, batched_params=False):
            s, obs, r, d, info = inner(states, actions, keys, params, batched_params)
            r, info = self._swap(r, info, keys.reshape(-1, keys.shape[-1])[0])
            return s, obs, r, d, info
        return step


def assert_feedback_ignored(env: Env, run: Callable[[Env], Any]) -> Any:
    """``run(env)`` plays a policy with the code that is used for scoring and returns its actions. They must be the
    same bit for bit when the plant's rewards and ``info`` are random numbers: both are computed from the hidden state.

    Looks at the running of a policy, not at the environment: a reward that the environment itself puts among its
    readings goes unnoticed here. Returns the actions."""
    a, b = jax.device_get(run(env)), jax.device_get(run(ScrambledFeedback(env)))
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    if len(la) != len(lb) or not all(np.array_equal(u, v) for u, v in zip(la, lb)):
        raise AssertionError(f"{env.name}: the actions depend on rewards or info of the plant")
    return a

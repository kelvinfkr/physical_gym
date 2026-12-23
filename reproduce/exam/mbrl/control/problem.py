# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The planning problem for battery controllers.

    minimise   sum_t cost_t + final(x_T)     s.t.   x_{t+1}, cost_t = step(x_t, u_t, p),   u_t in [-1, 1]^d

``x`` is any pytree (integer leaves such as step counters and random keys are carried along, float
leaves are what gets differentiated), ``p`` are model parameters, ``u`` is the flat action of
``ContinuousAction``. State limits enter as smooth penalties inside ``cost``.

A plan runs over control steps by default. When the task is to reach a fixed amount as fast as possible (a charge, a
distance), it can run over that amount instead: ``step`` then advances the amount by a fixed piece and the duration is
part of the cost, which makes the duration differentiable and the end exact. ``clock``, ``unit``, ``rebase`` and
``tick`` describe such a problem.
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp


class Problem(NamedTuple):
    act_dim: int
    step: Callable                 # (x, u[d], p) -> (x', cost)
    final: Callable                # (x, p) -> cost
    start: Callable                # (believed twin state, twin params, key) -> (x, p)
    estimator: Any = None          # belief source: init / predict / update / ensemble; None: observed state
    from_obs: Callable | None = None   # (obs, params, k) -> believed twin state, when there is no estimator
    params: Any = None             # nominal twin parameters
    candidates: Any = None         # [C, K, d] starting plans of the first solve of an episode
    tick: Callable | None = None   # (x, u, p) -> x' over one CONTROL step, if ``step`` advances something else
    clock: Callable | None = None  # x -> value of the variable the plan runs over (default: control steps)
    unit: Callable | None = None   # x -> size of one ``step`` in that variable (default 1)
    rebase: Callable | None = None # x -> x with a plan starting now (sets the step size for the new horizon)
    starts_episode: Callable | None = None   # obs -> bool, true for the first observation of an episode (see as_core_policy)
    finished: Callable | None = None         # obs -> bool, the task is done: nothing is planned any more


_PROBLEMS: dict[str, Callable] = {}


def register_problem(name: str, factory: Callable) -> None:
    """``factory(pair, **options) -> Problem`` for the pair called ``name``."""
    _PROBLEMS[name] = factory


def make_problem(pair, options: dict | None = None) -> Problem:
    return _PROBLEMS[pair.name](pair, **(options or {}))


# ---- pytree <-> float vector ------------------------------------------------------------------------------
class Split(NamedTuple):
    """Separates the float leaves of a state (differentiated) from the rest (carried)."""
    size: int
    vec: Callable      # x -> [n]
    aux: Callable      # x -> tuple of non-float leaves
    join: Callable     # ([n], aux) -> x


def split_state(x) -> Split:
    leaves, tree = jax.tree.flatten(x)
    is_f = [jnp.issubdtype(jnp.asarray(v).dtype, jnp.floating) for v in leaves]
    shapes = [jnp.shape(v) for v in leaves]
    sizes = [int(jnp.size(v)) for v in leaves]
    n = sum(s for s, f in zip(sizes, is_f) if f)

    def vec(x):
        return jnp.concatenate([jnp.ravel(v) for v, f in zip(jax.tree.leaves(x), is_f) if f])

    def aux(x):
        return tuple(v for v, f in zip(jax.tree.leaves(x), is_f) if not f)

    def join(z, a):
        out, i, j = [], 0, 0
        for f, sh, s in zip(is_f, shapes, sizes):
            if f:
                out.append(z[i:i + s].reshape(sh))
                i += s
            else:
                out.append(a[j])
                j += 1
        return jax.tree.unflatten(tree, out)

    return Split(n, vec, aux, join)


# ---- control parametrisation ------------------------------------------------------------------------------
def plan_value(w, j, hold: int, interp: str = "hold"):
    """Action ``j`` control steps after planning time for knots ``w [K, d]`` spaced ``hold`` steps apart."""
    k = w.shape[0]
    j = jnp.asarray(j)
    if interp == "hold":
        # the small number absorbs rounding when j is a measured quantity rather than a counter
        i = j // hold if jnp.issubdtype(j.dtype, jnp.integer) else jnp.floor(j / hold + 1e-4).astype(jnp.int32)
        return w[jnp.clip(i, 0, k - 1)]
    s = jnp.clip(j / hold, 0.0, k - 1.0)
    i = jnp.clip(jnp.floor(s).astype(jnp.int32), 0, max(k - 2, 0))
    f = s - i
    return (1.0 - f) * w[i] + f * w[jnp.minimum(i + 1, k - 1)]


def shift_plan(w, start, scale, hold: int, interp: str = "hold"):
    """The same plan on a new grid that starts at step ``start`` of the old one and has steps ``scale`` times as long:
    warm start of the next solve. Values beyond the end repeat the last decision."""
    mid = 0.5 * (hold - 1) if interp == "hold" else 0.0
    return jax.vmap(lambda k: plan_value(w, start + (k * hold + mid) * scale, hold, interp))(jnp.arange(w.shape[0]))


def simulate(prob: Problem, x, p, w, hold: int, interp: str = "hold"):
    """Total cost of a knot plan."""
    def body(x, j):
        return prob.step(x, plan_value(w, j, hold, interp), p)
    x, c = jax.lax.scan(body, x, jnp.arange(w.shape[0] * hold))
    return jnp.sum(c) + prob.final(x, p)

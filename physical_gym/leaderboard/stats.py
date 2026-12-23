# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Summary numbers and two-way bootstrap intervals.

Scores form a matrix [training seed, instance]; the instances are shared by all seeds, so the two
factors are crossed. Each replicate resamples rows and columns separately (Owen, "The pigeonhole
bootstrap", arXiv:0712.1111). With five training seeds a percentile interval is on the
narrow side; the number of seeds is always printed next to it.
"""
from __future__ import annotations

import functools
import math
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from .protocol import PROTOCOL


_draft = ContextVar("invented_scores", default=False)


@contextmanager
def invented_scores():
    """Exercise interval formatting cheaply, without changing the protocol for any real scores."""
    token = _draft.set(True)
    try:
        yield
    finally:
        _draft.reset(token)


def _replicates():
    return 50 if _draft.get() else PROTOCOL["bootstrap"]["replicates"]


def _indices(s, n):
    return _drawn(s, n, _replicates())


@functools.lru_cache(maxsize=8)
def _drawn(s, n, replicates):
    """Resampled seeds and instances [replicate, .]. The same for every matrix of this size, so they are drawn once."""
    b = PROTOCOL["bootstrap"]
    rng = np.random.default_rng(b["seed"])
    # the instance draw comes first, so that it is identical for matrices with different seed counts
    cols = rng.integers(0, n, (replicates, n))
    return rng.integers(0, s, (replicates, s)), cols


@functools.lru_cache(maxsize=4)
def _weights(n, replicates):
    """Share of every instance in every replicate."""
    return np.stack([np.bincount(c, minlength=n) for c in _drawn(1, n, replicates)[1]]) / n


def _interval(draws):
    a = 50 * (1 - PROTOCOL["bootstrap"]["level"])
    return [float(v) for v in np.percentile(draws, [a, 100 - a])]


def _replicate_means(x):
    rows, _ = _indices(*x.shape)
    # column weights first: mean over resampled instances for every seed, then over resampled seeds
    w = _weights(x.shape[1], _replicates())
    per_seed = w @ x.T                                       # [replicate, seed]
    return np.take_along_axis(per_seed, rows, 1).mean(1)


def mean_ci(x, *, intervals=True) -> dict:
    x = np.atleast_2d(np.asarray(x, float))
    out = {"mean": float(x.mean())}
    if intervals:
        out["ci"] = _interval(_replicate_means(x))
    return out


def physical_metrics(definitions: dict, length, violation: dict) -> dict:
    """Mean per episode and interval of the quantities an environment defines in ``settings``."""
    return {name: {**mean_ci(factor * np.asarray(length if source == "length" else violation[source], float)), "unit": unit, "label": label}
            for name, (source, factor, unit, label) in definitions.items()}


def tied_with_best(results: dict, order=()) -> set:
    """All highest means and the methods whose paired interval against the first of them in registration order contains zero.
    For development runs without a registration, use the method names in alphabetical order."""
    means = {k: np.mean(v, dtype=float) for k, v in results.items()}
    high = max(means.values())
    leaders = {k for k, m in means.items() if m == high}
    best = next((k for k in order if k in leaders), min(leaders))
    return leaders | {k for k in results.keys() - leaders if (ci := diff_ci(results[best], results[k])["ci"])[0] <= 0 <= ci[1]}


def diff_ci(x, ref) -> dict:
    """Mean of x - ref on the same instances; training seeds of the two methods are independent."""
    x, ref = np.atleast_2d(np.asarray(x, float)), np.atleast_2d(np.asarray(ref, float))
    if x.shape[1] != ref.shape[1]:
        raise ValueError("different instance sets")
    rows, _ = _indices(x.shape[0], x.shape[1])
    rref = np.random.default_rng(PROTOCOL["bootstrap"]["seed"] + 1).integers(0, ref.shape[0], (len(rows), ref.shape[0]))
    w = _weights(x.shape[1], _replicates())
    d = np.take_along_axis(w @ x.T, rows, 1).mean(1) - np.take_along_axis(w @ ref.T, rref, 1).mean(1)
    return {"mean": float(x.mean() - ref.mean()), "ci": _interval(d)}


def percentile_interval(draws) -> list[float]:
    return _interval(draws)


def normalized_mean(x, zero, one) -> float:
    return float((np.mean(x) - np.mean(zero)) / (np.mean(one) - np.mean(zero)))


def normalized_draws(x, zero, one, stream: int = 0, anchor: str | None = None) -> np.ndarray:
    """Replicates of (x - zero) / (one - zero). The three share the resampled instances; their training seeds are independent. ``anchor``: "zero" or "one"
    if ``x`` is the policy of that end itself, which then has exactly 0 or 1; equal numbers alone do not make two methods the same. The ends are drawn
    first, so every method of an environment has the same denominators. ``stream``: a number per environment, so that averages over environments use independent draws."""
    lo, hi, v = _draws((zero, one, x), stream)
    return ({"zero": lo, "one": hi}.get(anchor, v) - lo) / (hi - lo)


def gap_is_stable(zero, one, stream: int = 0) -> bool:
    """Is ``one`` above ``zero`` in every replicate, so that the normalised scale divides by a positive number throughout?"""
    lo, hi = _draws((zero, one), stream)
    return bool((hi > lo).all())


def _draws(results, stream: int) -> list[np.ndarray]:
    ms = [np.atleast_2d(np.asarray(a, float)) for a in results]
    b, n = PROTOCOL["bootstrap"], ms[0].shape[1]
    if len({m.shape[1] for m in ms}) != 1:
        raise ValueError("different instance sets")
    rng = np.random.default_rng([b["seed"], 1 + stream])
    w = np.stack([np.bincount(c, minlength=n) for c in rng.integers(0, n, (_replicates(), n))]) / n
    return [np.take_along_axis(w @ m.T, rng.integers(0, m.shape[0], (len(w), m.shape[0])), 1).mean(1) for m in ms]


def worst_ci(x, fraction=None) -> dict:
    """Mean return of the worst ``fraction`` of episodes of each trained policy, averaged over seeds."""
    x = np.atleast_2d(np.asarray(x, float))
    f = PROTOCOL["worst_fraction"] if fraction is None else fraction
    k = max(1, math.ceil(f * x.shape[1]))
    tail = lambda y: np.sort(y, axis=-1)[..., :k].mean(-1)
    rows, cols = _indices(*x.shape)
    draws = np.concatenate([np.take_along_axis(tail(x[:, c].transpose(1, 0, 2)), r, 1).mean(1)
                            for c, r in zip(np.array_split(cols, 50), np.array_split(rows, 50))])
    return {"mean": float(tail(x).mean()), "ci": _interval(draws), "episodes_per_seed": k}


def summarize(returns, violation_steps, lengths, success, terminated, horizon, *, intervals=True) -> dict:
    """Summary of a row. An episode ended early if it has fewer than `horizon` steps and no time limit cut it. The sealed tables require the full bootstrap, including the worst episodes."""
    returns, vs, le = (np.atleast_2d(np.asarray(a, float)) for a in (returns, violation_steps, lengths))
    out = {"return": mean_ci(returns, intervals=intervals), "return_per_seed": returns.mean(1).tolist(),
           "violation_episode_rate": mean_ci(vs > 0, intervals=intervals), "violation_episode_rate_per_seed": (vs > 0).mean(1).tolist(),
           "mean_length": float(le.mean()), "success_rate": mean_ci(success, intervals=intervals)}
    if intervals:
        out.update(worst_5pct_return=worst_ci(returns), violation_step_rate=mean_ci(vs / le), early_termination_rate=mean_ci((np.atleast_2d(terminated) > 0) & (le < horizon)))
    return out

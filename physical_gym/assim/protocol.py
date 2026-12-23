# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""State reconstruction as part of an environment: the estimator protocol.

    instruments (noise, delay, gaps) -> observation -> estimator (mechanistic twin) -> belief

An estimator sees three things only: the observations that have arrived, the actions that were
applied, and the twin (a model whose structure and parameters differ from the plant's). It never
receives the plant's state or parameters: no method has an argument for them.

``BeliefEstimator`` keeps the names and argument order of ``physical_gym.core.twin.Estimator``
(init / predict / project / update / validate / summary) and adds what is needed to run inside an
environment loop:

    est.params                    the TWIN's parameters (believed values), passed to every call
    est.dt_s                      control interval, s
    est.fields                    what is reconstructed: name, unit, kind "state" | "param", bounds
    est.records(obs, t, params)   policy observation -> whatever ``update`` consumes (an ``ObsBatch``
                                  or any fixed-shape pytree); a pure function of the observation
    est.init(key, params, context=None)
    est.ensemble(belief, key, n)  n twin states drawn from the belief (starting points for a planner)

One control step is ``predict(belief, action, t_next, key, params)`` followed by
``update(belief, records, key, params)``. A filter whose forecast needs the new readings as inputs
(measured specific force, measured current) stores the action in ``predict`` and does both parts in
``update``; a windowed method stores actions and records and solves in ``update``.

``context`` is information that is public before the episode starts and is not an instrument
reading (a weather forecast, a test certificate). An environment that has any
returns it from ``public_context(state, params)``; it must contain nothing the operator of the real
plant would not hold, and the isolation test keeps it fixed while the hidden state is scrambled.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..core.twin import Estimator, ObsBatch, _split_time_f32, visible


@dataclass(frozen=True)
class Field:
    """One reconstructed scalar."""
    name: str
    unit: str = "1"
    kind: str = "state"          # "state" (varies within an episode) or "param" (slowly varying / constant)
    low: float = -np.inf
    high: float = np.inf
    description: str = ""

    def __post_init__(self):
        if self.kind not in ("state", "param"):
            raise ValueError(f"field {self.name!r}: kind must be 'state' or 'param'")


def vector_field(name: str, n: int, unit: str = "1", kind: str = "state", **kw) -> tuple[Field, ...]:
    """n fields name[0] ... name[n-1] (profiles, modes)."""
    return tuple(Field(f"{name}[{i}]", unit, kind, **kw) for i in range(n))


class BeliefEstimator(Estimator):
    """Base class; see the module docstring. ``summary`` must return at least ``mean`` and ``std``,
    each [len(fields)], in the units of ``fields``. Optional entries: ``q05`` and ``q95`` (used for
    interval coverage instead of mean +- 1.645 std) and ``ensemble`` [members, len(fields)]."""

    params: Any = None
    dt_s: float = 1.0
    fields: tuple[Field, ...] = ()

    def init(self, key, params, context=None):
        raise NotImplementedError

    def records(self, obs, t, params):
        raise NotImplementedError

    def ensemble(self, belief, key, n: int):
        raise NotImplementedError(f"{type(self).__name__} does not provide twin states")

    # ---- conveniences shared by the wrapper, the policy adapter and the scoring tools
    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields)

    def start(self, key, obs, context=None):
        """Belief after the first observation of an episode."""
        k1, k2 = jax.random.split(key)
        b = self.init(k1, self.params) if context is None else self.init(k1, self.params, context)
        t0 = jnp.float32(0.0)
        return self.update(b, self.records(obs, t0, self.params), k2, self.params)

    def advance(self, belief, action, obs, k, key):
        """Belief after control step number ``k`` (1-based): forecast under the applied action, then
        assimilate what arrived with ``obs``. Returns (belief, stats)."""
        k1, k2 = jax.random.split(key)
        t = jnp.asarray(k, jnp.float32) * self.dt_s
        b = self.predict(belief, action, t, k1, self.params)
        return self.update(b, self.records(obs, t, self.params), k2, self.params)


class TwinModel(NamedTuple):
    """The twin in the form every generic estimator uses. Pure functions of one (unbatched) state ``x``
    (any pytree, usually the twin environment's own state).

    ``step`` takes the process noise as an explicit standard-normal vector ``w`` [n_w]: the ensemble
    filter draws it, the extended filter differentiates with respect to it, and the variational method
    uses it as a control variable. ``step`` must call the twin environment's own transition, so that
    filtering, planning and gradients share one model.
    """
    init: Callable               # (key, params, context) -> x, one draw from the prior
    step: Callable               # (x, action, w, params) -> x, one control interval
    vec: Callable                # x -> [n] estimated variables
    set: Callable                # (x, [n]) -> x with those variables replaced and physical bounds applied
    sensors: Callable            # (x, params) -> [S] noise-free reading of every sensor at the time of x
    n_w: int
    n_sensors: int
    fields: tuple                # Field per entry of report(x) (default report = vec)
    report: Callable | None = None   # (x, params) -> [len(fields)] reported quantities
    retract: Callable | None = None  # (x, d) -> x moved by the error-state vector d (default set(x, vec(x) + d))
    local: Callable | None = None    # (x, ref) -> d with retract(ref, d) = x (default vec(x) - vec(ref))
    mean_prior: Callable | None = None  # (params, context) -> (x, P): Gaussian prior for ekf / variational

    def report_of(self, x, params):
        return self.vec(x) if self.report is None else self.report(x, params)

    def move(self, x, d):
        return self.set(x, self.vec(x) + d) if self.retract is None else self.retract(x, d)

    def diff(self, x, ref):
        return self.vec(x) - self.vec(ref) if self.local is None else self.local(x, ref)


def dense_records(values, sd, valid, t, delay_s=0.0) -> ObsBatch:
    """ObsBatch for a fixed set of channels read together (sensor_id = position). ``delay_s`` is the time
    between the measurement and its arrival at ``t`` (scalar or per channel). ``t``: s, or a pair from
    ``core.twin.split_time`` for a clock whose seconds do not fit in float32."""
    v = jnp.atleast_1d(jnp.asarray(values, jnp.float32))
    m = v.shape[0]
    i = jnp.arange(m, dtype=jnp.int32)
    t, t_lo = (jnp.broadcast_to(x, (m,)) for x in _split_time_f32(t))
    back = t_lo - jnp.broadcast_to(jnp.asarray(delay_s, jnp.float32), (m,))
    ob = t + back
    ob_lo = back - (ob - t)                                                  # what the rounding of ob lost
    ok = jnp.broadcast_to(jnp.asarray(valid, bool), (m,)) & (ob >= 0.0)
    return ObsBatch(i, i, v, ob, t, jnp.ones(m, jnp.float32),
                    jnp.broadcast_to(jnp.asarray(sd, jnp.float32), (m,)), ok, ob_lo, t_lo)


def usable(b: ObsBatch, t, dt_s: float, max_lag: int, n_sensors: int):
    """Split records into (mask, lag, sensor, value, variance): lag = whole control steps between the
    measurement and the decision time ``t`` (s, or a (high, low) pair). Records that have not arrived, were
    measured after ``t``, are older than ``max_lag`` steps, or are not finite are masked out, with neutral
    numbers in their place. Arrival is compared at the precision of the timestamp pair, as in ``core.twin.visible``."""
    hi, lo = _split_time_f32(t)
    lag_s = (hi - b.observed_at) + (lo - (0.0 if b.observed_at_lo is None else b.observed_at_lo))
    lag = jnp.round(lag_s / dt_s)
    ok = (visible(b, (hi, lo))[0] & (lag_s >= 0) & (lag <= max_lag)
          & (b.sensor_id >= 0) & (b.sensor_id < n_sensors) & jnp.isfinite(b.value)
          & jnp.isfinite(b.observation_error) & (b.observation_error > 0) & (b.quality > 0) & (b.quality <= 1))
    var = jnp.where(ok, b.observation_error**2 / jnp.where(ok, b.quality, 1.0), 1.0)
    return (ok, jnp.where(ok, lag, 0).astype(jnp.int32), jnp.where(ok, b.sensor_id, 0),
            jnp.where(ok, b.value, 0.0), var)


class FromCore(BeliefEstimator):
    """Use any ``physical_gym.core.twin.Estimator`` (e.g. ``EnsembleKalman``) inside an environment."""

    def __init__(self, est: Estimator, params, records: Callable, fields: Sequence[Field], dt_s: float,
                 ensemble: Callable | None = None):
        self.inner, self.params, self.fields, self.dt_s = est, params, tuple(fields), float(dt_s)
        self._records, self._ensemble = records, ensemble

    def init(self, key, params, context=None):
        return self.inner.init(key, params)

    def predict(self, belief, applied_actions, t_next, key, params):
        return self.inner.predict(belief, applied_actions, t_next, key, params)

    def project(self, state, params):
        return self.inner.project(state, params)

    def update(self, prior, observed, key, params):
        return self.inner.update(prior, observed, key, params)

    def validate(self, state, params):
        return self.inner.validate(state, params)

    def summary(self, belief):
        return self.inner.summary(belief)

    def records(self, obs, t, params):
        return self._records(obs, t, params)

    def ensemble(self, belief, key, n):
        if self._ensemble is not None:
            return self._ensemble(belief, key, n)
        if not hasattr(belief, "ensemble"):
            return super().ensemble(belief, key, n)
        return resample(belief.ensemble, key, n)


def resample(members, key, n: int):
    """n members out of an equally weighted ensemble: a random subset without repetition if there are
    enough, otherwise every member at least floor(n / E) times."""
    e = jax.tree.leaves(members)[0].shape[0]
    idx = jnp.resize(jax.random.permutation(key, e), (n,))
    return jax.tree.map(lambda x: x[idx], members)

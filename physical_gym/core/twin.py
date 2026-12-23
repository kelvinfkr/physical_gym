# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Digital-twin entry points: sensor records, estimators, control log, replay.

Three separate things:
  simulator state   hidden; generates synthetic sensor data and is used for offline scoring only
  sensor records    ObsBatch: fixed-capacity arrays of (sensor_id, channel, value, observed_at,
                    arrived_at, quality, observation_error, valid)
  policy input      built from records / estimator summaries (+ ages, quality) only

Visibility rule: a record is usable at decision time t iff valid & arrived_at <= t (late and
out-of-order arrivals are fine); records with observed_at < t - max_age are skipped and counted.
Parsing, de-duplication, unit conversion and time alignment are host-side (`pack_records`,
`ReplaySource`); inside JAX everything is fixed-shape. Times are seconds (float32).

Estimator protocol (separate from the env; may estimate a subset of the physical state plus
latents such as demand multipliers or sensor biases):
    belief = est.init(key, params)
    belief = est.predict(belief, applied_actions, t_next, key, params)
    y_hat  = est.project(state, params)               # observation operator, [n_sensors]
    belief, stats = est.update(prior, observed_batch, key, params)
    flags  = est.validate(state, params)               # physical bounds / solver convergence
    inp    = est.summary(belief)                       # policy input (mean, std, ages)
Convention for update(): correct physically meaningful latents / boundary values first, then
recompute derived state (the env's own functions), then validate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .env import Env, ensemble_step, stack_trees, tree_where


# ---- records ---------------------------------------------------------------------------------
class ObsBatch(NamedTuple):
    """Fixed-size batch of observation records; `valid` marks the rows in use."""
    sensor_id: jax.Array                # int32[M]
    channel: jax.Array                  # int32[M] channel index in the registry
    value: jax.Array                    # float32[M], registry unit
    observed_at: jax.Array              # float32[M] s (high part of two-float time)
    arrived_at: jax.Array               # float32[M] s (high part of two-float time)
    quality: jax.Array                  # float32[M] in (0, 1]; error variance is divided by it
    observation_error: jax.Array        # float32[M] std, registry unit
    valid: jax.Array                    # bool[M]
    observed_at_lo: jax.Array | None = None  # float32[M] s residual for finer Unix-epoch precision
    arrived_at_lo: jax.Array | None = None   # float32[M] s residual for finer Unix-epoch precision


def split_time(utc_seconds: float) -> tuple[jax.Array, jax.Array]:
    """Split a host timestamp before passing it to jitted visible or predict."""
    seconds = float(utc_seconds)
    if not math.isfinite(seconds) or abs(seconds) > np.finfo(np.float32).max:
        raise ValueError("timestamp must be finite and fit in float32")
    return _split_time_f32(seconds)


def _split_time_f32(t, t_lo=None):
    """Split scalar, array, or (hi, lo) pair into (hi, lo) float32 pair preserving ~48-bit precision
    even for Unix epoch timestamps (~1.8e9 s) under JAX float32."""
    if isinstance(t, tuple) and len(t) == 2 and t_lo is None:
        return jnp.asarray(t[0], jnp.float32), jnp.asarray(t[1], jnp.float32)
    if t_lo is not None:
        return jnp.asarray(t, jnp.float32), jnp.asarray(t_lo, jnp.float32)
    if isinstance(t, (int, float, np.number)):
        t64 = np.float64(t)
        hi = np.float32(t64)
        lo = np.float32(t64 - np.float64(hi))
        return jnp.asarray(hi, jnp.float32), jnp.asarray(lo, jnp.float32)
    if isinstance(t, np.ndarray):
        t64 = t.astype(np.float64)
        hi = t64.astype(np.float32)
        lo = (t64 - hi.astype(np.float64)).astype(np.float32)
        return jnp.asarray(hi, jnp.float32), jnp.asarray(lo, jnp.float32)
    arr = jnp.asarray(t)
    hi = arr.astype(jnp.float32)
    if arr.dtype in (jnp.int32, jnp.uint32):
        # The upper 24 bits and the low byte are independently exact in float32.
        # Subtracting the rounded high word first also works at both int32 limits.
        upper = (arr >> 8).astype(jnp.float32) * 256.0
        lower = (arr & 255).astype(jnp.float32)
        lo = (upper - hi) + lower
    elif arr.dtype in (jnp.float64, jnp.int64, jnp.uint64):
        lo = (arr.astype(jnp.float64) - hi.astype(jnp.float64)).astype(jnp.float32)
    else:
        lo = jnp.zeros_like(hi)
    return hi, lo


DEFAULT_UNIT_CONVERTERS: dict[tuple[str, str], Callable[[float], float]] = {
    ("mm", "m"): lambda x: x * 1e-3,
    ("m", "mm"): lambda x: x * 1e3,
    ("cm", "m"): lambda x: x * 1e-2,
    ("m", "cm"): lambda x: x * 1e2,
    ("km", "m"): lambda x: x * 1e3,
    ("m", "km"): lambda x: x * 1e-3,
    ("C", "K"): lambda x: x + 273.15,
    ("°C", "K"): lambda x: x + 273.15,
    ("K", "C"): lambda x: x - 273.15,
    ("K", "°C"): lambda x: x - 273.15,
    ("F", "C"): lambda x: (x - 32.0) * (5.0 / 9.0),
    ("°F", "°C"): lambda x: (x - 32.0) * (5.0 / 9.0),
    ("C", "F"): lambda x: x * (9.0 / 5.0) + 32.0,
    ("°C", "°F"): lambda x: x * (9.0 / 5.0) + 32.0,
    ("Pa", "kPa"): lambda x: x * 1e-3,
    ("kPa", "Pa"): lambda x: x * 1e3,
    ("bar", "kPa"): lambda x: x * 100.0,
    ("kPa", "bar"): lambda x: x * 1e-2,
    ("bar", "Pa"): lambda x: x * 1e5,
    ("Pa", "bar"): lambda x: x * 1e-5,
    ("g", "kg"): lambda x: x * 1e-3,
    ("kg", "g"): lambda x: x * 1e3,
    ("t", "kg"): lambda x: x * 1e3,
    ("kg", "t"): lambda x: x * 1e-3,
    ("L/s", "m3/h"): lambda x: x * 3.6,
    ("m3/h", "L/s"): lambda x: x / 3.6,
}


def empty_obs_batch(capacity: int) -> ObsBatch:
    """A batch with room for `capacity` records and none in use."""
    z = jnp.zeros(capacity, jnp.float32)
    i = jnp.zeros(capacity, jnp.int32)
    return ObsBatch(i, i, z, z, z, jnp.ones(capacity, jnp.float32), jnp.ones(capacity, jnp.float32),
                    jnp.zeros(capacity, bool), z, z)


def visible(batch: ObsBatch, decision_time, max_age=jnp.inf, *, decision_time_lo=None):
    """(mask of usable records, number of records skipped as too old) at decision_time.

    Uses two-float (hi + lo) timestamp differences when `observed_at_lo`/`arrived_at_lo` are
    present. Unix timestamps a microsecond apart can still round to the same pair and admit a future record.
    For finer timing subtract a common origin on the host before splitting all times.
    Inside `jax.jit`, pass a two-float pair `(t_hi, t_lo)` (from `split_time(t)`) or
    `decision_time_lo=...` so JAX does not truncate Python float64 timestamps before entry."""
    dt_hi, dt_lo = _split_time_f32(decision_time, decision_time_lo)
    arr_lo = jnp.zeros_like(batch.arrived_at) if batch.arrived_at_lo is None else batch.arrived_at_lo
    obs_lo = jnp.zeros_like(batch.observed_at) if batch.observed_at_lo is None else batch.observed_at_lo
    arr_delta = (batch.arrived_at - dt_hi) + (arr_lo - dt_lo)
    obs_age = (dt_hi - batch.observed_at) + (dt_lo - obs_lo)
    arrived = batch.valid & (arr_delta <= 0.0)
    fresh = obs_age <= max_age
    return arrived & fresh, jnp.sum(arrived & ~fresh)


@dataclass(frozen=True)
class SensorInfo:
    """Description of one channel of the instruments."""
    sensor_id: int
    channel: str
    unit: str
    location: int | None = None      # index into the env's geometry (line, node, ...)
    dtype: str = "float32"
    operator: str = ""               # name of the observation operator component
    default_error: float = 1.0       # std in `unit` when a record has none
    description: str = ""


class SensorRegistry:
    """Host-side table of sensors; the observation operator returns one value per sensor_id."""

    def __init__(self, sensors: Sequence[SensorInfo]):
        self.sensors = list(sensors)
        ids = [s.sensor_id for s in self.sensors]
        if ids != list(range(len(ids))):
            raise ValueError("sensor_id must be 0..n-1 in order")
        self.channels = sorted({s.channel for s in self.sensors})

    def __len__(self):
        return len(self.sensors)

    def channel_index(self, sensor_id: int) -> int:
        return self.channels.index(self.sensors[sensor_id].channel)

    def to_dict(self) -> list[dict]:
        return [s.__dict__.copy() for s in self.sensors]


@dataclass
class ObservationRecord:
    """Host-side record as it arrives from outside (or from a replay).

    When `unit` differs from `SensorInfo.unit`, `value` is converted to the registry unit and an
    explicit `observation_error` (interpreted as a std in `unit`) is scaled by the converter's
    local absolute slope `|df/dx|` (exact for all affine conversions, including offset units such
    as °C <-> K). When `observation_error is None`, `SensorInfo.default_error` (already in the
    registry unit) is used directly.
    """
    sensor_id: int
    value: float
    observed_at: float
    arrived_at: float
    quality: float = 1.0
    observation_error: float | None = None
    unit: str | None = None


def _is_valid_sensor_id(sid, n_sensors: int) -> bool:
    if isinstance(sid, (bool, np.bool_)):
        return False
    if not isinstance(sid, (int, np.integer)):
        return False
    return 0 <= int(sid) < n_sensors


def pack_records(records: Sequence[ObservationRecord], registry: SensorRegistry, capacity: int,
                 decision_time: float | None = None, max_age: float = math.inf,
                 converters: dict | None = None, dedup: str = "latest"):
    """Host side: validate sensor_id, timestamps, quality, unit conversion, scaled observation_error
    and float32 finiteness BEFORE deduplication; filter by arrival (arrived_at <= decision_time);
    drop too-old ones; de-duplicate valid converted records on (sensor_id, observed_at) keeping
    either the latest (`dedup="latest"`) or earliest (`dedup="earliest"`) arrival; sort by
    observed_at; split timestamps into float32 (hi, lo) pairs for Unix-epoch precision; pad to
    `capacity`. Returns (ObsBatch, stats dict with counts)."""
    if decision_time is not None and not math.isfinite(decision_time):
        raise ValueError("decision_time must be finite")
    if dedup not in ("latest", "earliest"):
        raise ValueError(f"dedup must be 'latest' or 'earliest', got {dedup!r}")
    stats = dict(future=0, too_old=0, duplicate=0, overflow=0, unit_error=0,
                 invalid_id=0, invalid_time=0, invalid_value=0, bad_quality=0)
    conv_table = {**DEFAULT_UNIT_CONVERTERS, **(converters or {})}
    n_sensors = len(registry.sensors)
    best: dict = {}
    for r in records:
        if not _is_valid_sensor_id(r.sensor_id, n_sensors):
            stats["invalid_id"] += 1
            continue
        sid = int(r.sensor_id)
        try:
            obs_t = float(r.observed_at)
            arr_t = float(r.arrived_at)
        except (TypeError, ValueError):
            stats["invalid_time"] += 1
            continue
        if (not (math.isfinite(obs_t) and math.isfinite(arr_t)) or arr_t < obs_t
                or not (math.isfinite(float(np.float32(obs_t))) and math.isfinite(float(np.float32(arr_t))))):
            stats["invalid_time"] += 1
            continue
        try:
            q = float(r.quality)
        except (TypeError, ValueError):
            stats["bad_quality"] += 1
            continue
        if not (0.0 < q <= 1.0 and np.float32(q) > 0.0):
            stats["bad_quality"] += 1
            continue
        try:
            v_raw = float(r.value)
            err_raw = None if r.observation_error is None else float(r.observation_error)
        except (TypeError, ValueError):
            stats["invalid_value"] += 1
            continue
        if not math.isfinite(v_raw) or (err_raw is not None and (not math.isfinite(err_raw) or err_raw <= 0.0)):
            stats["invalid_value"] += 1
            continue
        info = registry.sensors[sid]
        if r.unit is not None and r.unit != info.unit:
            conv = conv_table.get((r.unit, info.unit))
            if conv is None:
                stats["unit_error"] += 1
                continue
            try:
                v = float(conv(v_raw))
                if err_raw is None:
                    err = float(info.default_error)
                else:
                    v_plus = float(conv(v_raw + err_raw))
                    v_minus = float(conv(v_raw - err_raw))
                    err = 0.5 * abs(v_plus - v_minus)
            except Exception:
                stats["invalid_value"] += 1
                continue
        else:
            v = v_raw
            err = float(info.default_error) if err_raw is None else err_raw
        v32 = float(np.float32(v))
        err32 = float(np.float32(err))
        if (not math.isfinite(v) or not math.isfinite(v32)
                or not math.isfinite(err) or err <= 0.0 or not math.isfinite(err32) or err32 <= 0.0):
            stats["invalid_value"] += 1
            continue
        if decision_time is not None and arr_t > decision_time:
            stats["future"] += 1
            continue
        if decision_time is not None and obs_t < decision_time - max_age:
            stats["too_old"] += 1
            continue
        key = (sid, obs_t)
        if key in best:
            stats["duplicate"] += 1
            if dedup == "latest" and arr_t < best[key][4]:
                continue
            if dedup == "earliest" and arr_t >= best[key][4]:
                continue
        best[key] = (sid, registry.channel_index(sid), v, obs_t, arr_t, q, err)
    rows = sorted(best.values(), key=lambda row: (row[3], row[0]))
    if len(rows) > capacity:
        stats["overflow"] = len(rows) - capacity
        rows = rows[len(rows) - capacity:]  # keep the most recent observations
    n = len(rows)
    cols = list(zip(*rows)) if rows else [()] * 7
    pad = lambda c, dt, fill: np.concatenate([np.asarray(c, dt), np.full(capacity - n, fill, dt)])  # noqa: E731
    obs_t64 = np.asarray(cols[3], np.float64) if n else np.zeros(0, np.float64)
    arr_t64 = np.asarray(cols[4], np.float64) if n else np.zeros(0, np.float64)
    obs_hi = obs_t64.astype(np.float32)
    obs_lo = (obs_t64 - obs_hi.astype(np.float64)).astype(np.float32)
    arr_hi = arr_t64.astype(np.float32)
    arr_lo = (arr_t64 - arr_hi.astype(np.float64)).astype(np.float32)
    pad_f32 = lambda a: np.concatenate([a, np.zeros(capacity - n, np.float32)])  # noqa: E731
    batch = ObsBatch(jnp.asarray(pad(cols[0], np.int32, 0)), jnp.asarray(pad(cols[1], np.int32, 0)),
                     jnp.asarray(pad(cols[2], np.float32, 0.0)),
                     jnp.asarray(pad_f32(obs_hi)), jnp.asarray(pad_f32(arr_hi)),
                     jnp.asarray(pad(cols[5], np.float32, 1.0)),
                     jnp.asarray(pad(cols[6], np.float32, 1.0)),
                     jnp.asarray(np.arange(capacity) < n),
                     jnp.asarray(pad_f32(obs_lo)), jnp.asarray(pad_f32(arr_lo)))
    return batch, stats


def batch_to_records(batch: ObsBatch) -> list[ObservationRecord]:
    """The valid rows of a batch as a list of `ObservationRecord`."""
    b = jax.device_get(batch)
    obs_lo = None if b.observed_at_lo is None else np.asarray(b.observed_at_lo, np.float64)
    arr_lo = None if b.arrived_at_lo is None else np.asarray(b.arrived_at_lo, np.float64)
    out = []
    for i in np.flatnonzero(np.asarray(b.valid)):
        ot = float(np.float64(b.observed_at[i]) + (0.0 if obs_lo is None else obs_lo[i]))
        at = float(np.float64(b.arrived_at[i]) + (0.0 if arr_lo is None else arr_lo[i]))
        out.append(ObservationRecord(int(b.sensor_id[i]), float(b.value[i]), ot, at,
                                     float(b.quality[i]), float(b.observation_error[i])))
    return out


# ---- control log and replay --------------------------------------------------------------------
class ControlLog:
    """Actions actually applied, with their times (host side), kept next to the observations."""

    def __init__(self):
        self.times: list[float] = []
        self.actions: list = []

    def append(self, applied_at: float, action) -> None:
        applied_at = float(applied_at)
        if not math.isfinite(applied_at):
            raise ValueError("control timestamp must be finite")
        if self.times and applied_at < self.times[-1]:
            raise ValueError("control log must be appended in time order")
        host_action = jax.device_get(action)
        self.times.append(applied_at)
        self.actions.append(host_action)

    def between(self, t0: float, t1: float):
        """Actions with t0 < applied_at <= t1, as (times, list of actions)."""
        idx = [i for i, t in enumerate(self.times) if t0 < t <= t1]
        return [self.times[i] for i in idx], [self.actions[i] for i in idx]

    def last_before(self, t: float):
        idx = [i for i, ti in enumerate(self.times) if ti <= t]
        return None if not idx else self.actions[idx[-1]]

    def arrays(self):
        return np.asarray(self.times), (stack_trees(self.actions) if self.actions else None)


def _strict_int_sensor_id(raw) -> int:
    """Validate that `raw` is a genuine integer sensor ID (rejecting bool, NaN/Inf, fractional floats)."""
    if isinstance(raw, jax.Array) and raw.ndim == 0:
        raw = raw.item()
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"sensor_id must be an integer, got bool {raw!r}")
    if isinstance(raw, (int, np.integer)):
        return int(raw)
    if isinstance(raw, (float, np.floating)):
        v = float(raw)
        if not math.isfinite(v) or not v.is_integer():
            raise ValueError(f"sensor_id must be an exact integer, got {raw!r}")
        return int(v)
    raise ValueError(f"sensor_id must be an integer, got {type(raw).__name__} {raw!r}")


class ReplaySource:
    """Host-side replay of recorded observations (and the control log), ordered by arrival time.
    `poll(t)` returns the records that arrived in (last poll time, t] — never one with
    arrived_at > t — so a replay is causal and, being deterministic, reproducible."""

    def __init__(self, records: Sequence[ObservationRecord], control_log: ControlLog | None = None):
        valid_recs: list[ObservationRecord] = []
        self.dropped_invalid = 0
        for r in records:
            try:
                sid = _strict_int_sensor_id(r.sensor_id)
            except ValueError:
                self.dropped_invalid += 1
                continue
            arr_t = float(r.arrived_at)
            obs_t = float(r.observed_at)
            if not (math.isfinite(arr_t) and math.isfinite(obs_t)):
                self.dropped_invalid += 1
                continue
            valid_recs.append(ObservationRecord(sid, r.value, obs_t, arr_t, r.quality, r.observation_error, r.unit))
        self.records = sorted(valid_recs, key=lambda r: (r.arrived_at, r.observed_at, r.sensor_id))
        self.control_log = control_log
        self.reset()

    @classmethod
    def from_arrays(cls, sensor_id, value, observed_at, arrived_at, quality=None, error=None,
                    control_log=None):
        n = len(sensor_id)
        q = np.ones(n) if quality is None else quality
        recs = []
        for i in range(n):
            sid = _strict_int_sensor_id(sensor_id[i])
            recs.append(ObservationRecord(
                sid, float(value[i]), float(observed_at[i]), float(arrived_at[i]),
                float(q[i]), None if error is None else float(error[i]),
            ))
        return cls(recs, control_log)

    def reset(self):
        self._pos = 0
        self._t = -math.inf

    def poll(self, t: float) -> list[ObservationRecord]:
        t_val = float(t)
        if not math.isfinite(t_val):
            raise ValueError(f"ReplaySource.poll decision time must be finite, got {t!r}")
        if t_val < self._t:
            raise ValueError("ReplaySource.poll must be called with non-decreasing times")
        out = []
        while self._pos < len(self.records) and self.records[self._pos].arrived_at <= t_val:
            out.append(self.records[self._pos])
            self._pos += 1
        self._t = t_val
        return out


# ---- beliefs and estimators ---------------------------------------------------------------------
class Belief(NamedTuple):
    """Ensemble belief and the time it refers to."""
    ensemble: Any        # pytree with leading axis E (members = env states, or estimated vectors)
    t: jax.Array         # float32 s, high part of belief time
    last_obs: jax.Array  # float32[n_sensors] high part of observed_at (-inf if none)
    n_skipped: jax.Array  # int32, records skipped as too old so far
    t_lo: jax.Array | None = None          # float32 s low residual of belief time
    last_obs_lo: jax.Array | None = None   # float32[n_sensors] low residual of last_obs


class Estimator:
    """Protocol; see the module docstring."""

    def init(self, key, params) -> Belief:
        raise NotImplementedError

    def predict(self, belief: Belief, applied_actions, t_next, key, params) -> Belief:
        raise NotImplementedError

    def project(self, state, params) -> jax.Array:
        raise NotImplementedError

    def update(self, prior: Belief, observed: ObsBatch, key, params):
        raise NotImplementedError

    def validate(self, state, params) -> dict:
        return {}

    def summary(self, belief: Belief) -> dict:
        raise NotImplementedError


class EnsembleKalman(Estimator):
    """Stochastic ensemble Kalman filter whose members are full env states propagated with the env's
    own `step` (via ensemble_step) under the estimator's *believed* params.

    vec_fn(state) -> [n] estimated variables (physical subset + latents)
    set_fn(state, vec) -> state with the estimated variables replaced and derived state recomputed
    operator(state, params) -> [n_sensors] predicted sensor values
    validate_fn(state, params) -> dict of bool flags (optional)
    names: labels of the n estimated variables (for summary / export).
    Masked or invisible records give an exact no-op update, so without observations the filter is
    open-loop prediction whose spread grows with the model's process noise. Records observed
    before the belief time are used as if current, with their error std inflated by
    age_error_rate * (t - observed_at) (first version; no smoother).
    """

    def __init__(self, env: Env, reset_params, ensemble_size: int, vec_fn: Callable, set_fn: Callable,
                 operator: Callable, n_sensors: int, names: Sequence[str], validate_fn: Callable | None = None,
                 inflation: float = 1.0, age_error_rate: float = 0.0, max_age: float = math.inf):
        self.env, self.reset_params, self.E = env, reset_params, int(ensemble_size)
        self.vec_fn, self.set_fn, self.operator = vec_fn, set_fn, operator
        self.n_sensors, self.names, self.validate_fn = int(n_sensors), tuple(names), validate_fn
        self.inflation, self.age_error_rate, self.max_age = inflation, age_error_rate, max_age

    def init(self, key, params=None):
        keys = jax.random.split(key, self.E)
        ens, _ = jax.vmap(self.env.reset, in_axes=(0, None))(keys, self.reset_params)
        return Belief(
            ens,
            jnp.float32(0.0),
            jnp.full(self.n_sensors, -jnp.inf, jnp.float32),
            jnp.int32(0),
            jnp.float32(0.0),
            jnp.zeros(self.n_sensors, jnp.float32),
        )

    def predict(self, belief, applied_actions, t_next, key, params):
        """Propagate one step. Split absolute UTC on the host before a JIT call."""
        keys = jax.random.split(key, self.E)
        ens, *_ = ensemble_step(self.env, belief.ensemble, applied_actions, keys, params)
        t_hi, t_lo = _split_time_f32(t_next)
        return belief._replace(ensemble=ens, t=t_hi, t_lo=t_lo)

    def project(self, state, params):
        return self.operator(state, params)

    def update(self, prior, observed: ObsBatch, key, params):
        dt_hi, dt_lo = _split_time_f32(prior.t, prior.t_lo)
        mask, n_old = visible(observed, (dt_hi, dt_lo), self.max_age)
        arr_lo = jnp.zeros_like(observed.arrived_at) if observed.arrived_at_lo is None else observed.arrived_at_lo
        obs_lo = jnp.zeros_like(observed.observed_at) if observed.observed_at_lo is None else observed.observed_at_lo
        valid_sid = (observed.sensor_id >= 0) & (observed.sensor_id < self.n_sensors)
        safe_sid = jnp.where(valid_sid, observed.sensor_id, jnp.int32(0))
        causal = ((observed.arrived_at - observed.observed_at) + (arr_lo - obs_lo)) >= 0.0
        not_future_obs = ((observed.observed_at - dt_hi) + (obs_lo - dt_lo)) <= 0.0
        mask = (mask
                & valid_sid
                & not_future_obs
                & causal
                & jnp.isfinite(observed.value)
                & jnp.isfinite(observed.observation_error)
                & (observed.observation_error > 0.0)
                & jnp.isfinite(observed.quality)
                & (observed.quality > 0.0)
                & (observed.quality <= 1.0))

        X = jax.vmap(self.vec_fn)(prior.ensemble)                                  # [E, n]
        Yall = jax.vmap(lambda s: self.operator(s, params))(prior.ensemble)       # [E, S]
        Y = Yall[:, safe_sid]                                                      # [E, M]
        # Mask out any sensor channel whose projection is non-finite BEFORE forming ym/Ay
        # so padded/unavailable channels (e.g. sensor 0 NaN with capacity > 1) never pollute Ay*0 -> NaN.
        y_finite = jnp.all(jnp.isfinite(Y), axis=0)
        mask = mask & y_finite

        safe_obs_t = jnp.where(mask, observed.observed_at, dt_hi)
        safe_obs_lo = jnp.where(mask, obs_lo, dt_lo)
        safe_val = jnp.where(mask, observed.value, jnp.float32(0.0))
        safe_err = jnp.where(mask, observed.observation_error, jnp.float32(1.0))
        safe_q = jnp.where(mask, jnp.clip(observed.quality, 1e-6, 1.0), jnp.float32(1.0))
        age = jnp.maximum((dt_hi - safe_obs_t) + (dt_lo - safe_obs_lo), jnp.float32(0.0))
        sd = safe_err + self.age_error_rate * age
        raw_var = (sd * sd) / safe_q
        var_ok = jnp.isfinite(sd) & (sd > 0.0) & jnp.isfinite(raw_var) & (raw_var > 0.0)
        mask = mask & var_ok

        # Re-mask values/projections/variances with final `mask` so zero NaNs/Infs reach linear algebra
        Y_safe = jnp.where(mask[None, :], Y, jnp.float32(0.0))
        xm, ym = X.mean(0), Y_safe.mean(0)
        Ax = (X - xm) * self.inflation
        Ay = jnp.where(mask[None, :], (Y_safe - ym) * self.inflation, jnp.float32(0.0))
        X = xm + Ax
        r = jnp.where(mask, raw_var, jnp.float32(1.0))
        e1 = self.E - 1
        Cxy = Ax.T @ Ay / e1                               # [n, M]
        Cyy = Ay.T @ Ay / e1 + jnp.diag(r)                 # [M, M]
        eps = jax.random.normal(key, Y.shape) * jnp.sqrt(r)
        innov = jnp.where(mask, jnp.where(mask, safe_val, 0.0) + eps - (ym + Ay), jnp.float32(0.0))
        Xa = X + jnp.linalg.solve(Cyy, innov.T).T @ Cxy.T
        # no usable record: return the prior bit-for-bit (open-loop prediction)
        ens = tree_where(jnp.any(mask), jax.vmap(self.set_fn)(prior.ensemble, Xa), prior.ensemble)

        # Update two-float (last_obs, last_obs_lo) per sensor using exact two-float ordering
        last_hi = prior.last_obs
        last_lo = jnp.zeros_like(last_hi) if prior.last_obs_lo is None else prior.last_obs_lo

        def _upd_last(carry, rec):
            lh, ll = carry
            m_i, sid_i, oh_i, ol_i = rec
            cur_h = lh[sid_i]
            cur_l = ll[sid_i]
            newer = m_i & (~jnp.isfinite(cur_h) | (((oh_i - cur_h) + (ol_i - cur_l)) > 0.0))
            lh = lh.at[sid_i].set(jnp.where(newer, oh_i, cur_h))
            ll = ll.at[sid_i].set(jnp.where(newer, ol_i, cur_l))
            return (lh, ll), None

        (last_hi, last_lo), _ = jax.lax.scan(
            _upd_last, (last_hi, last_lo), (mask, safe_sid, safe_obs_t, safe_obs_lo)
        )
        post = prior._replace(
            ensemble=ens, last_obs=last_hi, last_obs_lo=last_lo, n_skipped=prior.n_skipped + n_old
        )
        flags = self.validate(ens, params)
        return post, dict(n_used=jnp.sum(mask), n_too_old=n_old, **flags)

    def validate(self, ensemble, params):
        if self.validate_fn is None:
            return {}
        f = jax.vmap(lambda s: self.validate_fn(s, params))(ensemble)
        return {k: jnp.mean(jnp.asarray(v, jnp.float32)) for k, v in f.items()}  # fraction OK

    def summary(self, belief):
        X = jax.vmap(self.vec_fn)(belief.ensemble)
        dt_hi, dt_lo = _split_time_f32(belief.t, belief.t_lo)
        last_lo = jnp.zeros_like(belief.last_obs) if belief.last_obs_lo is None else belief.last_obs_lo
        age = jnp.where(
            jnp.isfinite(belief.last_obs),
            jnp.maximum((dt_hi - belief.last_obs) + (dt_lo - last_lo), jnp.float32(0.0)),
            jnp.inf,
        )
        return {"mean": X.mean(0), "std": X.std(0), "obs_age": age,
                "obs_valid": jnp.isfinite(belief.last_obs).astype(jnp.float32)}

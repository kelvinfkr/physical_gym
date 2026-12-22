# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Sensor building blocks: periodic or on-demand sampling, reporting delay, dropout, noise,
sample-and-hold. All buffers have fixed shapes and live in the env state.

Timeline of one sensor (times in control steps):
  * at step t the env calls `sensor_update(ss, spec, t, true_value, key, ...)` with the TRUE
    value of the new state; a sample is taken if t is on the schedule (t - phase) % period == 0
    or if `demand` is set (information-gathering action); with probability `dropout` it is lost;
  * a sample taken at t is reported at t + delay (ring buffer of length delay + 1); when it is
    reported, measurement noise N(0, noise_std^2) is added once and the value is HELD until the
    next report;
  * `sensor_read(ss, t)` returns (value, age, valid): the held reported value, the time since that
    value was measured (steps, so age >= delay), and whether any value has been reported yet.
    When not valid, value = 0 and age = 0.

The held TRUE value is kept next to the noisy one (`true_value`) so that a particle filter can
evaluate the likelihood of a report given a particle's state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class SensorSpec:
    """Sampling period, reporting delay and phase of one instrument, in steps."""
    period: int = 1    # steps between scheduled samples; 0 = only on demand
    delay: int = 0     # steps from sampling to reporting
    phase: int = 0     # schedule offset

    @property
    def length(self) -> int:
        return self.delay + 1


class SensorState(NamedTuple):
    """Memory of one instrument: samples under way and the reading it shows."""
    buf_true: jax.Array   # [delay+1, *shape] sampled true values
    buf_ok: jax.Array     # [delay+1] sample present (taken and not dropped)
    buf_t: jax.Array      # [delay+1] int32 time of the sample (-1 empty)
    true_value: jax.Array  # [*shape] held true value of the last report
    value: jax.Array      # [*shape] held reported (noisy) value
    t_meas: jax.Array     # int32 time the held value was measured (-1 none yet)


class Reading(NamedTuple):
    """What the instrument shows: value, age in steps and whether there is a value at all."""
    value: jax.Array
    age: jax.Array        # steps since the held value was measured (0 if not valid)
    valid: jax.Array      # bool


def sensor_init(spec: SensorSpec, shape=(), dtype=jnp.float32, value=None, t0: int = 0) -> SensorState:
    """Empty sensor; with `value`, start with that value reported as measured at t0 (no noise)."""
    L = spec.length
    z = jnp.zeros(shape, dtype)
    v = z if value is None else jnp.asarray(value, dtype).reshape(shape)
    return SensorState(buf_true=jnp.zeros((L,) + tuple(shape), dtype), buf_ok=jnp.zeros(L, bool),
                       buf_t=jnp.full(L, -1, jnp.int32), true_value=v, value=v,
                       t_meas=jnp.asarray(-1 if value is None else t0, jnp.int32))


def sensor_update(ss: SensorState, spec: SensorSpec, t, true_value, key, noise_std=0.0,
                  dropout=0.0, demand=False) -> SensorState:
    """Advance the instrument to step `t`: take a sample if one is due and show the samples whose delay has passed."""
    t = jnp.asarray(t, jnp.int32)
    L = spec.length
    k_drop, k_noise = jax.random.split(key)
    sched = ((t - spec.phase) % spec.period == 0) if spec.period > 0 else jnp.bool_(False)
    take = (sched | jnp.asarray(demand, bool)) & (jax.random.uniform(k_drop) >= dropout)
    w = t % L
    true_value = jnp.asarray(true_value, ss.buf_true.dtype)
    buf_true = ss.buf_true.at[w].set(true_value)
    buf_ok = ss.buf_ok.at[w].set(take)
    buf_t = ss.buf_t.at[w].set(t)
    r = (t - spec.delay) % L
    rel = buf_ok[r] & (buf_t[r] == t - spec.delay)
    v_true = buf_true[r]
    noisy = v_true + noise_std * jax.random.normal(k_noise, v_true.shape, v_true.dtype)
    return SensorState(buf_true, buf_ok, buf_t,
                       true_value=jnp.where(rel, v_true, ss.true_value),
                       value=jnp.where(rel, noisy, ss.value),
                       t_meas=jnp.where(rel, buf_t[r], ss.t_meas))


def sensor_read(ss: SensorState, t) -> Reading:
    """The reading shown at step `t`."""
    valid = ss.t_meas >= 0
    age = jnp.where(valid, jnp.asarray(t, jnp.int32) - ss.t_meas, 0)
    return Reading(value=jnp.where(valid, ss.value, 0.0), age=age, valid=valid)


def just_reported(ss: SensorState, t, spec: SensorSpec) -> jax.Array:
    """True at the step a new value was reported (age == delay)."""
    return (ss.t_meas >= 0) & (jnp.asarray(t, jnp.int32) - ss.t_meas == spec.delay)

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""TankEnv: a one-tank level-control toy that exercises every part of the contract.

Hidden state: AR(1) inflow latent and a per-episode leak coefficient drawn at reset.
Partial observability: the level gauge samples every `period` steps, reports `delay` steps later,
drops a sample with probability `dropout`, and adds noise N(0, noise_std^2) ("sensors" track).
The agent may pay for an extra reading (action "measure" = 1, an information-gathering action);
its cost appears in info["costs"]["measurement"].
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...core import spaces as S
from ...core.env import Env
from ...core.twin import ObsBatch, SensorInfo, SensorRegistry
from ...core.observation import SensorSpec, SensorState, just_reported, sensor_init, sensor_read, sensor_update


class TankParams(NamedTuple):
    """Physical constants, limits and weights of the reward."""
    capacity: jax.Array = 2.0     # m, overflow height
    area: jax.Array = 1.0         # m2
    target: jax.Array = 1.0       # m
    inflow_mean: jax.Array = 0.004  # m3/s
    inflow_sigma: jax.Array = 0.5   # stationary std of the log-inflow latent
    inflow_phi: jax.Array = 0.95
    max_outflow: jax.Array = 0.01   # m3/s at valve = 1
    leak_max: jax.Array = 0.002     # leak coefficient ~ U(0, leak_max), m^2.5/s
    noise_std: jax.Array = 0.02     # m, gauge noise ("sensors" track only)
    dropout: jax.Array = 0.0
    measure_cost: jax.Array = 0.05  # reward units per extra reading
    spill_cost: jax.Array = 10.0    # per m of overflow
    horizon: jax.Array = 200          # steps (truncation)


class TankState(NamedTuple):
    """Simulator state: level, inflow disturbance, leak, last valve position and the gauge."""
    t: jax.Array
    level: jax.Array
    z: jax.Array
    leak: jax.Array
    valve_last: jax.Array
    gauge: SensorState


class TankEnv(Env):
    """One tank with a valve: hold the level at its target while the inflow drifts and the outlet may leak."""
    name = "toy-tank"
    early_end_cost = 0.0   # charge for every step that is left after an overflow; the registered tanks set it
    obs_levels = ("full", "sensors_ideal", "sensors")
    dt_s = 60.0

    def __init__(self, obs_level: str = "sensors", period: int = 5, delay: int = 2):
        if obs_level not in self.obs_levels:
            raise ValueError(f"obs_level must be one of {self.obs_levels}")
        self.obs_level = obs_level
        self.gauge = SensorSpec(period=period, delay=delay)

    def default_params(self):
        return jax.tree.map(lambda x: jnp.asarray(x, jnp.int32 if isinstance(x, int) else jnp.float32),
                            TankParams())

    # ---- spaces
    def action_space(self, params):
        return S.Dict({
            "valve": S.Box(0.0, 1.0, (), unit="1", description="outlet valve opening"),
            "measure": S.Discrete(2, description="1 = take an extra gauge reading (costs)"),
        })

    def observation_space(self, params):
        cap = params.capacity
        if self.obs_level == "full":
            return S.Dict({
                "level": S.Box(0.0, cap, (), unit="m"),
                "inflow": S.Box(0.0, jnp.inf, (), unit="m3/s"),
                "leak": S.Box(0.0, params.leak_max, (), unit="m2.5/s", meta={"role": "hidden_param"}),
                "time": S.Box(0.0, 1.0, (), unit="1", description="t / horizon"),
            })
        return S.Dict({
            "level": S.Box(-jnp.inf, jnp.inf, (), unit="m", meta={"role": "value", "sensor": "gauge"}),
            "level_age": S.Box(0.0, jnp.inf, (), unit="s", meta={"role": "age", "of": "level"}),
            "level_valid": S.Box(0.0, 1.0, (), unit="1", meta={"role": "valid", "of": "level"}),
            "valve_last": S.Box(0.0, 1.0, (), unit="1"),
            "time": S.Box(0.0, 1.0, (), unit="1", description="t / horizon"),
        })

    # ---- model
    def _inflow(self, z, params):
        return params.inflow_mean * jnp.exp(z)

    def _noise_std(self, params):
        return params.noise_std if self.obs_level == "sensors" else 0.0

    def reset(self, key, params):
        k_l, k_z, k_leak, k_g, k_o = jax.random.split(key, 5)
        level = params.target * (0.8 + 0.4 * jax.random.uniform(k_l))
        z = params.inflow_sigma * jax.random.normal(k_z)
        leak = params.leak_max * jax.random.uniform(k_leak)
        g = sensor_init(self.gauge, (), jnp.float32)
        g = sensor_update(g, self.gauge, 0, level, k_g, self._noise_std(params), params.dropout)
        s = TankState(jnp.int32(0), level, z, leak, jnp.float32(0.0), g)
        return s, self.observe(s, params, k_o)

    def step(self, state, action, key, params):
        k_z, k_g, k_o = jax.random.split(key, 3)
        valve = jnp.clip(jnp.asarray(action["valve"], jnp.float32), 0.0, 1.0)
        measure = jnp.asarray(action["measure"]) > 0
        inflow = self._inflow(state.z, params)
        # sqrt with a finite derivative at an empty tank (same forward value; d sqrt(0) would be inf
        # and turn every gradient through the step into NaN)
        wet = state.level > 0.0
        root = jnp.where(wet, jnp.sqrt(jnp.where(wet, state.level, 1.0)), 0.0)
        out = valve * params.max_outflow + state.leak * root
        level = state.level + self.dt_s * (inflow - out) / params.area
        spill = jnp.maximum(level - params.capacity, 0.0)
        level = jnp.clip(level, 0.0, params.capacity)
        phi = params.inflow_phi
        z = phi * state.z + params.inflow_sigma * jnp.sqrt(1 - phi**2) * jax.random.normal(k_z)
        t = state.t + 1
        g = sensor_update(state.gauge, self.gauge, t, level, k_g, self._noise_std(params),
                          params.dropout, demand=measure)
        ns = TankState(t, level, z, state.leak, valve, g)
        costs = {"tracking": ((level - params.target) / params.capacity) ** 2,
                 "spill": params.spill_cost * spill,
                 "measurement": params.measure_cost * measure}
        overflow = spill > 0
        if self.early_end_cost:
            costs["early_end"] = self.early_end_cost * overflow * (params.horizon - t)
        reward = -sum(costs.values())
        truncated = (t >= params.horizon) & ~overflow
        done = overflow | truncated
        info = {"costs": costs, "truncated": truncated, "converged": jnp.bool_(True),
                "overflow": overflow, "measured": measure,
                "reported": just_reported(g, t, self.gauge)}
        return ns, self.observe(ns, params, k_o), reward.astype(jnp.float32), done, info

    # ---- observation model
    def observe(self, state, params, key):
        tf = state.t.astype(jnp.float32) / params.horizon
        if self.obs_level == "full":
            return {"level": state.level, "inflow": self._inflow(state.z, params),
                    "leak": state.leak, "time": tf}
        r = sensor_read(state.gauge, state.t)
        return {"level": r.value, "level_age": r.age.astype(jnp.float32) * self.dt_s,
                "level_valid": r.valid.astype(jnp.float32), "valve_last": state.valve_last,
                "time": tf}

    def privileged(self, state, params):
        return {"level": state.level, "inflow": self._inflow(state.z, params), "z": state.z,
                "leak": state.leak}

    def log_likelihood(self, obs, state, params):
        """log p(obs | state) of the gauge report event and value.

        Whether a new report arrived at step t is determined from the ACTUAL observation
        (level_valid > 0 and level_age == delay * dt_s), never from the particle's simulated
        dropout flag. Dropout is exogenous (independent of physical state), so we marginalise
        over it using the particle's buffered delayed true value `buf_true[(t - delay) % L]`:
          * new report arrived: log(1 - dropout) + log N(obs.level; true_level(t - delay), sd^2),
            or -inf if t < delay (no delayed sample exists) or dropout >= 1;
          * no new report arrived: 0.0 (held value carries no new state-dependent information).
        """
        if self.obs_level == "full":
            return jnp.float32(0.0)
        sd = jnp.maximum(self._noise_std(params), 1e-3)
        t_samp = state.t - self.gauge.delay
        r = t_samp % self.gauge.length
        has_delayed = (t_samp >= 0) & (state.gauge.buf_t[r] == t_samp)
        v_true = state.gauge.buf_true[r]
        obs_new = (jnp.asarray(obs["level_valid"]) > 0.5) & (
            jnp.abs(jnp.asarray(obs["level_age"], jnp.float32) - self.gauge.delay * self.dt_s) < 0.5 * self.dt_s
        )
        e = (jnp.asarray(obs["level"], jnp.float32) - v_true) / sd
        ll_val = -0.5 * e**2 - jnp.log(sd) - 0.5 * math.log(2 * math.pi)
        p_report = jnp.clip(1.0 - params.dropout, 0.0, 1.0)
        ll_new = jnp.where(has_delayed & (p_report > 0.0), ll_val + jnp.log(jnp.maximum(p_report, 1e-30)), -jnp.inf)
        return jnp.where(obs_new, ll_new, jnp.float32(0.0)).astype(jnp.float32)

    # ---- rendering
    def render_spec(self, params):
        return {
            "scenario": self.name, "dt_s": self.dt_s,
            "geometry": {"type": "tank", "width_m": float(params.area) ** 0.5,
                         "height_m": float(params.capacity), "target_m": float(params.target)},
            "layers": [{"name": "water", "kind": "fill_level", "variable": "level"}],
            "variables": {"level": {"unit": "m", "range": [0.0, float(params.capacity)],
                                    "colormap": "blues"},
                          "inflow": {"unit": "m3/s", "colormap": "greys"}},
            "events": [{"type": "overflow", "info_key": "overflow", "label": "overflow"},
                       {"type": "measurement", "info_key": "measured", "label": "extra reading"}],
            "series": {"reward": {"unit": "1"}, "info/costs/tracking": {"unit": "1"}},
        }

    def frame(self, state, params):
        return {"level": state.level[None], "inflow": self._inflow(state.z, params)[None]}

    def observed_frame(self, obs, params):
        if self.obs_level == "full":
            return {"level": jnp.asarray(obs["level"])[None]}
        return {"level": jnp.asarray(obs["level"])[None], "level_age": jnp.asarray(obs["level_age"])[None]}

    # ---- digital-twin hooks ---------------------------------------------------------
    # sensor 0: level gauge (every `period` steps, reported `delay` steps late)
    # sensor 1: inflow meter (every 3 steps, on time) -> a multirate setting
    TWIN_NAMES = ("level", "z", "leak")

    def sensor_registry(self) -> SensorRegistry:
        return SensorRegistry([
            SensorInfo(0, "level", "m", location=0, operator="level", default_error=0.02),
            SensorInfo(1, "inflow", "m3/s", location=0, operator="inflow", default_error=2e-4),
        ])

    def observation_operator(self, state, params):
        """Predicted value of every sensor (by sensor_id) for a state."""
        return jnp.stack([state.level, self._inflow(state.z, params)])

    def synthetic_observations(self, state, params, key, inflow_every: int = 3) -> ObsBatch:
        """Records the real plant would send after `state` (simulator truth -> sensor data)."""
        k1, k2 = jax.random.split(key)
        t_s = state.t.astype(jnp.float32) * self.dt_s
        g = self.gauge
        gauge_on = (g.period > 0) & ((state.t - g.phase) % max(g.period, 1) == 0)
        flow_on = state.t % inflow_every == 0
        err = jnp.array([0.02, 2e-4], jnp.float32)
        val = self.observation_operator(state, params) + err * jax.random.normal(k1, (2,))
        return ObsBatch(sensor_id=jnp.array([0, 1], jnp.int32), channel=jnp.array([0, 1], jnp.int32),
                        value=val.astype(jnp.float32), observed_at=jnp.stack([t_s, t_s]),
                        arrived_at=jnp.stack([t_s + g.delay * self.dt_s, t_s]),
                        quality=jnp.ones(2, jnp.float32), observation_error=err,
                        valid=jnp.stack([gauge_on, flow_on]),
                        observed_at_lo=jnp.zeros(2, jnp.float32), arrived_at_lo=jnp.zeros(2, jnp.float32))

    def twin_vec(self, state):
        return jnp.stack([state.level, state.z, state.leak])

    def twin_set(self, state, vec):
        """Write estimated variables back (latents first), then recompute derived state: here only
        clipping to physical bounds (the gauge buffer is sensor-side, not re-estimated)."""
        level, z, leak = vec[0], vec[1], vec[2]
        return state._replace(level=jnp.maximum(level, 0.0), z=z, leak=jnp.maximum(leak, 0.0))

    def validate(self, state, params):
        return {"level_in_bounds": (state.level >= 0) & (state.level <= params.capacity),
                "leak_nonnegative": state.leak >= 0}

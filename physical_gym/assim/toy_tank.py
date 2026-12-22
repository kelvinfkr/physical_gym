# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Estimators for ``toy-tank-v1``: a complete small example of attaching a twin to an environment.

What is hidden: the present level (the gauge samples every few steps, reports late and is noisy), the
inflow, the leak coefficient, and how much the outlet valve really passes. What the estimator reads:
gauge reports (when a new one arrives) and the applied valve position. The twin is the tank model with
its own believed parameters; the outlet multiplier is an augmented parameter with a slow random walk.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..envs.toy_tank import TankState, TankTwin
from .ekf import EKF
from .enkf import EnKF
from .protocol import Field, TwinModel, dense_records
from .variational import Variational


class TankTwinState(NamedTuple):
    """State of the twin during estimation: the tank and the logarithm of its outlet multiplier."""
    env: TankState
    log_outflow: jax.Array      # log multiplier of max_outflow (augmented parameter)


class TankTwinConfig(NamedTuple):
    """Prior spreads and random walks of the estimator of the toy tank."""
    sd_log_outflow: float = 0.10     # prior spread of the outlet multiplier
    rw_log_outflow: float = 0.002    # its random walk per step
    q_level: float = 0.03            # model error of the level balance, m per step
    r_scale: float = 1.0             # factor on the gauge noise the twin believes in


EMPTY = 1e-4        # m, lowest level a member may take: Torricelli's sqrt(level) has no derivative at an empty tank
FIELDS = (Field("level", "m", low=0.0, high=2.0), Field("inflow", "m3/s", low=0.0),
          Field("leak", "m2.5/s", kind="param", low=0.0), Field("max_outflow", "m3/s", kind="param", low=0.0))


def tank_model(env: TankTwin, cfg: TankTwinConfig = TankTwinConfig()) -> TwinModel:
    """``env`` is the twin's tank. Its own ``step`` does the physics; the random part of the inflow is
    switched off there and added here as explicit noise."""
    quiet = jax.random.PRNGKey(0)           # only feeds the twin's unused gauge

    def member(params, x):
        return params._replace(max_outflow=params.max_outflow * jnp.exp(x.log_outflow))

    def init(key, params, context):
        k1, k2 = jax.random.split(key)
        s, _ = env.reset(k1, params)
        return TankTwinState(s, cfg.sd_log_outflow * jax.random.normal(k2))

    def step(x, action, w, params):
        p = member(params, x)
        s, *_ = env.step(x.env, action, quiet, p._replace(inflow_sigma=jnp.zeros_like(p.inflow_sigma)))
        z = s.z + p.inflow_sigma * jnp.sqrt(1 - p.inflow_phi**2) * w[0]
        level = jnp.clip(s.level + cfg.q_level * w[1], EMPTY, p.capacity)
        return TankTwinState(s._replace(z=z, level=level), x.log_outflow + cfg.rw_log_outflow * w[2])

    def vec(x):
        return jnp.stack([x.env.level, x.env.z, x.env.leak, x.log_outflow])

    def set_(x, v):
        s = x.env._replace(level=jnp.maximum(v[0], EMPTY), z=v[1], leak=jnp.maximum(v[2], 0.0))
        return TankTwinState(s, v[3])

    def report(x, params):
        p = member(params, x)
        return jnp.stack([x.env.level, p.inflow_mean * jnp.exp(x.env.z), x.env.leak, p.max_outflow])

    def mean_prior(params, context):
        s, _ = env.reset(quiet, params)
        s = s._replace(level=params.target, z=jnp.float32(0.0), leak=0.5 * params.leak_max)
        sd = jnp.stack([0.4 * params.target / jnp.sqrt(12.0), params.inflow_sigma,
                        params.leak_max / jnp.sqrt(12.0), jnp.float32(cfg.sd_log_outflow)])
        return TankTwinState(s, jnp.float32(0.0)), jnp.diag(sd**2)

    return TwinModel(init, step, vec, set_, lambda x, params: x.env.level[None], 3, 1, FIELDS, report,
                     mean_prior=mean_prior)


def tank_records(env: TankTwin, cfg: TankTwinConfig = TankTwinConfig()):
    """Gauge records from the public observation. The gauge holds its last value between reports, so a
    reading is new exactly when its age equals the reporting delay."""
    dt, delay = env.dt_s, env.gauge.delay

    def f(obs, t, params):
        new = (obs["level_valid"] > 0.5) & (jnp.abs(obs["level_age"] - delay * dt) < 0.5 * dt)
        return dense_records(obs["level"], jnp.maximum(params.noise_std, 1e-3) * cfg.r_scale, new, t, delay * dt)
    return f


def tank_estimator(env=None, params=None, method: str = "enkf",
                   config: TankTwinConfig | dict = TankTwinConfig(), **options):
    """``env`` supplies the gauge schedule only; the model is always a fresh ``TankTwin``.
    method: "enkf" (members, analysis, ...), "ekf", or "variational" (window, iterations, solver)."""
    config = TankTwinConfig(**config) if isinstance(config, dict) else config
    g = TankTwin().gauge if env is None else env.unwrapped.gauge
    twin = TankTwin("sensors", period=g.period, delay=g.delay)
    params = twin.default_params() if params is None else params
    model, rec = tank_model(twin, config), tank_records(twin, config)
    if method == "enkf":
        return EnKF(model, params, rec, twin.dt_s, max_lag=g.delay, **{"members": 128, "analysis": "serial", **options})
    if method == "ekf":
        return EKF(model, params, rec, twin.dt_s, max_lag=g.delay, **options)
    if method == "variational":
        act = {"valve": jnp.float32(0.0), "measure": jnp.int32(0)}
        return Variational(model, params, rec, twin.dt_s, action_example=act, **{"window": 15, **options})
    raise ValueError(f"unknown method {method!r}")


def tank_truth(state: TankState, params):
    """The estimated quantities read off the true state; offline scoring only."""
    return jnp.stack([state.level, params.inflow_mean * jnp.exp(state.z), state.leak, params.max_outflow])

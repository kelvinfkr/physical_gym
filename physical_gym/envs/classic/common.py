# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Shared base class of the classic control tasks."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ...core.env import Env


def cast_params(params, dtype):
    """Float leaves to `dtype`, integer leaves to int32."""
    return type(params)(*[jnp.asarray(x, jnp.int32 if isinstance(x, int) else dtype) for x in params])


class ClassicEnv(Env):
    """Fully observed, deterministic dynamics; only `reset` uses its random key.

    role   "plant": the constants of the Gymnasium task. "twin": the same equations with wrong
           parameters (see `MISMATCH`), for algorithms that plan with an imperfect model.
    dtype  float type of state, observation and reward (float64 needs `jax_enable_x64`).
    """

    obs_levels = ("full",)
    obs_level = "full"
    differentiable = True
    MISMATCH: dict = {}
    _names: dict = {}
    _params: dict = {}

    def __init__(self, role: str = "plant", dtype=jnp.float32, obs_level: str = "full"):
        if obs_level != "full":
            raise ValueError(f"{type(self).__name__} is fully observed; it only has obs_level='full'")
        if role not in self._params:
            raise ValueError(f"role must be one of {tuple(self._params)}, got {role!r}")
        self.role, self.dtype, self.name = role, jnp.dtype(dtype), self._names[role]

    def default_params(self):
        return cast_params(self._params[self.role], self.dtype)

    def sample_params(self, key):
        """Instance distribution: a point for the plant, a prior around the nominal values for a twin."""
        return self.default_params()

    def _scaled(self, key, names, spread):
        """Multiply the named parameters by independent U(1 - spread, 1 + spread) factors."""
        p = self.default_params()
        f = jax.random.uniform(key, (len(names),), self.dtype, 1.0 - spread, 1.0 + spread)
        return p._replace(**{n: getattr(p, n) * f[i] for i, n in enumerate(names)})

    def state_from_obs(self, obs, params, t=0):
        """Simulator state that produces `obs` (possible because these tasks are fully observed)."""
        raise NotImplementedError

    def observe(self, state, params, key=None):
        raise NotImplementedError

    def _finish(self, state, reward, terminated, params, costs, violations=None):
        """Common tail of `step`: time limit, observation and the info keys of the contract."""
        truncated = state.t >= params.max_steps
        info = {"truncated": truncated, "terminated": terminated, "converged": jnp.bool_(True),
                "costs": costs, "violations": violations or {}}
        return (state, self.observe(state, params), jnp.asarray(reward, self.dtype),
                terminated | truncated, info)

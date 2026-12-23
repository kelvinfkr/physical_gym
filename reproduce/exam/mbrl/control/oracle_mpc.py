# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Reference planner with access to the plant's true state and parameters.

``oracle_pair`` builds a separate plant that exposes the simulator state.
The planner uses the plant as its model. Future disturbances remain unknown.
This reference is excluded from the ranking.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from physical_gym.core import spaces as S
from physical_gym.core.env import Wrapper
from physical_gym.mbrl.plant import ContinuousAction, Plant
from .grad_mpc import Config as _GradConfig
from .grad_mpc import build as _build_grad
from .loop import make_controller
from .problem import Problem, make_problem, split_state


@dataclass
class Config(_GradConfig):
    delay: int = 0


class TruthView(Wrapper):
    """Observation = every float of (simulator state, instance parameters), exact and undelayed."""

    obs_level = "full"

    def __init__(self, env):
        super().__init__(env)
        k = jax.random.PRNGKey(0)
        p = env.default_params()
        self._shape = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), jax.eval_shape(lambda: (env.reset(k, p)[0], p)))
        self._split = split_state(self._shape)

    def _view(self, s, p):
        return self._split.vec((s, p)).astype(jnp.float32)

    def observation_space(self, params):
        return S.Box(-jnp.inf, jnp.inf, (self._split.size,), unit="mixed")

    def reset(self, key, params):
        s, _ = self.env.reset(key, params)
        return s, self._view(s, params)

    def step(self, state, action, key, params):
        s, _, r, d, info = self.env.step(state, action, key, params)
        return s, self._view(s, params), r, d, info

    def decode(self, obs, k):
        """(state, params); integer leaves are step counters and take the value ``k``, others stay at zero."""
        s, p = self._split.join(obs, self._split.aux(self._shape))
        fill = lambda x: jnp.asarray(k, x.dtype) if x.dtype == jnp.int32 and x.ndim == 0 else x
        return jax.tree.map(fill, s), p


def _plant_env(name: str):
    """The plant's simulator, built from the registry (not taken out of the sealed plant)."""
    import physical_gym as pg
    return pg.make(name)[0].core


def oracle_pair(pair, plant_env=None, sample=None):
    env = plant_env if plant_env is not None else _plant_env(pair.name)
    view = TruthView(env)
    plant = Plant(ContinuousAction(view), sample or getattr(env, "sample_params", None), allow_oracle=True)
    return pair._replace(plant=plant), view


def oracle_problem(pair, view: TruthView, options: dict | None = None) -> Problem:
    """The planning problem with the true model, and the truth in place of the belief."""
    from .battery import CellBelief, _load, planning_state, theta_of
    prob, A = make_problem(pair, options), _load()

    def from_obs(obs, p, k):
        return view.decode(obs, k)[0]

    def start(st, p, key):
        th = theta_of(A, st.cell).at[list(A.THETA).index("T_amb")].add(st.amb)
        b = CellBelief(st.s, th, st.q, jnp.asarray(st.t, jnp.float32) * A.DT / 60.0)
        return planning_state(b, p, key)
    return prob._replace(estimator=None, from_obs=from_obs, start=start, params=prob.params._replace(width=jnp.float32(5e-4)),
                         starts_episode=lambda obs: view.decode(obs, 0)[0].q == 0.0,
                         finished=lambda obs: view.decode(obs, 0)[0].q >= A.Q_TARGET)


def controller(pair, cfg: Config, view: TruthView):
    return make_controller(pair, cfg, _build_grad, oracle_problem(pair, view, cfg.problem_options))

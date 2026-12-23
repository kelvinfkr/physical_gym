# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Returns of whole episodes for the tuning score.

A learner is judged during tuning by the return of completed episodes, never by a mean reward per step:
where episodes end early, "mean step reward times episode length" can rank settings the wrong way
round. Learners that use the plant get their score from the training episodes they have paid for,
recorded here on the device. Learners that never touch the plant play whole episodes in the twin.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.mbrl.plant import Plant, Sealed, VecPlant, VecPlantState, _open
from physical_gym.leaderboard.evaluate import run_episodes
from physical_gym.leaderboard.protocol import PROTOCOL, instance_keys


class _Log(NamedTuple):
    done: jax.Array      # [T, N]
    ret: jax.Array       # [T, N]
    t: jax.Array


class LoggedVecPlant(VecPlant):
    """A ``VecPlant`` that notes when episodes end and what they returned. Same public stream."""

    def __init__(self, plant: Plant, num_envs: int, budget: int):
        super().__init__(plant, num_envs)
        self._rows = int(budget) // self.num_envs + 1

    def reset(self, key):
        st, obs = super().reset(key)
        zeros = lambda dtype: jnp.zeros((self._rows, self.num_envs), dtype)
        return VecPlantState(Sealed((st, _Log(zeros(bool), zeros(jnp.float32), jnp.int32(0)))), st.real_steps), obs

    def step(self, state, actions, key):
        st, log = _open(state.inner)
        st, obs, r, d, info = super().step(st, actions, key)
        log = _Log(log.done.at[log.t].set(d), log.ret.at[log.t].set(info["episode_return"]), log.t + 1)
        return VecPlantState(Sealed((st, log)), st.real_steps), obs, r, d, info


def training_curves(final_state) -> list[dict]:
    """One curve per run from the final state of a ``LoggedVecPlant`` (leading axis: runs)."""
    log = jax.device_get(_open(final_state.inner)[1])
    out = []
    for done, ret in zip(log.done, log.ret):
        t, e = np.nonzero(done)
        out.append({"step": ((t + 1) * done.shape[1]).tolist(), "return": ret[t, e].astype(float).tolist(),
                    "episodes": np.ones(len(t)).tolist()})
    return out


def twin_returns(pair, policy, params, runs: int, block: int | None = None) -> tuple[np.ndarray, int]:
    """Mean return of each run over the same whole episodes in the twin, and the twin steps of one run."""
    keys = instance_keys(PROTOCOL["tune_seed"] + 2, PROTOCOL["twin_score_episodes"])
    twin = Plant(pair.twin, pair.twin_sample, allow_oracle=True)
    ep = run_episodes(twin, policy, params, keys, int(pair.episode_steps), pair.violations, range(runs), block)
    return ep["return"].mean(1), len(keys) * int(pair.episode_steps)

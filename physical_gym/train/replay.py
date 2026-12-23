# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Replay of N environments on the device that stores every observation once.

The usual layout keeps ``obs`` and ``next_obs`` of every transition, although one is the other shifted by a step. Here the
observations form one ring of ``rows + 1`` time steps and the next observation is read from the following
row. Only where an episode was cut off by its time limit does the last observation differ from the first one of the next
episode while its value is still needed for bootstrapping; those are kept in a small ring of their own. After a true
termination the value of the next state is multiplied by zero, so ``next_obs`` is then any finite observation.

Writes are slices of one row (in place inside ``lax.scan``), nothing leaves the device.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp


class Replay(NamedTuple):
    """Replay of parallel environments that stores every observation once."""
    obs: jax.Array         # [rows + 1, N, D]
    action: jax.Array      # [rows, N, ...]
    reward: jax.Array      # [rows, N]
    terminal: jax.Array    # [rows, N]
    cut: jax.Array         # [rows, N] int32: 1 + number of the entry in ``last``, 0 = the episode went on or terminated
    last: jax.Array        # [L, D]
    n_last: jax.Array      # entries written so far
    t: jax.Array           # time steps written so far
    live: jax.Array        # time limits in the ring now
    peak: jax.Array        # the most there have been at once


def replay_init(first_obs, action, rows: int, last_rows: int | None = None, dtype=None) -> Replay:
    """``first_obs`` [N, D]: the observations after the reset; ``action`` [N, ...] gives shape and type. ``last_rows``: time
    limits remembered at once (default: one per 8 transitions, enough for episodes of 9 decisions or more; at least 1024, at most
    one per transition). It decides only where they are kept: as long as ``replay_lost`` is 0, the same transitions come out.
    ``dtype``: storage type of the observations, e.g. ``jnp.float16`` for half the memory at about three digits."""
    n, d = first_obs.shape
    dtype = first_obs.dtype if dtype is None else dtype
    if last_rows is None:
        last_rows = min(rows * n, max(1024, rows * n // 8))
    obs = jnp.zeros((rows + 1, n, d), dtype).at[0].set(first_obs.astype(dtype))
    return Replay(obs, jnp.zeros((rows,) + action.shape, action.dtype), jnp.zeros((rows, n)), jnp.zeros((rows, n)),
                  jnp.zeros((rows, n), jnp.int32), jnp.zeros((last_rows, d), dtype), *(jnp.int32(0),) * 4)


def replay_add(b: Replay, action, reward, terminal, truncated, last_obs, next_obs) -> Replay:
    """One time step of all N environments. ``last_obs``: the true observation after the step, ``next_obs``: the one the next
    action is chosen from (the first of a new episode where one has ended)."""
    rows = b.action.shape[0]
    at = b.t % rows
    put = lambda x, v, i: jax.lax.dynamic_update_index_in_dim(x, v.astype(x.dtype), i, 0)
    truncated = jnp.asarray(truncated, bool)
    number = b.n_last + jnp.cumsum(truncated.astype(jnp.int32))                 # 1 + entry, for the rows that are cut
    L = b.last.shape[0]
    live = b.live + jnp.sum(truncated.astype(jnp.int32)) - jnp.sum((b.cut[at] > 0).astype(jnp.int32))
    last = b.last.at[jnp.where(truncated, (number - 1) % L, L)].set(last_obs.astype(b.last.dtype), mode="drop")
    return Replay(put(b.obs, next_obs, (b.t + 1) % (rows + 1)), put(b.action, action, at), put(b.reward, reward, at),
                  put(b.terminal, terminal, at), put(b.cut, jnp.where(truncated, number, 0), at), last, number[-1], b.t + 1,
                  live, jnp.maximum(live, b.peak))


def replay_get(b: Replay, idx) -> tuple:
    """(obs, action, reward, next_obs, terminal) of the transitions ``idx`` in ``[0, number of stored transitions)``, numbered as in a ring of
    ``rows * N`` transitions that is filled in the order time, environment."""
    t, row, e = _when(b, idx)
    return _obs(b, t, e), b.action[row, e], b.reward[row, e], _next_obs(b, t, e), b.terminal[row, e]


def replay_get_n(b: Replay, idx, n_max: int, n_step, gamma) -> tuple:
    """Several rewards before the bootstrap: (obs, action, discounted reward sum, observation to bootstrap from, terminal there,
    discount there). The sum stops after ``n_step <= n_max`` rewards (``n_step`` may be a tracer), at the end of the
    episode, by a true end or by the clock, or at the newest transition, whichever comes first. The rewards are those of the
    behaviour policy, without a correction (as in Hessel et al., arXiv:1710.02298).
    SAC adds the entropy of the actions in between with ``replay_path``."""
    rows = b.reward.shape[0]
    t, row, e = _when(b, idx)
    j, at, use = _span(b, t, e, n_max, n_step)
    count = jnp.sum(use, -1)
    final = t + count - 1
    return (_obs(b, t, e), b.action[row, e], jnp.sum(use * gamma**j * b.reward[at, e[..., None]], -1), _next_obs(b, final, e),
            b.terminal[final % rows, e], gamma**count)


def replay_path(b: Replay, idx, n_max: int, n_step, gamma) -> tuple:
    """The states between the first action and the bootstrap of ``replay_get_n``: (observations ``[..., n_max - 1, D]``, their
    discounts ``[..., n_max - 1]``, zero for steps that are not part of the sum)."""
    t, _, e = _when(b, idx)
    j, _, use = _span(b, t, e, n_max, n_step)
    return _obs(b, t[..., None] + j[1:], e[..., None]), jnp.where(use[..., 1:], gamma ** j[1:], 0.0)


def _span(b: Replay, t, e, n_max: int, n_step):
    """(steps ``j``, their rows, whether reward ``j`` belongs to the sum that starts at ``t``)."""
    j = jnp.arange(n_max)
    at = (t[..., None] + j) % b.reward.shape[0]
    ends = ((b.terminal[at, e[..., None]] > 0) | (b.cut[at, e[..., None]] > 0)).astype(jnp.int32)
    before = jnp.cumsum(ends, -1) - ends               # ends strictly before step j
    return j, at, (j < n_step) & (j <= (b.t - 1 - t)[..., None]) & (before == 0)


def _when(b: Replay, idx):
    """(time step, row, environment) of the transitions ``idx``."""
    rows, n = b.reward.shape
    row, e = idx // n, idx % n
    return b.t - 1 - (b.t - 1 - row) % rows, row, e


def _obs(b: Replay, t, e):
    return b.obs[t % b.obs.shape[0], e].astype(jnp.float32)


def _next_obs(b: Replay, t, e):
    cut = b.cut[t % b.cut.shape[0], e]
    return jnp.where((cut > 0)[..., None], b.last[(cut - 1) % b.last.shape[0]].astype(jnp.float32), _obs(b, t + 1, e))


def replay_lost(b: Replay):
    """Time limits whose last observation was overwritten while they could still be drawn, the most at any moment of the run; must be 0."""
    return jnp.maximum(0, b.peak - b.last.shape[0])


def check_replay(lost) -> None:
    """Raise if the last observation of an episode cut by the time limit was lost."""
    if int(jnp.max(lost)):
        raise RuntimeError(f"{int(jnp.max(lost))} time limits in the replay lost their last observation: raise last_rows in replay_init")

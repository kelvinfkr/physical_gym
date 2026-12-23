# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Wrappers with the names and semantics of Gymnasium's, as pure functions of an explicit state.

They work around one environment and around a `VecEnv` alike. Recommended order, inside to outside:

    env -> TimeLimit / RescaleAction / FlattenObservation -> VecEnv -> Autoreset
        -> RecordEpisodeStatistics -> NormalizeObservation -> NormalizeReward

Wrappers whose memory must survive an episode end (statistics, normalisation) go outside `Autoreset`;
those that must start afresh with the episode (`TimeLimit`) go inside. The wrong order raises.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ..core import spaces as S
from ..core.env import tree_where
from .functional import FunctionalEnv, Wrapper, split_key


def _layers(env):
    while isinstance(env, Wrapper):
        yield env
        env = env.env


# ---- episode boundaries -------------------------------------------------------------------------
class TimeLimitState(NamedTuple):
    """State of `TimeLimit`."""
    env_state: Any
    elapsed_steps: jax.Array


class TimeLimit(Wrapper):
    """truncated = True once `max_episode_steps` steps were taken (or-ed with the inner flag)."""

    def __init__(self, env: FunctionalEnv, max_episode_steps: int):
        if env.autoreset_mode is not None:
            raise ValueError("TimeLimit must be placed inside Autoreset")
        super().__init__(env)
        self.max_episode_steps = int(max_episode_steps)

    def reset(self, key, params=None):
        obs, s = self.env.reset(key, params)
        return obs, TimeLimitState(s, jnp.zeros(self.batch_shape, jnp.int32))

    def step(self, key, state, action, params=None):
        obs, s, r, term, trunc, info = self.env.step(key, state.env_state, action, params)
        n = state.elapsed_steps + 1
        return obs, TimeLimitState(s, n), r, term, trunc | (n >= self.max_episode_steps), info


class AutoresetState(NamedTuple):
    """State of `Autoreset`."""
    env_state: Any
    needs_reset: jax.Array  # "next_step" mode: the previous step ended an episode


class Autoreset(Wrapper):
    """Restart finished episodes automatically.

    mode="same_step" (Gymnasium's AutoresetMode.SAME_STEP). In the step that ends an episode,
        `reward`, `terminated`, `truncated` and `info` describe the finished episode;
        `obs` is already the FIRST observation of the new one;
        `info["final_obs"]` is the LAST observation of the finished one.
      `info["final_obs"]` is the true successor observation at EVERY step (it equals `obs` when no
      episode ended), so a one-step target never needs a case distinction:

          target = reward + gamma * (1 - terminated) * V(info["final_obs"])

      Bootstrapping from the returned `obs` instead would use the start of an unrelated episode
      whenever an episode is truncated. `info["_final_obs"]` marks where an episode ended.

    mode="next_step" (Gymnasium's AutoresetMode.NEXT_STEP). The step that ends an episode returns its
      last observation; the FOLLOWING step ignores the action, resets, and returns the first
      observation with reward 0 and both flags False (its other info entries are zero). Learners must
      leave that transition out; `state.needs_reset`, read before the step, marks it.

    Around a VecEnv the resets run under one `lax.cond`, so steps without episode ends skip them.
    """

    def __init__(self, env: FunctionalEnv, mode: str = "same_step"):
        if mode not in ("same_step", "next_step"):
            raise ValueError(f"mode must be 'same_step' or 'next_step', got {mode!r}")
        if env.autoreset_mode is not None:
            raise ValueError("the environment already resets automatically")
        for w in _layers(env):
            if isinstance(w, (RecordEpisodeStatistics, NormalizeObservation, NormalizeReward)):
                raise ValueError(f"{type(w).__name__} must be placed outside Autoreset, "
                                 "otherwise its statistics restart with every episode")
        super().__init__(env)
        self._mode = mode

    autoreset_mode = property(lambda self: self._mode)

    def reset(self, key, params=None):
        obs, s = self.env.reset(key, params)
        return obs, AutoresetState(s, jnp.zeros(self.batch_shape, bool))

    def step(self, key, state, action, params=None):
        k_step, k_reset = split_key(key)
        o1, s1, r, term, trunc, info = self.env.step(k_step, state.env_state, action, params)
        done = term | trunc
        start = done if self._mode == "same_step" else state.needs_reset
        o0, s0 = jax.lax.cond(jnp.any(start), lambda: self.env.reset(k_reset, params), lambda: (o1, s1))
        obs, s = tree_where(start, o0, o1), tree_where(start, s0, s1)
        if self._mode == "same_step":
            info = dict(info, final_obs=o1, _final_obs=done)
            return obs, AutoresetState(s, jnp.zeros_like(done)), r, term, trunc, info
        r, info = tree_where(start, jax.tree.map(jnp.zeros_like, (r, info)), (r, info))
        term, trunc = term & ~start, trunc & ~start
        return obs, AutoresetState(s, term | trunc), r, term, trunc, info


class EpisodeStatisticsState(NamedTuple):
    """State of `RecordEpisodeStatistics`."""
    env_state: Any
    episode_return: jax.Array
    episode_length: jax.Array
    prev_done: jax.Array


class RecordEpisodeStatistics(Wrapper):
    """info["episode"] = {"r": return, "l": length} of the episode that ended in this step, zero
    elsewhere; info["_episode"] marks where an episode ended. The reset step of "next_step" mode is not
    counted. There is no wall-clock entry "t": a pure function cannot read the clock."""

    def reset(self, key, params=None):
        obs, s = self.env.reset(key, params)
        b = self.batch_shape
        return obs, EpisodeStatisticsState(s, jnp.zeros(b, jnp.float32), jnp.zeros(b, jnp.int32), jnp.zeros(b, bool))

    def step(self, key, state, action, params=None):
        obs, s, r, term, trunc, info = self.env.step(key, state.env_state, action, params)
        done = term | trunc
        count = ~state.prev_done if self.autoreset_mode == "next_step" else jnp.ones_like(done)
        ret = jnp.where(state.prev_done, 0.0, state.episode_return) + jnp.where(count, r, 0.0).astype(jnp.float32)
        length = jnp.where(state.prev_done, 0, state.episode_length) + count.astype(jnp.int32)
        info = dict(info, episode={"r": jnp.where(done, ret, 0.0), "l": jnp.where(done, length, 0)}, _episode=done)
        return obs, EpisodeStatisticsState(s, ret, length, done), r, term, trunc, info


# ---- normalisation ------------------------------------------------------------------------------
class RunningMeanStd(NamedTuple):
    """Running mean and variance (parallel-variance update, initial count 1e-4 as in Gymnasium)."""
    mean: jax.Array
    var: jax.Array
    count: jax.Array

    @staticmethod
    def create(shape=(), dtype=jnp.float32):
        return RunningMeanStd(jnp.zeros(shape, dtype), jnp.ones(shape, dtype), jnp.asarray(1e-4, dtype))

    def update(self, x, weight=None):
        """Fold in a batch `x` [n, ...]; `weight` [n] of 0 / 1 leaves rows out."""
        x = jnp.asarray(x, self.mean.dtype)
        w = jnp.ones(x.shape[0], x.dtype) if weight is None else jnp.asarray(weight, x.dtype)
        n = jnp.sum(w)
        wx = w.reshape((-1,) + (1,) * (x.ndim - 1))
        safe = jnp.maximum(n, 1.0)
        m = jnp.sum(wx * x, 0) / safe
        v = jnp.sum(wx * jnp.square(x - m), 0) / safe
        delta, tot = m - self.mean, self.count + n
        var = (self.var * self.count + v * n) / tot + jnp.square(delta) * (self.count / tot) * (n / tot)
        return RunningMeanStd(self.mean + delta * n / tot, var, tot)


class NormalizeObservationState(NamedTuple):
    """State of `NormalizeObservation`."""
    env_state: Any
    rms: RunningMeanStd


class NormalizeObservation(Wrapper):
    """(obs - mean) / sqrt(var + epsilon) with running statistics over all observations returned so far,
    pooled over the batch when it wraps a VecEnv. `info["final_obs"]` is normalised with the same
    statistics (Gymnasium refuses this wrapper in same-step mode instead). Needs a Box observation;
    use `FlattenObservation` first for dictionaries.

    For evaluation build it with `update=False` and pass the training statistics to `reset`:
    `env.reset(key, params, rms=train_state.rms)`."""

    def __init__(self, env: FunctionalEnv, epsilon: float = 1e-8, update: bool = True):
        super().__init__(env)
        self.epsilon, self.update = float(epsilon), bool(update)

    def _space(self, sp):
        if not isinstance(sp, S.Box):
            raise TypeError("NormalizeObservation needs a Box observation space; apply FlattenObservation first")
        return S.Box(-jnp.inf, jnp.inf, sp.shape, jnp.float32, names=sp.names, description=sp.description)

    def single_observation_space(self, params=None):
        return self._space(self.env.single_observation_space(params))

    def observation_space(self, params=None):
        return self._space(self.env.observation_space(params))

    def _update(self, rms, obs):
        if not self.update:
            return rms
        return rms.update(obs if self.num_envs is not None else obs[None])

    def normalize(self, obs, rms):
        return ((obs - rms.mean) / jnp.sqrt(rms.var + self.epsilon)).astype(jnp.float32)

    def reset(self, key, params=None, rms: RunningMeanStd | None = None):
        obs, s = self.env.reset(key, params)
        if rms is None:
            rms = RunningMeanStd.create(self._space(self.env.single_observation_space(params)).shape)
        rms = self._update(rms, obs)
        return self.normalize(obs, rms), NormalizeObservationState(s, rms)

    def step(self, key, state, action, params=None):
        obs, s, r, term, trunc, info = self.env.step(key, state.env_state, action, params)
        rms = self._update(state.rms, obs)
        if "final_obs" in info:
            info = dict(info, final_obs=self.normalize(info["final_obs"], rms))
        return self.normalize(obs, rms), NormalizeObservationState(s, rms), r, term, trunc, info


class NormalizeRewardState(NamedTuple):
    """State of `NormalizeReward`."""
    env_state: Any
    rms: RunningMeanStd
    accumulated_reward: jax.Array
    prev_done: jax.Array


class NormalizeReward(Wrapper):
    """reward / sqrt(var + epsilon), var being the running variance of a discounted sum of rewards.

    By default the sum is Gymnasium's, number for number: a termination drops the sum built so far before the
    terminal reward is added, and with next-step autoreset the sum is carried into the next episode. Neither is
    the discounted return of an episode. ``episodic=True`` keeps the terminal step in the sum and starts every
    episode from zero, in both autoreset modes."""

    def __init__(self, env: FunctionalEnv, gamma: float = 0.99, epsilon: float = 1e-8, update: bool = True,
                 episodic: bool = False):
        super().__init__(env)
        self.gamma, self.epsilon, self.update = float(gamma), float(epsilon), bool(update)
        self.episodic = bool(episodic)

    def reset(self, key, params=None, rms: RunningMeanStd | None = None):
        obs, s = self.env.reset(key, params)
        b = self.batch_shape
        rms = RunningMeanStd.create() if rms is None else rms
        return obs, NormalizeRewardState(s, rms, jnp.zeros(b, jnp.float32), jnp.zeros(b, bool))

    def step(self, key, state, action, params=None):
        obs, s, r, term, trunc, info = self.env.step(key, state.env_state, action, params)
        same = self.autoreset_mode == "same_step"
        active = jnp.ones_like(term) if same else ~state.prev_done
        acc = state.accumulated_reward
        if self.episodic:
            acc = jnp.where(active, acc * self.gamma + r, 0.0).astype(jnp.float32)
        else:
            acc = jnp.where(active, acc * self.gamma * (1.0 - term) + r, acc).astype(jnp.float32)
        rms = state.rms
        if self.update:
            rms = rms.update(jnp.atleast_1d(acc), jnp.atleast_1d(active))
        done = term | trunc
        r = (r / jnp.sqrt(rms.var + self.epsilon)).astype(jnp.float32)
        if same or self.episodic:
            acc = jnp.where(done, 0.0, acc)
        return obs, NormalizeRewardState(s, rms, acc, done), r, term, trunc, info


# ---- observations and actions ---------------------------------------------------------------------
class FlattenObservation(Wrapper):
    """Concatenate all observation leaves into one float32 vector (dictionary order)."""

    def _flat(self, obs, params):
        return S.flatten(self.env.single_observation_space(params), obs)

    def _space(self, single):
        lo, hi, names = [], [], []

        def walk(sp, name):
            if isinstance(sp, S.Dict):
                for k, v in sp.spaces.items():
                    walk(v, f"{name}.{k}" if name else k)
            elif isinstance(sp, S.Tuple):
                for i, v in enumerate(sp.spaces):
                    walk(v, f"{name}.{i}" if name else str(i))
            else:
                n = S.flat_dim(sp)
                if isinstance(sp, S.Box):
                    b = (0.0, 1.0) if jnp.issubdtype(sp.dtype, jnp.bool_) else (sp.low, sp.high)
                elif isinstance(sp, S.Discrete):
                    b = (sp.start, sp.start + sp.n - 1)
                else:
                    b = (0, sp.nvec - 1)
                for out, x in zip((lo, hi), b):
                    out.append(jnp.broadcast_to(jnp.asarray(x, jnp.float32), sp.shape).reshape(-1))
                names.extend([name] if n == 1 else [f"{name}[{i}]" for i in range(n)])

        walk(single, "")
        lo, hi = jnp.concatenate(lo), jnp.concatenate(hi)
        return S.Box(lo, hi, lo.shape, jnp.float32, names=names)

    def single_observation_space(self, params=None):
        return self._space(self.env.single_observation_space(params))

    def observation_space(self, params=None):
        from .functional import batch_space
        sp = self.single_observation_space(params)
        return sp if self.num_envs is None else batch_space(sp, self.num_envs)

    def reset(self, key, params=None):
        obs, s = self.env.reset(key, params)
        return self._flat(obs, params), s

    def step(self, key, state, action, params=None):
        obs, s, r, term, trunc, info = self.env.step(key, state, action, params)
        if "final_obs" in info:
            info = dict(info, final_obs=self._flat(info["final_obs"], params))
        return self._flat(obs, params), s, r, term, trunc, info


class ClipAction(Wrapper):
    """Clip a Box action to its bounds; the advertised action space becomes unbounded."""

    def _box(self, params):
        sp = self.env.single_action_space(params)
        if not isinstance(sp, S.Box):
            raise TypeError(f"{type(self).__name__} needs a Box action space, got {sp!r}")
        return sp

    def _outer(self, params):
        sp = self._box(params)
        return S.Box(-jnp.inf, jnp.inf, sp.shape, sp.dtype, names=sp.names)

    def _bounds(self, params):
        if any(getattr(layer, "batched_params", False) for layer in _layers(self.env)):
            return self.env.action_space(params)
        return self._box(params)

    def _inner_action(self, action, params):
        sp = self._bounds(params)
        return jnp.clip(action, sp.low, sp.high)

    def single_action_space(self, params=None):
        return self._outer(params)

    def action_space(self, params=None):
        from .functional import batch_space
        return self._outer(params) if self.num_envs is None else batch_space(self._outer(params), self.num_envs)

    def sample_action(self, key, params=None):
        sp = self._outer(params)
        if self.num_envs is None:
            return sp.sample(key)
        from .functional import key_is_batched
        return jax.vmap(sp.sample)(key if key_is_batched(key) else jax.random.split(key, self.num_envs))

    def step(self, key, state, action, params=None):
        return self.env.step(key, state, self._inner_action(action, params), params)


class RescaleAction(ClipAction):
    """Affine map from [min_action, max_action] (default [-1, 1]) to the bounds of the Box action."""

    def __init__(self, env: FunctionalEnv, min_action: float = -1.0, max_action: float = 1.0):
        super().__init__(env)
        self.min_action, self.max_action = min_action, max_action

    def _outer(self, params):
        sp = self._box(params)
        return S.Box(self.min_action, self.max_action, sp.shape, sp.dtype, unit="1", names=sp.names)

    def _inner_action(self, action, params):
        sp = self._bounds(params)
        x = (jnp.asarray(action, sp.dtype) - self.min_action) / (self.max_action - self.min_action)
        return jnp.clip(sp.low + x * (jnp.asarray(sp.high) - sp.low), sp.low, sp.high)

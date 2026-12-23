# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Wrappers: AutoReset, EpisodeStats, History, WithPrivileged, VecEnv.

Typical stack:  VecEnv(EpisodeStats(AutoReset(env)), num_envs)
Each wrapper has a per-env `step` and a batch-level `step_batch`; the latter calls the inner env's
`step_batch` when it has one, so a scenario's batched solver survives wrapping.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from . import spaces as S
from .fast import run_if
from .env import Env, Wrapper, batch_reset, batch_step, flatten_tree, tile_params, tree_where


# ---------------------------------------------------------------------------------------------
class AutoResetState(NamedTuple):
    """State of `AutoReset`."""
    env_state: Any
    ep_return: jax.Array
    ep_length: jax.Array


def costly_reset(env) -> bool:
    """The environment says (class attribute ``costly_reset = True``) that its reset is worth skipping when nobody needs it."""
    while env is not None:
        said = getattr(env, "costly_reset", None)
        if said is not None:
            return bool(said)
        env = getattr(env, "env", None)                # the environment inside a wrapper; a sealed plant answers for itself
    return False


class _StateWrapper(Wrapper):
    def observe(self, state, params, key):
        return self.env.observe(state.env_state, params, key)


class AutoReset(_StateWrapper):
    """On done, replace state and obs by a fresh reset (key split from the step key).

    Two distinct observations where done:
      returned obs          FIRST observation of the NEW episode (what the policy acts on next);
      info["terminal_obs"]  LAST observation of the FINISHED episode (for bootstrapping
                            V(terminal_obs) at truncation); equals the returned obs where not done.
    The returned `done` is the done of the episode that just ended. info also gains:
      episode_return  return of the episode up to and including this step
      episode_length  its length in steps
    (both valid where done). `truncated` from the env passes through unchanged, so
    bootstrapping at time limits can use V(terminal_obs).

    Key convention: step key -> (k_step, k_reset); the reset only matters where done.
    In step_batch, resets are computed under lax.cond(any(done)) at batch level, so batches
    without episode ends pay nothing for them. An outer vmap (several training seeds) turns that cond into
    "always compute"; ``no_grad_reset=True`` keeps the saving there, but then no derivative
    flows through a reset (nor through the parameters it uses). The test costs a read-back in every step, on a GPU about
    as long as the reset of a small environment, so it pays only where a reset is much dearer than a step (``costly_reset``).
    """

    def __init__(self, env, no_grad_reset: bool = False):
        super().__init__(env)
        self._no_grad_reset = bool(no_grad_reset)

    def reset(self, key, params):
        s, obs = self.env.reset(key, params)
        z = jnp.zeros((), jnp.float32)
        return AutoResetState(s, z, jnp.zeros((), jnp.int32)), obs

    def _finish(self, state, s1, o1, r, d, info, s0, o0):
        length = state.ep_length + 1
        if "frozen" in info:      # FreezeDone holds `done` up after the end: those steps are no episode
            d = d & ~info["frozen"]
            length = state.ep_length + (~info["frozen"]).astype(jnp.int32)
        ret = state.ep_return + r.astype(jnp.float32)
        info = dict(info, terminal_obs=o1, episode_return=ret, episode_length=length)
        ns = AutoResetState(tree_where(d, s0, s1), jnp.where(d, 0.0, ret), jnp.where(d, 0, length))
        return ns, tree_where(d, o0, o1), r, d, info

    def step(self, state, action, key, params):
        k_step, k_reset = jax.random.split(key)
        s1, o1, r, d, info = self.env.step(state.env_state, action, k_step, params)
        s0, o0 = jax.lax.cond(d, lambda: self.env.reset(k_reset, params), lambda: (s1, o1))
        return self._finish(state, s1, o1, r, d, info, s0, o0)

    def step_batch(self, states, actions, keys, params, batched_params=False):
        ks = jax.vmap(jax.random.split)(keys)
        k_step, k_reset = ks[:, 0], ks[:, 1]
        s1, o1, r, d, info = batch_step(self.env, states.env_state, actions, k_step, params,
                                        batched_params)
        fresh = lambda: batch_reset(self.env, k_reset, params, batched_params)
        s0, o0 = run_if(jnp.any(d), fresh) if self._no_grad_reset else jax.lax.cond(jnp.any(d), fresh, lambda: (s1, o1))
        return jax.vmap(self._finish)(states, s1, o1, r, d, info, s0, o0)


# ---------------------------------------------------------------------------------------------
class FreezeDoneState(NamedTuple):
    """State of `FreezeDone`."""
    env_state: Any
    obs: Any          # last observation (the terminal one once done)
    done: jax.Array


class FreezeDone(_StateWrapper):
    """Without auto-reset: once an episode is done, further steps are no-ops (state and the
    terminal obs frozen, reward 0, done True, info leaves zeroed with `converged=True` and
    `frozen=True`) until the caller resets. Used by rollout(auto_reset=False) and by
    export_rollout, so a terminated env never drifts or leaks phantom costs/events."""

    def reset(self, key, params):
        s, obs = self.env.reset(key, params)
        return FreezeDoneState(s, obs, jnp.bool_(False)), obs

    @staticmethod
    def _freeze(state, s1, o1, r, d, info):
        was = state.done
        ns = FreezeDoneState(tree_where(was, state.env_state, s1), tree_where(was, state.obs, o1), was | d)
        zeroed = jax.tree.map(lambda x: jnp.where(was, jnp.zeros_like(x), x), info)
        if "converged" in zeroed:
            zeroed["converged"] = jnp.where(was, jnp.bool_(True), info["converged"])
        zeroed["frozen"] = was
        return ns, ns.obs, jnp.where(was, 0.0, r).astype(r.dtype), was | d, zeroed

    def step(self, state, action, key, params):
        s1, o1, r, d, info = self.env.step(state.env_state, action, key, params)
        return self._freeze(state, s1, o1, r, d, info)

    def step_batch(self, states, actions, keys, params, batched_params=False):
        s1, o1, r, d, info = batch_step(self.env, states.env_state, actions, keys, params, batched_params)
        return jax.vmap(self._freeze)(states, s1, o1, r, d, info)


# ---------------------------------------------------------------------------------------------
class EpisodeStatsState(NamedTuple):
    """State of `EpisodeStats`."""
    env_state: Any
    ep_return: jax.Array
    ep_length: jax.Array
    returned_return: jax.Array
    returned_length: jax.Array
    num_episodes: jax.Array


class EpisodeStats(_StateWrapper):
    """Running and last-completed episode return/length (for logging). Put it OUTSIDE AutoReset.
    info gains returned_episode_return, returned_episode_length (of the last finished episode,
    persisting until the next one ends), returned_episode (= done) and num_episodes."""

    def reset(self, key, params):
        s, obs = self.env.reset(key, params)
        f, i = jnp.zeros((), jnp.float32), jnp.zeros((), jnp.int32)
        return EpisodeStatsState(s, f, i, f, i, i), obs

    @staticmethod
    def _update(state, s1, r, d, info):
        length = state.ep_length + 1
        if "frozen" in info:      # FreezeDone holds `done` up after the end: those steps are no episode
            d = d & ~info["frozen"]
            length = state.ep_length + (~info["frozen"]).astype(jnp.int32)
        ret = state.ep_return + r.astype(jnp.float32)
        rr = jnp.where(d, ret, state.returned_return)
        rl = jnp.where(d, length, state.returned_length)
        n = state.num_episodes + d.astype(jnp.int32)
        ns = EpisodeStatsState(s1, jnp.where(d, 0.0, ret), jnp.where(d, 0, length), rr, rl, n)
        info = dict(info, returned_episode_return=rr, returned_episode_length=rl,
                    returned_episode=d, num_episodes=n)
        return ns, info

    def step(self, state, action, key, params):
        s1, o, r, d, info = self.env.step(state.env_state, action, key, params)
        ns, info = self._update(state, s1, r, d, info)
        return ns, o, r, d, info

    def step_batch(self, states, actions, keys, params, batched_params=False):
        s1, o, r, d, info = batch_step(self.env, states.env_state, actions, keys, params, batched_params)
        ns, info = jax.vmap(self._update)(states, s1, r, d, info)
        return ns, o, r, d, info


# ---------------------------------------------------------------------------------------------
class HistoryState(NamedTuple):
    """State of `History`."""
    env_state: Any
    history: Any  # obs pytree with a leading axis of length k (oldest first)


class History(Wrapper):
    """Memoryless alternative to a recurrent policy: obs becomes the last `k` observations stacked
    on a new leading axis (oldest first). After reset the stack is filled with the first obs.
    Use INSIDE AutoReset (History(env) -> AutoReset) so that the stack restarts with episodes."""

    def __init__(self, env: Env, k: int):
        super().__init__(env)
        self.k = int(k)

    def _fill(self, obs):
        return jax.tree.map(lambda x: jnp.broadcast_to(x, (self.k,) + jnp.shape(x)), obs)

    def reset(self, key, params):
        s, obs = self.env.reset(key, params)
        h = self._fill(obs)
        return HistoryState(s, h), h

    @staticmethod
    def _push(h, obs):
        return jax.tree.map(lambda a, x: jnp.concatenate([a[1:], x[None]], 0), h, obs)

    def step(self, state, action, key, params):
        s1, o, r, d, info = self.env.step(state.env_state, action, key, params)
        h = self._push(state.history, o)
        return HistoryState(s1, h), h, r, d, info

    def step_batch(self, states, actions, keys, params, batched_params=False):
        s1, o, r, d, info = batch_step(self.env, states.env_state, actions, keys, params, batched_params)
        h = jax.vmap(self._push)(states.history, o)
        return HistoryState(s1, h), h, r, d, info

    def observation_space(self, params):
        return _stack_space(self.env.observation_space(params), self.k)

    def observe(self, state, params, key):
        return state.history

    def observed_frame(self, obs, params):
        return self.env.observed_frame(jax.tree.map(lambda x: x[-1], obs), params)


def _stack_space(sp: S.Space, k: int) -> S.Space:
    if isinstance(sp, S.Dict):
        return S.Dict({n: _stack_space(s, k) for n, s in sp.spaces.items()}, sp.description)
    if isinstance(sp, S.Tuple):
        return S.Tuple([_stack_space(s, k) for s in sp.spaces])
    if isinstance(sp, S.Box):
        lo = jnp.broadcast_to(jnp.asarray(sp.low), sp.shape)
        hi = jnp.broadcast_to(jnp.asarray(sp.high), sp.shape)
        return S.Box(jnp.broadcast_to(lo, (k,) + sp.shape), jnp.broadcast_to(hi, (k,) + sp.shape),
                     (k,) + sp.shape, sp.dtype, sp.unit, sp.names, sp.description, sp.meta)
    if isinstance(sp, S.Discrete):
        return S.MultiDiscrete([sp.n] * k, sp.dtype)
    if isinstance(sp, S.MultiDiscrete):
        return S.MultiDiscrete(jnp.broadcast_to(sp.nvec, (k,) + sp.shape), sp.dtype)
    raise TypeError(type(sp))


# ---------------------------------------------------------------------------------------------
class WithPrivileged(Wrapper):
    """Adds info["privileged"] = env.privileged(next_state, params) (flattened to a float32 vector
    when flatten=True). Observations are untouched. Apply it INSIDE AutoReset if the privileged
    view must describe the terminal state; outside, it describes the post-reset state where done."""

    def __init__(self, env: Env, flatten: bool = True):
        super().__init__(env)
        self.flatten = flatten

    def _priv(self, state, params):
        p = self.env.privileged(state, params)
        return flatten_tree(p) if self.flatten else p

    def step(self, state, action, key, params):
        s1, o, r, d, info = self.env.step(state, action, key, params)
        return s1, o, r, d, dict(info, privileged=self._priv(s1, params))

    def step_batch(self, states, actions, keys, params, batched_params=False):
        s1, o, r, d, info = batch_step(self.env, states, actions, keys, params, batched_params)
        pa = 0 if batched_params else None
        priv = jax.vmap(self._priv, in_axes=(0, pa))(s1, params)
        return s1, o, r, d, dict(info, privileged=priv)

    def privileged_of(self, state, params):
        """Privileged view of a (wrapped or not) state, e.g. right after reset."""
        from .env import unwrap_state
        return self._priv(unwrap_state(state), params)


# ---------------------------------------------------------------------------------------------
class VecEnv:
    """`num_envs` copies of `env` with one key per env per call.

    reset(key, params) -> (states[N], obs[N]);  step(states, actions[N], key, params) -> [N] each.
    The single `key` is split into N per-env keys inside (env i gets jax.random.split(key, N)[i]),
    so a loop over envs with those keys gives the same result as the batch.
    With batched_params=True the params leaves carry a leading [N] axis (instance randomisation);
    otherwise params are shared. If the (wrapped) env has `step_batch`, it is used instead of
    vmap(step).
    """

    def __init__(self, env: Env, num_envs: int, batched_params: bool = False):
        self.env, self.num_envs, self.batched_params = env, int(num_envs), bool(batched_params)

    def __getattr__(self, name):
        if name == "env":
            raise AttributeError(name)
        return getattr(self.env, name)

    def default_params(self):
        p = self.env.default_params()
        return tile_params(p, self.num_envs) if self.batched_params else p

    def _single(self, params):
        return jax.tree.map(lambda x: x[0], params) if self.batched_params else params

    def observation_space(self, params):
        return self.env.observation_space(self._single(params))

    def action_space(self, params):
        return self.env.action_space(self._single(params))

    def keys(self, key):
        return jax.random.split(key, self.num_envs)

    def reset(self, key, params):
        return batch_reset(self.env, self.keys(key), params, self.batched_params)

    def step(self, states, actions, key, params):
        return batch_step(self.env, states, actions, self.keys(key), params, self.batched_params)

    @property
    def uses_step_batch(self) -> bool:
        return self.env.step_batch is not None

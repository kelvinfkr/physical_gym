# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Adapters to the Gymnasium classes (NumPy in, NumPy out). Needs the optional package `gymnasium`.

    from physical_gym.compat import GymnasiumEnv, GymnasiumVectorEnv, register_gymnasium

    env = GymnasiumEnv("Pendulum-v1")                       # a gymnasium.Env
    envs = GymnasiumVectorEnv("Pendulum-v1", num_envs=1024) # a gymnasium.vector.VectorEnv
    register_gymnasium(); gymnasium.make("physical_gym/Pendulum-v1")

Every step copies observations to the host. For training on the accelerator use the functional
interface (`make`, `make_vec`) instead; `GymnasiumVectorEnv(..., output="jax")` keeps arrays on device.
"""
from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..core import registry
from ..core import spaces as S
from ..core.env import tree_where
from .functional import make, make_vec, split_key

try:
    import gymnasium as gym
    from gymnasium.vector import AutoresetMode
    from gymnasium.vector.utils import batch_space
except ImportError as e:  # pragma: no cover
    raise ImportError("the Gymnasium adapters need the optional package: pip install gymnasium") from e


# ---- spaces and data ------------------------------------------------------------------------------
def to_gymnasium_space(sp: S.Space) -> gym.Space:
    """Convert a `physical_gym.core.spaces` space. Boolean boxes become MultiBinary."""
    if isinstance(sp, S.Dict):
        return gym.spaces.Dict([(k, to_gymnasium_space(v)) for k, v in sp.spaces.items()])
    if isinstance(sp, S.Tuple):
        return gym.spaces.Tuple([to_gymnasium_space(v) for v in sp.spaces])
    dtype = np.dtype(sp.dtype)
    if isinstance(sp, S.Discrete):
        return gym.spaces.Discrete(sp.n, start=sp.start)
    if isinstance(sp, S.MultiDiscrete):
        return gym.spaces.MultiDiscrete(np.asarray(sp.nvec), dtype=dtype)
    if isinstance(sp, S.Box):
        if dtype == np.bool_:
            return gym.spaces.MultiBinary(sp.shape)
        lo, hi = (np.broadcast_to(np.asarray(b), sp.shape) for b in (sp.low, sp.high))
        if dtype.kind in "iu":
            ii = np.iinfo(dtype)
            lo, hi = np.clip(lo, ii.min, ii.max), np.clip(hi, ii.min, ii.max)
        return gym.spaces.Box(lo.astype(dtype), hi.astype(dtype), sp.shape, dtype)
    raise TypeError(f"no Gymnasium equivalent for {sp!r}")


def _obs_to_numpy(space: gym.Space, x):
    """Writable NumPy copy of an observation, laid out as `space` expects."""
    if isinstance(space, gym.spaces.Dict):
        x = x if hasattr(x, "keys") else x._asdict()
        return {k: _obs_to_numpy(s, x[k]) for k, s in space.spaces.items()}
    if isinstance(space, gym.spaces.Tuple):
        return tuple(_obs_to_numpy(s, v) for s, v in zip(space.spaces, x))
    if isinstance(space, gym.spaces.Discrete):
        return np.int64(x)
    return np.array(x, dtype=space.dtype)


def _info_to_numpy(tree):
    """Host copy; scalars become NumPy scalars, NamedTuples become dictionaries."""
    if hasattr(tree, "_asdict"):
        tree = tree._asdict()
    if isinstance(tree, dict):
        return {k: _info_to_numpy(v) for k, v in tree.items()}
    if isinstance(tree, (tuple, list)):
        return type(tree)(_info_to_numpy(v) for v in tree)
    a = np.array(tree)
    return a[()] if a.ndim == 0 else a


def _action_to_jax(sp: S.Space, a, batch=()):
    if isinstance(sp, S.Dict):
        return {k: _action_to_jax(s, a[k], batch) for k, s in sp.spaces.items()}
    if isinstance(sp, S.Tuple):
        return tuple(_action_to_jax(s, v, batch) for s, v in zip(sp.spaces, a))
    if isinstance(sp, (S.Discrete, S.MultiDiscrete)):
        x = np.asarray(a)
        lo, end = (sp.start, sp.start + sp.n) if isinstance(sp, S.Discrete) else (0, sp.nvec)
        if x.shape != batch + sp.shape or x.dtype.kind not in "iu" or np.any(x < lo) or np.any(x >= end):
            raise ValueError(f"action must be a valid integer choice in {sp}")
    return jnp.asarray(a, sp.dtype)


def _seed_key(seed: int):
    return jax.random.PRNGKey(int(seed) % (2 ** 32))


# ---- one environment --------------------------------------------------------------------------------
class GymnasiumEnv(gym.Env):
    """A `gymnasium.Env` around `make(env_id, **kwargs)`.

    Invalid discrete choices raise ValueError.
    `reset(seed=s)` starts from the same state as the functional `env.reset(jax.random.PRNGKey(s))`.
    `reset(options={"params": p})` switches to other parameters from this episode on. The time limit is
    part of the environment, so no `gymnasium.wrappers.TimeLimit` is needed. There is no rendering.
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(self, env_id, params=None, render_mode: str | None = None, **kwargs):
        if render_mode is not None:
            raise ValueError("physical_gym environments have no Gymnasium render modes")
        self.render_mode = None
        self.functional_env, default = make(env_id, **kwargs)
        self.params = default if params is None else params
        env = self.functional_env
        self._core_action_space = env.action_space(self.params)
        self.observation_space = to_gymnasium_space(env.observation_space(self.params))
        self.action_space = to_gymnasium_space(self._core_action_space)
        self._carry = self.state = None

        def step(carry, state, action, params):
            carry, k = split_key(carry)
            return carry, env.step(split_key(k)[0], state, action, params)

        self._reset, self._step = jax.jit(env.reset), jax.jit(step)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options and "params" in options:
            self.params = options["params"]
        if seed is not None:
            key = _seed_key(seed)
            self._carry = jax.random.fold_in(key, 0)
        else:
            if self._carry is None:
                self._carry = _seed_key(self.np_random.integers(2 ** 32))
            self._carry, key = split_key(self._carry)
        obs, self.state = self._reset(key, self.params)
        return _obs_to_numpy(self.observation_space, obs), {}

    def step(self, action):
        if self.state is None:
            raise gym.error.ResetNeeded("call reset() before step()")
        a = _action_to_jax(self._core_action_space, action)
        self._carry, (obs, self.state, r, term, trunc, info) = self._step(self._carry, self.state, a, self.params)
        return (_obs_to_numpy(self.observation_space, obs), float(r), bool(term), bool(trunc),
                _info_to_numpy(info))


# ---- many environments ------------------------------------------------------------------------------
_MODES = {"next_step": AutoresetMode.NEXT_STEP, "same_step": AutoresetMode.SAME_STEP,
          "disabled": AutoresetMode.DISABLED}


class GymnasiumVectorEnv(gym.vector.VectorEnv):
    """A `gymnasium.vector.VectorEnv` whose sub-environments are stepped together on the device.

    Invalid discrete choices raise ValueError.
    `reset(seed=s)` seeds sub-environment i with s + i, like `SyncVectorEnv`; a list of seeds works too.
    `autoreset_mode` is "next_step" (Gymnasium's default), "same_step" or "disabled" (then
    `reset(options={"reset_mask": mask})` restarts the chosen rows).
    `output="jax"` returns device arrays instead of NumPy copies.

    Infos follow Gymnasium: each entry `k` has a mask `_k` of the rows it is valid for. In same-step mode
    `final_obs` and `final_info` are present on steps where an episode ended; `final_obs` is one array
    [num_envs, ...]. Use the rows marked by `_final_obs`. JAX output includes the final fields even when their masks are all false.
    """

    def __init__(self, env_id, num_envs: int, params=None, autoreset_mode="next_step", output: str = "numpy",
                 render_mode: str | None = None, **kwargs):
        if render_mode is not None:
            raise ValueError("physical_gym environments have no Gymnasium render modes")
        if output not in ("numpy", "jax"):
            raise ValueError("output must be 'numpy' or 'jax'")
        name = {v: k for k, v in _MODES.items()}.get(autoreset_mode, autoreset_mode)
        if name not in _MODES:
            raise ValueError(f"autoreset_mode must be one of {tuple(_MODES)}")
        self.metadata = {"render_modes": [], "autoreset_mode": _MODES[name]}
        if output == "jax":
            self.metadata["jax"] = True
        self.mode, self.output, self.num_envs = name, output, int(num_envs)
        self.batched_params = kwargs.get("batched_params", False)
        env, default = make_vec(env_id, num_envs, autoreset_mode=name, **kwargs)
        self.functional_env, self.params = env, default if params is None else params
        self._core_action_space = env.single_action_space(self.params)
        self.single_observation_space = to_gymnasium_space(env.single_observation_space(self.params))
        self.single_action_space = to_gymnasium_space(self._core_action_space)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self._action_bounds()
        self._carry = self.state = self._obs = None

        def step(carry, state, action, params):
            started = state.needs_reset if name == "next_step" else jnp.zeros(num_envs, bool)
            carry, k = split_key(carry)
            if name == "disabled":  # the auto-reset wrapper makes this split otherwise
                k = split_key(k)[0]
            return carry, started, env.step(k, state, action, params)

        self._reset, self._step, self._where = jax.jit(env.reset), jax.jit(step), jax.jit(tree_where)

    def _out(self, obs):
        return obs if self.output == "jax" else _obs_to_numpy(self.observation_space, obs)

    def reset(self, *, seed=None, options: dict | None = None):
        n = self.num_envs
        options = dict(options or {})
        if isinstance(seed, (int, np.integer)):
            super().reset(seed=int(seed))
            seeds = int(seed) + np.arange(n)
        elif seed is not None:
            if len(seed) != n or any(s is None for s in seed):
                raise ValueError(f"a list of seeds needs {n} integers")
            seeds = np.asarray(seed)
        else:
            seeds = None
        params = options.get("params", self.params)
        if seeds is None and self._carry is None:
            carry = self.np_random.integers(2 ** 32, size=n)
            self._carry = jax.vmap(jax.random.PRNGKey)(jnp.asarray(carry, jnp.uint32))
        if seeds is not None:
            keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds % (2 ** 32), jnp.uint32))
            carry = jax.vmap(jax.random.fold_in, (0, None))(keys, 0)
        else:
            carry, keys = split_key(self._carry)
        mask = options.get("reset_mask")
        if mask is not None:
            mask = np.asarray(mask)
            if mask.shape != (n,) or mask.dtype != np.bool_ or not mask.any():
                raise ValueError(f"reset_mask must be a boolean array of shape ({n},) with at least one True")
            if self.state is None:
                raise gym.error.ResetNeeded("reset all sub-environments once before using reset_mask")
            if "params" in options and not mask.all():
                if not self.batched_params:
                    raise ValueError("changing shared params needs a full reset or batched_params=True")
                params = self._where(jnp.asarray(mask), params, self.params)
        obs, state = self._reset(keys, params)
        self.params = params
        if "params" in options:
            self._action_bounds()
        if mask is not None:
            carry, obs, state = self._where(jnp.asarray(mask), (carry, obs, state),
                                            (self._carry, self._obs, self.state))
        self._carry, self._obs, self.state = carry, obs, state
        return self._out(obs), {}

    def _action_bounds(self):
        if self.batched_params and isinstance(self._core_action_space, S.Box):
            self.single_action_space = to_gymnasium_space(self.functional_env.single_action_space(self.params))
            self.action_space = to_gymnasium_space(self.functional_env.action_space(self.params))
        else:
            self.action_space = batch_space(self.single_action_space, self.num_envs)

    def step(self, actions):
        if self.state is None:
            raise gym.error.ResetNeeded("call reset() before step()")
        a = _action_to_jax(self._core_action_space, actions, (self.num_envs,))
        self._carry, started, (obs, self.state, r, term, trunc, info) = self._step(
            self._carry, self.state, a, self.params)
        self._obs = obs
        final_obs, done = info.pop("final_obs", None), info.pop("_final_obs", None)
        if self.output == "jax":
            ended = jnp.zeros_like(started) if done is None else done
            infos = _with_masks(info, ~(started | ended))
            if done is not None:
                infos.update(final_obs=final_obs, _final_obs=done, final_info=_with_masks(info, done), _final_info=done)
            return obs, r, term, trunc, infos
        info, started = _info_to_numpy(info), np.array(started)
        ended = np.zeros(self.num_envs, bool) if done is None else np.array(done)
        infos = _with_masks(info, ~(started | ended))
        if ended.any():
            infos.update(final_obs=_obs_to_numpy(self.observation_space, final_obs), _final_obs=ended.copy(),
                         final_info=_with_masks(_info_to_numpy(info), ended), _final_info=ended.copy())
        return (self._out(obs), np.array(r, np.float64), np.array(term), np.array(trunc), infos)


def _with_masks(info: dict, mask) -> dict:
    out = {}
    for k, v in info.items():
        out[k] = _with_masks(v, mask) if isinstance(v, dict) else v
        out[f"_{k}"] = mask.copy()
    return out


# ---- registration -----------------------------------------------------------------------------------
def register_gymnasium(ids=None, namespace: str = "physical_gym") -> list[str]:
    """Make environments available as `gymnasium.make("<namespace>/<id>")` and `gymnasium.make_vec`.
    `ids` defaults to every registered environment. Returns the new Gymnasium ids."""
    out = []
    for name in ids or registry.registered():
        gid = f"{namespace}/{name}"
        if gid not in gym.registry:
            gym.register(gid, entry_point="physical_gym.compat.gymnasium_adapter:GymnasiumEnv",
                         vector_entry_point="physical_gym.compat.gymnasium_adapter:GymnasiumVectorEnv",
                         kwargs={"env_id": name})
        out.append(gid)
    return out

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The functional Gymnasium-style interface and its vectorised form.

    obs, state = env.reset(key, params)
    obs, state, reward, terminated, truncated, info = env.step(key, state, action, params)

`FunctionalEnv` adapts any `physical_gym.core.Env`. Everything stays a pure JAX function, so
`jax.jit`, `jax.vmap`, `jax.grad` and `jax.lax.scan` apply directly. `params` may be omitted, in which
case the environment's default parameters are used.
"""
from __future__ import annotations

import re
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core import registry
from ..core import spaces as S
from ..core.env import Env, batch_reset, batch_step
from .. import envs as _envs  # noqa: F401  (registers the built-in environments)


# ---- keys -----------------------------------------------------------------------------------
def key_is_batched(key) -> bool:
    """True for an array of keys, False for a single key (raw uint32 or typed)."""
    single = 0 if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else 1
    return key.ndim > single


def split_key(key, num: int = 2):
    """`jax.random.split` returning a tuple; an array of per-environment keys is split row by row."""
    if key_is_batched(key):
        ks = jax.vmap(lambda k: jax.random.split(k, num))(key)
        return tuple(ks[:, i] for i in range(num))
    return tuple(jax.random.split(key, num))


# ---- the interface ----------------------------------------------------------------------------
class FunctionalEnv:
    """Gymnasium-style view of a `physical_gym.core.Env` (available as `.core`).

    `terminated` is the environment's own `info["terminated"]` when it reports one, otherwise
    `done and not truncated`. Both flags are return values and therefore removed from `info`.
    """

    num_envs: int | None = None        # set by VecEnv
    autoreset_mode: str | None = None  # set by Autoreset

    def __init__(self, core_env: Env):
        from ..envs.entry import entry
        self.core, self._entry = core_env, entry(core_env)

    # -- metadata
    @property
    def id(self) -> str:
        return self.core.name

    @property
    def unwrapped(self) -> "FunctionalEnv":
        return self

    @property
    def differentiable(self):
        """True / False if the environment declares it, None if it does not say."""
        return getattr(self.core, "differentiable", None)

    @property
    def default_params(self):
        return self.core.default_params()

    def sample_params(self, key):
        """Draw instance parameters (plant: instance distribution; twin: prior)."""
        fn = getattr(self.core, "sample_params", None)
        if fn is None:
            raise NotImplementedError(f"{self.id} defines no parameter distribution (sample_params)")
        return fn(key)

    def observation_space(self, params=None) -> S.Space:
        return self.core.observation_space(self._p(params))

    def action_space(self, params=None) -> S.Space:
        return self.core.action_space(self._p(params))

    single_observation_space = observation_space
    single_action_space = action_space

    def sample_action(self, key, params=None):
        return self.action_space(params).sample(key)

    def _p(self, params):
        return self.default_params if params is None else params

    # -- dynamics
    @staticmethod
    def _convert(state, obs, reward, done, info):
        info = dict(info)
        truncated = jnp.asarray(info.pop("truncated", jnp.zeros_like(done)), bool)
        terminated = info.pop("terminated", None)
        terminated = done & ~truncated if terminated is None else jnp.asarray(terminated, bool)
        return obs, state, reward, terminated, truncated, info

    def reset(self, key, params=None):
        state, obs = self.core.reset(key, self._p(params))
        return obs, state

    def step(self, key, state, action, params=None):
        return self._convert(*self._entry.step(state, action, key, self._p(params)))

    # -- batched dynamics, used by VecEnv (keeps a scenario's own batched solver when it has one)
    def reset_batch(self, keys, params, batched_params=False):
        state, obs = batch_reset(self.core, keys, params, batched_params)
        return obs, state

    def step_batch(self, keys, states, actions, params, batched_params=False):
        return self._convert(*batch_step(self._entry, states, actions, keys, params, batched_params))

    def __repr__(self):
        return f"<{type(self).__name__} {self.id}>"


class Wrapper(FunctionalEnv):
    """Base wrapper: forwards everything. Wrappers with state keep the inner state in `env_state`."""

    def __init__(self, env: FunctionalEnv):
        self.env = env

    core = property(lambda self: self.env.core)
    num_envs = property(lambda self: self.env.num_envs)
    autoreset_mode = property(lambda self: self.env.autoreset_mode)
    unwrapped = property(lambda self: self.env.unwrapped)
    differentiable = property(lambda self: self.env.differentiable)
    default_params = property(lambda self: self.env.default_params)

    def sample_params(self, key):
        return self.env.sample_params(key)

    def observation_space(self, params=None):
        return self.env.observation_space(params)

    def action_space(self, params=None):
        return self.env.action_space(params)

    def single_observation_space(self, params=None):
        return self.env.single_observation_space(params)

    def single_action_space(self, params=None):
        return self.env.single_action_space(params)

    def sample_action(self, key, params=None):
        return self.env.sample_action(key, params)

    def reset(self, key, params=None):
        return self.env.reset(key, params)

    def step(self, key, state, action, params=None):
        return self.env.step(key, state, action, params)

    def reset_batch(self, keys, params, batched_params=False):
        return jax.vmap(self.reset, in_axes=(0, 0 if batched_params else None))(keys, params)

    def step_batch(self, keys, states, actions, params, batched_params=False):
        return jax.vmap(self.step, in_axes=(0, 0, 0, 0 if batched_params else None))(
            keys, states, actions, params)

    @property
    def batch_shape(self) -> tuple:
        """() for one environment, (num_envs,) outside a VecEnv: wrappers work in both places."""
        return () if self.num_envs is None else (self.num_envs,)

    def __repr__(self):
        return f"<{type(self).__name__}{self.env!r}>"


class RandomizedState(NamedTuple):
    """Environment state together with the parameters drawn for this episode."""
    env_state: Any
    params: Any


class RandomizeParams(Wrapper):
    """Every reset draws fresh instance parameters with `env.sample_params`; they travel in the state.
    The `params` argument is then only used for the spaces."""

    def reset(self, key, params=None):
        k_inst, k_env = jax.random.split(key)
        p = self.env.sample_params(k_inst)
        obs, s = self.env.reset(k_env, p)
        return obs, RandomizedState(s, p)

    def step(self, key, state, action, params=None):
        obs, s, r, term, trunc, info = self.env.step(key, state.env_state, action, state.params)
        return obs, RandomizedState(s, state.params), r, term, trunc, info

    def step_batch(self, keys, states, actions, params, batched_params=False):
        obs, s, r, term, trunc, info = self.env.step_batch(keys, states.env_state, actions, states.params, True)
        return obs, RandomizedState(s, states.params), r, term, trunc, info


class VecEnv(Wrapper):
    """`num_envs` copies stepped together; every returned array gains a leading [num_envs] axis.

    `key` is one key (environment i uses `split(key, num_envs)[i]`) or an array of num_envs keys.
    With `batched_params=True` the leaves of `params` carry a leading [num_envs] axis as well."""

    def __init__(self, env: FunctionalEnv, num_envs: int, batched_params: bool = False):
        if env.num_envs is not None:
            raise ValueError("the environment is already vectorised")
        super().__init__(env)
        self._n, self.batched_params = int(num_envs), bool(batched_params)

    num_envs = property(lambda self: self._n)

    def _single(self, params):
        if params is None or not self.batched_params:
            return params
        return jax.tree.map(lambda x: x[0], params)

    def _params(self, params):
        if params is not None:
            return params
        p = self.env.default_params
        if self.batched_params:
            p = jax.tree.map(lambda x: jnp.broadcast_to(x, (self._n,) + jnp.shape(x)), p)
        return p

    def keys(self, key):
        return key if key_is_batched(key) else jax.random.split(key, self._n)

    def single_observation_space(self, params=None):
        return self.env.observation_space(self._single(params))

    def single_action_space(self, params=None):
        return self.env.action_space(self._single(params))

    def observation_space(self, params=None):
        return batch_space(self.single_observation_space(params), self._n)

    def action_space(self, params=None):
        sp = self.single_action_space(params)
        if self.batched_params and params is not None and isinstance(sp, S.Box):
            def bounds(p):
                box = self.env.action_space(p)
                return tuple(jnp.broadcast_to(b, box.shape) for b in (box.low, box.high))
            lo, hi = jax.vmap(bounds)(params)
            return S.Box(lo, hi, (self._n,) + sp.shape, sp.dtype, sp.unit, sp.names, sp.description, sp.meta)
        return batch_space(sp, self._n)

    def sample_action(self, key, params=None):
        if self.batched_params and params is not None:
            return jax.vmap(self.env.sample_action)(self.keys(key), params)
        return jax.vmap(self.single_action_space(params).sample)(self.keys(key))

    def reset(self, key, params=None):
        return self.env.reset_batch(self.keys(key), self._params(params), self.batched_params)

    def step(self, key, state, action, params=None):
        return self.env.step_batch(self.keys(key), state, action, self._params(params), self.batched_params)


def batch_space(sp: S.Space, n: int) -> S.Space:
    """Space of `n` stacked samples of `sp`."""
    if isinstance(sp, S.Dict):
        return S.Dict({k: batch_space(s, n) for k, s in sp.spaces.items()}, sp.description)
    if isinstance(sp, S.Tuple):
        return S.Tuple([batch_space(s, n) for s in sp.spaces], sp.description)
    if isinstance(sp, S.Box):
        lo, hi = (jnp.broadcast_to(jnp.asarray(b), (n,) + sp.shape) for b in (sp.low, sp.high))
        return S.Box(lo, hi, (n,) + sp.shape, sp.dtype, sp.unit, sp.names, sp.description, sp.meta)
    if isinstance(sp, S.Discrete):
        if sp.start == 0:
            return S.MultiDiscrete(np.full(n, sp.n), sp.dtype)
        return S.Box(sp.start, sp.start + sp.n - 1, (n,), sp.dtype)
    if isinstance(sp, S.MultiDiscrete):
        return S.MultiDiscrete(np.broadcast_to(sp.nvec, (n,) + sp.shape), sp.dtype)
    raise TypeError(f"cannot batch {sp!r}")


# ---- construction -------------------------------------------------------------------------------
def twin_id(id: str) -> str:
    """The twin that the environment declares (class attribute `twin_id`), else 'Name-v0' -> 'Name-twin-v0'
    (unchanged if it already names a twin)."""
    if re.search(r"-twin-v\d+$", id):
        return id
    spec = registry.registered().get(id)
    if spec is not None and (declared := getattr(registry._load(spec), "twin_id", None)):
        return declared
    from ..envs import twin_name
    return twin_name(id)


OBS = ("sensors", "sensors_ideal", "belief", "full")


def _make_core(name: str, obs: str | None, kwargs: dict) -> Env:
    if obs is None:
        return registry.make(name, **kwargs)
    if obs not in OBS:
        raise ValueError(f"obs must be one of {OBS}, got {obs!r}")
    if obs != "belief":
        return registry.make(name, obs_level=obs, **kwargs)
    try:
        from .. import assim
    except ImportError as e:
        raise ImportError("obs='belief' needs the state-reconstruction package physical_gym.assim") from e
    return assim.wrapper.build(name, obs="belief", **kwargs)


def make(id: str | Env, *, role: str = "plant", obs: str | None = None, randomize: bool = False,
         max_episode_steps: int | None = None, **kwargs):
    """Create an environment: returns `(env, params)`.

    Discrete and MultiDiscrete actions use the nearest valid choice. Classic Box actions pass through unchanged.

    id     registered id, or a `physical_gym.core.Env` instance
    role   "plant": the environment itself. "twin": its mechanistic model (`twin_id(id)`): same
           observation and action spaces, deliberately different parameters and / or structure.
    obs    what the agent sees (default: the environment's own default)
           "sensors"  raw instrument readings with their noise, delays and gaps
           "belief"   the readings plus the state reconstructed from them, with its uncertainty
           "full"     the simulator state: reference (sees the true state)
           "belief" accepts the options of `physical_gym.assim.make` (estimator, twin_params, outputs, ...)
    randomize          draw new instance parameters at every reset (`RandomizeParams`)
    max_episode_steps  an additional `TimeLimit`, on top of the limit in the environment's params
    kwargs             passed to the environment's constructor
    """
    from .wrappers import TimeLimit

    if role not in ("plant", "twin"):
        raise ValueError(f"role must be 'plant' or 'twin', got {role!r}")
    if isinstance(id, Env):
        if kwargs or role != "plant" or obs is not None:
            raise ValueError("role, obs and constructor arguments need a registered id, not an instance")
        core_env = id
    else:
        name = twin_id(id) if role == "twin" else id
        known = registry.registered()
        if role == "twin" and name not in known:
            have = sorted(k for k in known if "-twin-v" in k)
            raise KeyError(f"no twin model registered for {id!r} (looked for {name!r}); available: {have}")
        core_env = _make_core(name, obs, kwargs)
    env: FunctionalEnv = FunctionalEnv(core_env)
    params = env.default_params
    if randomize:
        env = RandomizeParams(env)
    if max_episode_steps is not None:
        env = TimeLimit(env, max_episode_steps)
    return env, params


def make_vec(id: str | Env, num_envs: int, *, autoreset_mode: str = "same_step", batched_params: bool = False,
             **kwargs):
    """`num_envs` copies with automatic resets: `(Autoreset(VecEnv(env, num_envs)), params)`.

    autoreset_mode   "same_step" (default), "next_step" or "disabled"; see `Autoreset`
    batched_params   parameters differ between environments; the returned params are tiled
    kwargs           as for `make`
    """
    from .wrappers import Autoreset

    env, params = make(id, **kwargs)
    venv: FunctionalEnv = VecEnv(env, num_envs, batched_params)
    if batched_params:
        params = venv._params(None)
    if autoreset_mode != "disabled":
        venv = Autoreset(venv, autoreset_mode)
    return venv, params

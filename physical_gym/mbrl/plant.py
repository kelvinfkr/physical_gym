# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Plant / twin separation for model-based RL benchmarks.

The *plant* is the system the agent is finally judged on. Every interaction with it is expensive
and is counted. The *twin* is a mechanistic model the agent may use freely; it differs from the
plant in structure and in parameters.

This module provides

* ``ContinuousAction``  -- one flat ``[-1, 1]^d`` action interface shared by every algorithm tier
  (discrete action components are held at a registered default so that all tiers act through the
  same action set);
* ``Plant``             -- an ``Env`` whose state is *sealed*: per-episode instance parameters are
  drawn inside ``reset`` and hidden in the state, ``info`` is cut down to a public whitelist, and
  the privileged view is refused;
* ``VecPlant``          -- N auto-resetting plants with a real-step counter; this is the only
  handle a learning algorithm receives;
* ``ReplayVecPlant``    -- a plant that only replays a recorded public stream. Training against it
  must reproduce training against the real plant bit for bit, which proves that an algorithm
  used nothing but the public stream.

Scoring code (the referee) lives in ``evaluate.py`` and is the only caller of ``Plant.scored_step``.
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core import spaces as S
from ..core.env import Env, Wrapper
from ..core.wrappers import AutoReset, VecEnv, costly_reset

PUBLIC_INFO_KEYS = ("truncated", "costs", "violations")
"""Keys of ``info`` an algorithm may see. ``costs`` and ``violations`` are part of the task
definition (the constraint signal a safe-RL method needs); everything else is privileged."""


class PrivilegedAccessError(AttributeError):
    """Raised when learning code tries to look inside the plant."""


class Sealed:
    """Opaque pytree node. jit / vmap / scan / cond treat it like any pytree, but Python code
    cannot reach its content by attribute access. Only this module opens it."""

    __slots__ = ("_payload_do_not_touch",)

    def __init__(self, payload):
        object.__setattr__(self, "_payload_do_not_touch", payload)

    def __getattr__(self, name):
        raise PrivilegedAccessError(
            f"plant state is sealed: attribute {name!r} is not available to learning code")

    def __setattr__(self, name, value):
        raise PrivilegedAccessError("plant state is sealed")

    def __repr__(self):
        return "<sealed plant state>"


def _open(s: Sealed):
    return object.__getattribute__(s, "_payload_do_not_touch")


jax.tree_util.register_pytree_node(Sealed, lambda s: ((_open(s),), None), lambda _, ch: Sealed(ch[0]))


# ---------------------------------------------------------------------------------------------
class ContinuousAction(Wrapper):
    """Expose the continuous part of an action space as one flat ``Box(-1, 1, (d,))``.

    Bounded ``Box`` leaves are mapped affinely from ``[-1, 1]``. ``Discrete`` / ``MultiDiscrete``
    leaves are held at ``defaults[name]`` (default: the first value). Unbounded boxes are not
    supported. The wrapper keeps the inner state untouched, so it is transparent to twins."""

    def __init__(self, env: Env, defaults: dict | None = None):
        super().__init__(env)
        self._defaults = dict(defaults or {})
        self._plan = None
        self.act_dim = None
        self._build(env.action_space(env.default_params()))

    def _build(self, space):
        off = 0

        def rec(sp, name):
            nonlocal off
            if isinstance(sp, S.Dict):
                return ("dict", {k: rec(v, k) for k, v in sp.spaces.items()})
            if isinstance(sp, S.Tuple):
                return ("tuple", [rec(v, f"{name}.{i}") for i, v in enumerate(sp.spaces)])
            if isinstance(sp, S.Box) and np.issubdtype(np.dtype(sp.dtype), np.floating):
                lo = np.broadcast_to(np.asarray(sp.low, np.float64), sp.shape).astype(np.float32)
                hi = np.broadcast_to(np.asarray(sp.high, np.float64), sp.shape).astype(np.float32)
                if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
                    raise ValueError(f"action leaf {name!r} is unbounded")
                n = int(np.prod(sp.shape, dtype=np.int64))
                node = ("box", off, n, sp.shape, 0.5 * (lo + hi), 0.5 * (hi - lo))
                off += n
                return node
            if isinstance(sp, S.Discrete):
                return ("const", np.asarray(self._defaults.get(name, sp.start), sp.dtype))
            if isinstance(sp, S.MultiDiscrete):
                return ("const", np.asarray(self._defaults.get(name, np.zeros(sp.shape)), sp.dtype))
            raise TypeError(f"unsupported action leaf {name!r}: {sp!r}")

        self._plan = rec(space, "action")
        self.act_dim = off

    def decode(self, u):
        """Flat ``u`` in ``[-1, 1]^d`` -> the env's own action pytree (differentiable)."""
        u = jnp.clip(jnp.asarray(u, jnp.float32), -1.0, 1.0)

        def rec(node):
            kind = node[0]
            if kind == "dict":
                return {k: rec(v) for k, v in node[1].items()}
            if kind == "tuple":
                return tuple(rec(v) for v in node[1])
            if kind == "box":
                _, o, n, shape, mid, half = node
                return jnp.asarray(mid) + jnp.asarray(half) * u[o:o + n].reshape(shape)
            return jnp.asarray(node[1])

        return rec(self._plan)

    def action_space(self, params):
        return S.Box(-1.0, 1.0, (self.act_dim,), unit="1",
                     description="flat continuous action, affine map of the bounded Box leaves")

    def step(self, state, action, key, params):
        return self.env.step(state, self.decode(action), key, params)


# ---------------------------------------------------------------------------------------------
class Plant(Env):
    """The real system. ``params`` passed by the caller is ignored on purpose: instance
    parameters are drawn by ``sample_params(key)`` inside ``reset`` and travel in the sealed state.

    ``obs_level="full"`` environments are refused unless ``allow_oracle=True`` (reference tier
    only, never ranked)."""

    step_batch = None
    log_likelihood = None

    def __init__(self, env: Env, sample_params: Callable | None = None, *, allow_oracle: bool = False):
        if getattr(env, "obs_level", "sensors") == "full" and not allow_oracle:
            raise ValueError("a plant must be observed through its instruments (obs_level != 'full')")
        self._env = env
        self._sample = sample_params or (lambda key: env.default_params())
        self.name = env.name
        self.obs_level = getattr(env, "obs_level", "sensors")
        self.obs_levels = getattr(env, "obs_levels", (self.obs_level,))
        self.dt_s = env.dt_s
        self.act_dim = getattr(env, "act_dim", None)
        self.costly_reset = costly_reset(env)

    # -- public interface -------------------------------------------------------------------
    def default_params(self):
        return ()

    def observation_space(self, params=None):
        return self._env.observation_space(self._env.default_params())

    def action_space(self, params=None):
        return self._env.action_space(self._env.default_params())

    def reset(self, key, params=None):
        k_inst, k_env = jax.random.split(key)
        inst = self._sample(k_inst)
        s, obs = self._env.reset(k_env, inst)
        return Sealed((s, inst)), obs

    def step(self, state, action, key, params=None):
        ns, obs, r, d, info = self._scored(state, action, key)
        return ns, obs, r, d, {k: info[k] for k in PUBLIC_INFO_KEYS if k in info}

    def observe(self, state, params, key):
        raise PrivilegedAccessError("re-observing a sealed plant state is not allowed")

    def privileged(self, state, params):
        raise PrivilegedAccessError("privileged view of the plant is reserved for offline scoring")

    @property
    def unwrapped(self):
        raise PrivilegedAccessError("the plant cannot be unwrapped")

    # -- referee only ------------------------------------------------------------------------
    def _scored(self, state, action, key):
        s, inst = _open(state)
        ns, obs, r, d, info = self._env.step(s, action, key, inst)
        return Sealed((ns, inst)), obs, r, d, info

    def scored_step(self, state, action, key):
        """Full ``info`` (privileged). For ``evaluate.py`` only; learning code must not call it."""
        return self._scored(state, action, key)


class VecPlantState(NamedTuple):
    """State of the parallel plants and the number of steps taken."""
    inner: Any              # sealed
    real_steps: jax.Array   # int32, total plant steps taken through this handle (never resets)


def _public_step(wait, obs, reward, done, info):
    out = obs, reward, done, info
    if wait is None:
        return out
    return jax.tree.map(lambda x: jnp.where(wait.reshape((-1,) + (1,) * (x.ndim - 1)), jnp.zeros_like(x), x), out)


class VecPlant:
    """``num_envs`` auto-resetting plants plus the real-step ledger. Each auto-reset starts a new
    episode on a freshly drawn plant instance.

        state, obs = vp.reset(key)
        state, obs, reward, done, info = vp.step(state, actions, key)

    ``info`` holds the public keys plus ``terminal_obs``, ``episode_return``, ``episode_length``
    (see ``core.wrappers.AutoReset``).

    ``step(..., wait=mask)`` leaves the plants of the mask [N] untouched and does not count them. A learner that
    holds an action uses it for the rest of a hold after an episode end, so that no action reaches into the next
    episode. All outputs for a waiting plant except its state are zero or false."""

    def __init__(self, plant: Plant, num_envs: int):
        self.plant = plant
        self.num_envs = int(num_envs)
        self._venv = VecEnv(AutoReset(plant, no_grad_reset=costly_reset(plant)), self.num_envs)

    def observation_space(self):
        return self.plant.observation_space()

    def action_space(self):
        return self.plant.action_space()

    def reset(self, key):
        s, obs = self._venv.reset(key, ())
        return VecPlantState(Sealed(s), jnp.int32(0)), obs

    def step(self, state: VecPlantState, actions, key, wait=None):
        old = _open(state.inner)
        s, obs, r, d, info = self._venv.step(old, actions, key, ())
        if wait is not None:
            counted = getattr(self.plant, "inner", self.plant)
            if hasattr(counted, "_count_wait"):
                counted._count_wait(wait)
            s = jax.tree.map(lambda a, b: jnp.where(wait.reshape((-1,) + (1,) * (jnp.ndim(b) - 1)), a, b), old, s)
        return (VecPlantState(Sealed(s), state.real_steps + _stepped(self.num_envs, wait)),) + _public_step(wait, obs, r, d, info)


def _stepped(num_envs: int, wait):
    return num_envs if wait is None else num_envs - jnp.sum(wait, dtype=jnp.int32)


# ---------------------------------------------------------------------------------------------
class Recording(NamedTuple):
    """Recorded steps of the plants, time first."""
    obs0: Any     # [N, ...]
    obs: Any      # [T, N, ...]
    reward: Any
    done: Any
    info: Any
    wait: Any = None    # plants that this call left alone; their entries mean nothing


class TapedVecPlant:
    """A ``VecPlant`` that also writes its public stream into a fixed-size tape carried in the
    (sealed) state, so the tape survives ``jit`` / ``scan``. Test helper: run a training once
    against it, read the tape with ``recording(final_state)``, then replay it."""

    def __init__(self, vp: VecPlant, max_steps: int):
        self.vp, self.num_envs, self.max_steps = vp, vp.num_envs, int(max_steps)
        self.observation_space, self.action_space = vp.observation_space, vp.action_space

    def reset(self, key):
        st, obs = self.vp.reset(key)
        k = jax.random.PRNGKey(0)
        proto = jax.eval_shape(lambda: self.vp.step(st, jnp.zeros((self.num_envs, self.vp.plant.act_dim)), k)[1:])
        tape = jax.tree.map(lambda x: jnp.zeros((self.max_steps,) + x.shape, x.dtype), proto + (jnp.zeros(self.num_envs, bool),))
        return VecPlantState(Sealed((st, tape, obs, jnp.int32(0))), jnp.int32(0)), obs

    def step(self, state, actions, key, wait=None):
        st, tape, obs0, t = _open(state.inner)
        out = self.vp.step(st, actions, key) if wait is None else self.vp.step(st, actions, key, wait)
        tape = jax.tree.map(lambda buf, x: buf.at[t].set(x), tape, out[1:] + (jnp.zeros(self.num_envs, bool) if wait is None else wait,))
        return (VecPlantState(Sealed((out[0], tape, obs0, t + 1)), out[0].real_steps),) + out[1:]

    @staticmethod
    def recording(final_state) -> Recording:
        _, tape, obs0, t = _open(final_state.inner)
        n = int(t)
        return Recording(obs0, *jax.tree.map(lambda x: x[:n], tape))


class ReplayVecPlant:
    """Replays a ``Recording`` and ignores the actions it is given. Its state is a step index:
    there is no physical state to read. If a deterministic training run against this object
    equals the run against the true plant, the algorithm provably consumed the public stream only."""

    def __init__(self, rec: Recording, num_envs: int, spaces_from: VecPlant):
        self.rec, self.num_envs = rec, int(num_envs)
        self.observation_space, self.action_space = spaces_from.observation_space, spaces_from.action_space

    def reset(self, key):
        return VecPlantState(Sealed(jnp.int32(0)), jnp.int32(0)), self.rec.obs0

    def step(self, state, actions, key, wait=None):
        t = _open(state.inner)
        pick = lambda x: x[t]
        out = (jax.tree.map(pick, self.rec.obs), self.rec.reward[t], self.rec.done[t],
               jax.tree.map(pick, self.rec.info))
        return (VecPlantState(Sealed(t + 1), state.real_steps + _stepped(self.num_envs, wait)),) + _public_step(wait, *out)

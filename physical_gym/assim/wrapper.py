# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""obs="belief": an environment whose observation contains the reconstructed state.

    env = assim.make("toy-tank-v1", obs="belief")           # registered name, twin estimator attached
    env = BeliefEnv(any_env, estimator)                      # the same thing by hand
    venv = VecEnv(AutoReset(env), 4096)                      # belief restarts with each episode

The wrapped environment is stepped with exactly the key it would get without the wrapper, so an
episode under obs="belief" has the same plant, disturbances and instrument noise as the episode under
obs="sensors" with the same key and actions.
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core import registry
from ..core import spaces as S
from ..core.env import Env, Wrapper, batch_step, tree_where
from ..core.rollout import Policy, as_policy
from .protocol import BeliefEstimator

_FOLD = 0x5EED          # estimator key = fold_in(env key, _FOLD), unless env.estimator_key(key, start) gives another; the env key itself is untouched
OUTPUTS = ("mean", "std", "ensemble")


class BeliefState(NamedTuple):
    """State of an environment that carries an estimator."""
    env_state: Any
    belief: Any
    k: jax.Array             # control steps since the start of the episode


class BeliefEnv(Wrapper):
    """Runs ``estimator`` next to ``env`` and adds its summary to the observation.

    outputs: which parts to expose. "mean" and "std" give ``belief_mean`` / ``belief_std`` (state
    fields) and ``belief_param_mean`` / ``belief_param_std`` (slowly varying parameters);
    "ensemble" adds ``belief_ensemble`` [members, fields]. ``keep_sensors`` keeps the raw readings.
    ``fields``: names of the fields to expose (None: all). The estimator itself always runs in full; a short
    list of the quantities a decision needs is often easier to learn from than the whole state (docs/state_reconstruction.md).
    ``scale``: one positive number per shown field, in the field's unit. Instead of the physical values the observation
    then has ``belief_bounded`` = [tanh(mean / scale), tanh(std / scale)], for learners.
    ``info["assim"]`` carries the estimator's update statistics.
    """

    def __init__(self, env: Env, estimator: BeliefEstimator, outputs=("mean", "std"), keep_sensors: bool = True, fields=None,
                 scale=None):
        super().__init__(env)
        if env.obs_level == "full":
            raise ValueError("the belief must be built from instrument readings, not from obs_level='full'")
        bad = set(outputs) - set(OUTPUTS)
        if bad:
            raise ValueError(f"unknown outputs {sorted(bad)}; choose from {OUTPUTS}")
        self.est, self.outputs, self.keep_sensors = estimator, tuple(outputs), bool(keep_sensors)
        names = [f.name for f in estimator.fields]
        unknown = [] if fields is None else [n for n in fields if n not in names]
        if unknown:
            raise ValueError(f"the estimator has no fields {unknown}; choose from {names}")
        self.shown = tuple(names if fields is None else fields)
        kind = np.array([f.kind == "param" for f in estimator.fields])
        show = np.array([n in self.shown for n in names])
        self._is, self._ip = np.flatnonzero(~kind & show), np.flatnonzero(kind & show)
        self._ie = np.flatnonzero(show)
        self.scale = None
        if scale is not None:
            by_name = dict(zip(self.shown, np.broadcast_to(np.asarray(scale, np.float32), (len(self.shown),))))
            self.scale = np.array([by_name[names[i]] for i in self._ie], np.float32)       # order of the estimator's fields
            if not (np.isfinite(self.scale) & (self.scale > 0)).all():
                raise ValueError("scale must be positive")

    obs_level = property(lambda self: "belief")

    def estimator(self, params=None, **options):
        """The attached estimator (options cannot be changed here; build a new BeliefEnv for that)."""
        return self.est

    # ---- one environment
    def _key(self, key, start: bool = False):
        fn = getattr(self.env, "estimator_key", None)
        return jax.random.fold_in(key, _FOLD) if fn is None else fn(key, start)

    def _context(self, state, params):
        fn = getattr(self.env, "public_context", None)
        return None if fn is None else fn(state, params)

    def reset(self, key, params):
        s, obs = self.env.reset(key, params)
        b, _ = self.est.start(self._key(key, start=True), obs, self._context(s, params))
        return BeliefState(s, b, jnp.int32(0)), self._obs(obs, b)

    def _after(self, state, s1, obs, action, key, info):
        k = state.k + 1
        b, stats = self.est.advance(state.belief, action, obs, k, self._key(key))
        return BeliefState(s1, b, k), self._obs(obs, b), dict(info, assim=stats)

    def step(self, state, action, key, params):
        s1, obs, r, d, info = self.env.step(state.env_state, action, key, params)
        ns, obs, info = self._after(state, s1, obs, action, key, info)
        return ns, obs, r, d, info

    # ---- a batch: keeps the inner environment's own batched solver
    def step_batch(self, states, actions, keys, params, batched_params=False):
        s1, obs, r, d, info = batch_step(self.env, states.env_state, actions, keys, params, batched_params)
        ns, obs, info = jax.vmap(self._after)(states, s1, obs, actions, keys, info)
        return ns, obs, r, d, info

    # ---- observation
    def _obs(self, obs, belief):
        out = {}
        if self.keep_sensors:
            out.update(obs if isinstance(obs, dict) else {"sensors": obs})
        sm = self.est.summary(belief)
        f32 = lambda x: jnp.asarray(x, jnp.float32)
        shown = [w for w in ("mean", "std") if w in self.outputs]
        if self.scale is not None:
            if shown:
                out["belief_bounded"] = jnp.concatenate([jnp.tanh(f32(sm[w])[self._ie] / self.scale) for w in shown])
            shown = []
        for what in shown:
            if len(self._is):
                out[f"belief_{what}"] = f32(sm[what])[self._is]
            if len(self._ip):
                out[f"belief_param_{what}"] = f32(sm[what])[self._ip]
        if "ensemble" in self.outputs:
            out["belief_ensemble"] = f32(sm["ensemble"])[..., self._ie]
        return out

    def observation_space(self, params):
        inner = self.env.observation_space(params)
        sp = {}
        if self.keep_sensors:
            sp.update(inner.spaces if isinstance(inner, S.Dict) else {"sensors": inner})
        fs = self.est.fields

        def box(idx, what):
            sub = [fs[i] for i in idx]
            lo = np.array([f.low for f in sub], np.float32) if what == "mean" else np.zeros(len(sub), np.float32)
            hi = np.array([f.high for f in sub], np.float32) if what == "mean" else np.full(len(sub), np.inf, np.float32)
            return S.Box(lo, hi, (len(sub),), unit=[f.unit for f in sub], names=[f.name for f in sub],
                         meta={"role": f"belief_{what}"})
        shown = [w for w in ("mean", "std") if w in self.outputs]
        if self.scale is not None:
            if shown:
                n = len(self._ie)
                sp["belief_bounded"] = S.Box(
                    np.concatenate([np.full(n, -1.0 if w == "mean" else 0.0, np.float32) for w in shown]),
                    np.ones(n * len(shown), np.float32), (n * len(shown),), unit=["1"] * (n * len(shown)),
                    names=[f"tanh({w} {fs[i].name} / {c:g} {fs[i].unit})" for w in shown for i, c in zip(self._ie, self.scale)],
                    meta={"role": "belief_bounded"})
            shown = []
        for what in shown:
            if len(self._is):
                sp[f"belief_{what}"] = box(self._is, what)
            if len(self._ip):
                sp[f"belief_param_{what}"] = box(self._ip, what)
        if "ensemble" in self.outputs:
            shape = jax.eval_shape(lambda k: self._obs_ensemble(k, params), jax.random.PRNGKey(0)).shape
            sp["belief_ensemble"] = S.Box(-jnp.inf, jnp.inf, shape, unit=[fs[i].unit for i in self._ie],
                                          names=[fs[i].name for i in self._ie], meta={"role": "belief_ensemble"})
        return S.Dict(sp)

    def _obs_ensemble(self, key, params):
        return self.reset(key, params)[1]["belief_ensemble"]

    def observe(self, state, params, key):
        """Read-out of a BeliefState: the instruments again (fresh noise) next to the current belief."""
        return self._obs(self.env.observe(_inner(state), params, key), state.belief)

    # ---- for planners
    def twin_states(self, state: BeliefState, key, n: int):
        """n twin states drawn from the belief (leading axis n). Start model rollouts here, never from
        the plant's state."""
        return self.est.ensemble(state.belief, key, n)


def _inner(state):
    from ..core.env import unwrap_state
    return unwrap_state(state)


# ---- estimator lookup ------------------------------------------------------------------------
_FACTORIES: dict[str, Callable] = {}


def register_estimator(name: str, factory: Callable) -> None:
    """Attach ``factory(env, params=None, **options) -> BeliefEstimator`` to an environment name, for
    environments that do not define ``estimator`` themselves."""
    _FACTORIES[name] = factory


def get_estimator(env: Env, params=None, **options) -> BeliefEstimator:
    """``env.estimator(params, **options)`` if the environment has one, else the registered factory.
    ``params`` are parameters of the TWIN (None: the twin's defaults)."""
    fn = getattr(env, "estimator", None)
    if fn is not None:
        return fn(params, **options)
    if env.name in _FACTORIES:
        return _FACTORIES[env.name](env, params, **options)
    raise NotImplementedError(f"{env.name}: no estimator; define env.estimator(params) or register_estimator")


_VIEWS: dict[str, dict[str, tuple]] = {}


def register_view(name: str, view: str, fields, scale=None, keep_sensors: bool = True) -> None:
    """Name a short list of belief fields: ``make(name, obs=view)`` then shows the readings plus the mean and
    standard deviation of these fields only, bounded by ``scale`` if given (see ``BeliefEnv``), and without the readings if
    ``keep_sensors`` is False. The name holds for the twin of the environment too.
    """
    if view in ("sensors", "belief", "full", "sensors_ideal"):
        raise ValueError(f"{view!r} is an observation level of every environment")
    from ..envs import twin_name
    for n in {name, name if "-twin-" in name else twin_name(name)}:
        _VIEWS.setdefault(n, {})[view] = (tuple(fields), scale, keep_sensors)


def is_view(name: str, obs) -> bool:
    """Whether `obs` names a choice made for `name` with ``register_view``."""
    return obs in _VIEWS.get(name, {})


def make(name: str, obs: str = "sensors", **kwargs) -> Env:
    """The environment `name` with observations `obs` and options as in `build`. Discrete actions use the nearest valid
    choice. The physics tasks of the package also limit Box actions to their bounds."""
    from ..envs.entry import entry
    return entry(build(name, obs, **kwargs))


def build(name: str, obs: str = "sensors", *, estimator: Any = None, twin_params=None, outputs=("mean", "std"),
         keep_sensors: bool = True, estimator_options: dict | None = None, fields=None, scale=None, **kwargs) -> Env:
    """``make(id, obs=...)`` with obs one of
      "sensors"  raw instrument readings
      "belief"   readings plus the reconstructed state, its uncertainty and slowly varying parameters
      "full"     the simulator state: reference (sees the true state), not ranked
    ("sensors_ideal" is passed through), or a view registered with ``register_view``: "belief" reduced to a few
    fields, as ``fields=[names]`` does. Remaining keywords go to the environment."""
    if obs in _VIEWS.get(name, {}):
        obs, (fields, scale, keep_sensors) = "belief", _VIEWS[name][obs]
    if obs != "belief":
        return registry.make(name, obs_level=obs, **kwargs)
    env = registry.make(name, obs_level="sensors", **kwargs)
    if twin_params is not None and (estimator is not None or getattr(env, "fixed_estimator_prior", False)):
        raise ValueError("omit twin_params for this estimator or supply a configured estimator instead")
    native = (estimator, twin_params, outputs, keep_sensors, estimator_options, fields, scale)
    if "belief" in getattr(env, "obs_levels", ()) and native == (None, None, ("mean", "std"), True, None, None, None):
        return registry.make(name, obs_level="belief", **kwargs)        # the environment runs its reconstruction itself
    est = get_estimator(env, twin_params, **(estimator_options or {})) if estimator is None else estimator
    return BeliefEnv(env, est, outputs, keep_sensors, fields, scale)


# ---- the same belief as part of a policy -------------------------------------------------------
class TrackState(NamedTuple):
    """State of an environment that is followed by an estimator without showing it to the policy."""
    belief: Any
    k: jax.Array
    action: Any
    inner: Any


def belief_policy(est: BeliefEstimator, policy, env: Env, params, outputs=("mean", "std"), use_belief: bool = False,
                  fields=None, scale=None) -> Policy:
    """Turn a policy on belief observations into a policy on raw readings: the belief travels in the
    policy's carry, so the environment needs no wrapper and may be sealed (its state unreadable).

    policy acts on the observations of ``BeliefEnv(env, est, outputs, fields=fields, scale=scale)``; with use_belief=True it is
    called as ``apply(pp, carry, (obs, belief), done, key)`` and can start a planner from the belief.
    The filter predicts with the actions as the policy gives them: keep them inside the action space.
    ``env`` and ``params`` are used for the action space only. Environments with a public context need
    ``BeliefEnv`` (a policy has no access to it)."""
    policy = as_policy(policy)
    view = BeliefEnv(env, est, outputs, fields=fields, scale=scale)
    act0 = jax.tree.map(jnp.zeros_like, env.action_space(params).sample(jax.random.PRNGKey(0)))
    def blank():      # structure only; overwritten at the first observation
        sh = jax.eval_shape(lambda k: est.init(k, est.params), jax.random.PRNGKey(0))
        return jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), sh)

    def init_carry(n):
        t = lambda tree: jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), tree)
        return TrackState(t(blank()), jnp.zeros(n, jnp.int32), t(act0), policy.init_carry(n))

    def track(belief, k, action, obs, first, key):
        b0, _ = est.start(key, obs)
        b1, _ = est.advance(belief, action, obs, k + 1, key)
        return tree_where(first, b0, b1), jnp.where(first, 0, k + 1)

    def apply(pp, c, obs, done, key):
        k_est, k_pol = jax.random.split(key)
        keys = jax.random.split(k_est, done.shape[0])
        b, k = jax.vmap(track)(c.belief, c.k, c.action, obs, done, keys)
        o = jax.vmap(view._obs)(obs, b)
        a, inner = policy.apply(pp, c.inner, (o, b) if use_belief else o, done, k_pol)
        return a, TrackState(b, k, a, inner)

    return Policy(apply, init_carry)

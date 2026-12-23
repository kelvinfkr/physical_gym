# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Neural surrogates of an environment (experimental): fit one, train or plan in it, check it.

    sur, fit = pg.fit_surrogate("Pendulum-v1", data="plant", steps=20_000, kind="residual")
    print(pg.check_surrogate("Pendulum-v1", sur))
    policy, log = pg.learn("Pendulum-v1", "sac", model=sur, steps=100_000)
    pg.evaluate("Pendulum-v1", policy, seed=9001)                          # scores come from the plant only

    data   "twin"   transitions of the twin, whose parameters are drawn anew for every episode
           "plant"  transitions of the plant; every step is counted. Used: readings, actions, rewards, ends of episodes and limit flags, the same
                    as a model-free learner sees. The state and the parameters of the plant stay sealed. A policy only ever acts on readings
           None     no data: a network of your own is trained on its equations alone
    kind   "mlp"       the last `history` readings and actions -> next readings, reward, end of the episode, limits
           "residual"  one step of the twin (nominal parameters) plus a learned correction of its readings and reward. The state of the twin
                       is taken from the readings: by `state_from_obs`, or by the estimator of the environment
           Surrogate   a network of your own

A network of your own, for instance one that solves the equations of the simulator (a physics-informed network):

    def step(params, state, action, key): ...            # -> state, readings, reward, terminated[, {"limit": broken}]
    def physics_loss(state, action, next_state): ...     # -> array of residuals, zero where the equations hold
    mine = pg.Surrogate(env, step, init, physics_loss=physics_loss)
    sur, fit = pg.fit_surrogate(env, kind=mine, data=None, collocation=lambda key: (state, action))

`state` is `TwinState(env_state, params)` of the twin unless `reset(params, key) -> (state, readings)` is given; `action` is an action of the
environment. `init` is a pytree of weights or a function key -> weights; only with a function can there be several members.

All members see different minibatches. Every episode in a surrogate runs under one member drawn at random; a planner spreads the particles of
every candidate over the members. See docs/surrogates.md for what we found out about their use.
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .core.env import Env, tree_where
from .core.rollout import Policy, as_policy
from .core.wrappers import AutoReset, FreezeDone, FreezeDoneState, VecEnv
from .device import full_precision
from .mbrl import planners
from .mbrl.common import TwinState, adam_init, adam_update, all_finite, check_nonfinite, keep_if, mlp_apply, mlp_init
from .mbrl.plant import ContinuousAction, Plant, VecPlant
from .mbrl.planners import encode_action, unflatten_obs
from .mbrl.scenarios import Pair, make_pair
from .train.spaces_util import ObsFlattener

__all__ = ["Surrogate", "SurrogateConfig", "check_surrogate", "fit_surrogate"]
PLANNERS, OWN_MODEL = ("cem", "mppi"), ("mbpo", "tdmpc2", "dreamer", "pets")


@dataclass
class SurrogateConfig:
    """Settings of `fit_surrogate`."""
    num_envs: int = 64            # episodes recorded side by side, fewer if `steps` does not give each of them a whole episode
    hold: int = 5                 # policy "random": mean number of steps for which an action is held
    noise: float = 0.3            # added to the actions of every other policy, in units of half the range of an action
    hidden: tuple = (256, 256)
    iterations: int = 10_000      # gradient steps per member
    batch: int = 256
    lr: float = 1e-3              # falls to zero along a half cosine
    unroll: int = 4               # predicted steps in a row that are compared with the data
    holdout: float = 0.1          # share of the recorded sequences kept out of the fit
    grad_clip: float = 1.0


class Window(NamedTuple):
    """The last readings [history, n] and the actions between them [history - 1, d]; before an episode began: the first reading and zeros."""
    obs: jax.Array
    act: jax.Array


class SurrogateState(NamedTuple):
    """State of an episode in a surrogate."""
    inner: Any
    t: jax.Array
    member: jax.Array


class Draw(NamedTuple):
    """What differs between episodes: the member of the ensemble and the parameters of the twin its first state comes from."""
    member: jax.Array
    twin: Any

    @property
    def horizon(self):
        return self.twin.horizon if hasattr(self.twin, "horizon") else self.twin.max_steps


class Data(NamedTuple):
    """Recorded steps, time first: [T, N, ...]. `start` is the time at which the episode of a step began."""
    obs: jax.Array
    act: jax.Array
    reward: jax.Array
    term: jax.Array
    over: jax.Array
    limits: jax.Array
    next_obs: jax.Array
    start: jax.Array
    state: Any = None


class _Task:
    """What a surrogate has to know about its environment."""

    def __init__(self, pair: Pair):
        self.pair, self.twin, self.env = pair, pair.twin, pair.twin.env
        self.space = pair.plant.observation_space()
        self._flat = ObsFlattener(self.space)
        self.n_obs, self.n_act, self.steps, self.gamma = self._flat.dim, pair.twin.act_dim, pair.episode_steps, pair.gamma
        key = jax.random.PRNGKey(0)
        p = pair.twin_sample(key)
        info = jax.eval_shape(lambda: self.twin.step(self.twin.reset(key, p)[0], jnp.zeros(self.n_act), key, p)[4])
        self.limits = tuple(sorted(info.get("violations", {})))

    def flat(self, obs):
        # Policy preprocessing sanitizes NaNs. Data and prediction checks must see them.
        valid = all_finite(obs)
        return jnp.where(valid, self._flat(obs), jnp.nan)

    def unflat(self, x):
        return unflatten_obs(self.space, x)

    def observer(self):
        """(estimator or None, function (its state, parameters) -> twin state and parameters, nominal parameters of the twin)"""
        try:
            est, start = planners._state_source(self.pair, planners.Config())
        except SystemExit:
            raise ValueError(f"the state of the twin of {self.pair.name} cannot be found from the readings: it has neither `state_from_obs` nor "
                             "an estimator. Use kind='mlp', or give your network `encode`") from None
        return est, start, planners.nominal_params(self.pair)


def _push(w: Window, obs, u) -> Window:
    return Window(jnp.concatenate([w.obs[1:], obs[None]]), jnp.concatenate([w.act, u[None]])[1:])


# ---- the three kinds of network ------------------------------------------------------------------
class _Net:
    """Readings and reward from a multilayer perceptron, in the units of the data; predictions stay near the range of the data."""
    from_twin_state = False
    logit = True

    def __init__(self, task: _Task, history: int, hidden, scales=None):
        self.task, self.history, self.hidden, self.scales = task, int(history), tuple(hidden), scales

    @property
    def sizes(self):
        t = self.task
        return t.n_obs * self.history + t.n_act * self.history, t.n_obs + 1 + 1 + len(t.limits) + 1

    def init(self, key):
        return mlp_init(key, (self.sizes[0], *self.hidden, self.sizes[1]), out_scale=0.01)

    def _inputs(self, w: Window, u):
        z = self.scales
        return jnp.concatenate([((w.obs - z["obs_mean"]) / z["obs_std"]).ravel(), w.act.ravel(), u])

    def _outputs(self, y, obs, reward):
        z, n = self.scales, self.task.n_obs
        obs = jnp.clip(obs + y[:n] * z["step_std"] + z["step_mean"], z["obs_min"], z["obs_max"])
        return obs, jnp.clip(reward + y[n] * z["reward_std"] + z["reward_mean"], z["reward_low"], z["reward_high"])

    def reset(self, theta, key, p):
        o = self.task.flat(self.task.twin.reset(key, p)[1])
        return self.build(theta, self.first(o), None), o

    def first(self, o) -> Window:
        return Window(jnp.tile(o, (self.history, 1)), jnp.zeros((self.history - 1, self.task.n_act)))

    def build(self, theta, w: Window, twin_state):
        return w

    def parts(self, theta, w: Window, u, key):
        """Like `step`, but the reward in two parts: if the episode goes on, and if this step ends it."""
        y, z = mlp_apply(theta, self._inputs(w, u)), self.scales
        o, r = self._outputs(y, w.obs[-1], 0.0)
        logits = y[self.task.n_obs + 1:-1] + z["log_odds"]
        return _push(w, o, u), o, (r, jnp.clip(z["end_mean"] + y[-1] * z["end_std"], z["reward_min"], z["reward_max"])), logits[0], logits[1:]

    def step(self, theta, state, u, key):
        """-> state, readings, expected reward, and the end of the episode and the limits as logits"""
        s, o, (r, r_end), term, limits = self.parts(theta, state, u, key)
        return s, o, r + jax.nn.sigmoid(term) * (r_end - r), term, limits

    def pde(self, fn, state, u, new):
        """Residuals of the equations; the state of a built-in network is the readings."""
        last = lambda s: self.task.unflat(self.window(s).obs[-1])
        return fn(last(state), self.task.twin.decode(u), last(new))

    @staticmethod
    def window(state):
        return state


class _Residual(_Net):
    """One step of the twin plus the correction of its readings and reward. End of the episode and limits are those of the twin."""
    from_twin_state = True
    logit = False

    @property
    def sizes(self):
        return super().sizes[0] + self.task.n_obs, self.task.n_obs + 1

    def reset(self, theta, key, p):
        s, o = self.task.twin.reset(key, p)
        o = self.task.flat(o)
        return (TwinState(s, p), self.first(o)), o

    def build(self, theta, w, twin_state):
        return twin_state, w

    @staticmethod
    def window(state):
        return state[1]

    def parts(self, theta, state, u, key):
        s, o, r, done, limits = self.step(theta, state, u, key)
        return s, o, (r, r), done, limits

    def step(self, theta, state, u, key):
        (s, p), w = state
        s, o, r, done, info = self.task.twin.step(s, u, key, p)
        o, z = self.task.flat(o), self.scales
        y = mlp_apply(theta, jnp.concatenate([self._inputs(w, u), (o - z["obs_mean"]) / z["obs_std"]]))
        o, r = self._outputs(y, o, r)
        if hasattr(self.task.env, "state_from_obs"):                   # fully observed: the twin goes on from the corrected readings
            s = self.task.env.state_from_obs(self.task.unflat(o), p, t=s.t)
        broken = info.get("violations", {})
        return ((TwinState(s, p), _push(w, o, u)), o, r, done & ~jnp.asarray(info["truncated"], bool),
                jnp.asarray([broken[k] for k in self.task.limits], bool).reshape(len(self.task.limits)))


class _Own(_Net):
    """A network of the user."""

    def __init__(self, task, history, step, init, reset, encode, physics_loss):
        super().__init__(task, history, ())
        self._step, self._init, self._reset, self._encode, self.physics_loss = step, init, reset, encode, physics_loss
        self.from_twin_state = encode is None and reset is None
        self.many = callable(init)
        key = jax.random.PRNGKey(0)
        out = jax.eval_shape(lambda: self.step(self.init(key), self.reset(self.init(key), key, task.pair.twin_sample(key))[0], jnp.zeros(task.n_act), key))
        self.logit = jnp.issubdtype(out[3].dtype, jnp.floating)

    def init(self, key):
        return self._init(key) if self.many else jax.tree.map(jnp.asarray, self._init)

    def reset(self, theta, key, p):
        if self._reset is not None:
            s, o = self._reset(theta, key)
            return s, self.task.flat(o)
        s, o = self.task.twin.reset(key, p)
        o = self.task.flat(o)
        return (TwinState(s, p) if self._encode is None else self.build(theta, self.first(o), None)), o

    def build(self, theta, w, twin_state):
        if self._encode is not None:
            return self._encode(theta, jax.vmap(self.task.unflat)(w.obs), jax.vmap(self.task.twin.decode)(w.act))
        if twin_state is None:
            raise ValueError("this network has its own state: give `encode(params, readings, actions) -> state` to start it from readings")
        return twin_state

    parts = _Residual.parts

    def step(self, theta, state, u, key):
        s, o, r, term, *broken = self._step(theta, state, self.task.twin.decode(u), key)
        broken = broken[0] if broken else {}
        if broken and set(broken) != set(self.task.limits):
            raise ValueError(f"limits of {self.task.pair.name}: {self.task.limits}; the network returns {tuple(broken)}")
        values = tuple(jnp.asarray(broken[k]) for k in self.task.limits) if broken else ()
        if len({jnp.issubdtype(x.dtype, jnp.floating) for x in values}) > 1:
            flags = values
        else:
            flags = jnp.stack(values) if values else jnp.zeros(len(self.task.limits), bool)
        return s, self.task.flat(o), jnp.asarray(r, jnp.float32), jnp.asarray(term), flags

    def pde(self, fn, state, u, new):
        return fn(state, self.task.twin.decode(u), new)


def _chance(x):
    return jax.nn.sigmoid(x) if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)


def _draw(x, key):
    """A flag drawn with the predicted probability: a failure that comes in one of ten such cases then ends one of ten episodes, not none."""
    if isinstance(x, tuple):
        p = jnp.stack([_chance(v) for v in x])
        return jax.random.uniform(key, p.shape) < p
    return jax.random.uniform(key, x.shape) < _chance(x)



# ---- the surrogate ---------------------------------------------------------------------------------
class Surrogate:
    """A network, or an ensemble of them, in place of the simulator of `env`. Made by `fit_surrogate`, or from functions of your own (see
    the description of this module). `info` holds how it was fitted: steps of plant and twin, time, `fit_id`, errors on held-out data.

    step, init     required; `reset(params, key) -> (state, readings)`, `encode(params, readings [history, ...], actions [history - 1, ...]) -> state`
                   and `physics_loss(state, action, next_state) -> residuals` are optional. Planning needs `encode` if there is a `reset`
    history        readings that `encode` receives
    `terminated` and limits may be booleans or logits. A logit x gives a failure with probability sigmoid(x).
    """

    def __init__(self, env: str, step: Callable, init: Any, *, reset: Callable | None = None, encode: Callable | None = None,
                 physics_loss: Callable | None = None, history: int = 1, obs: str | None = None):
        if history < 1:
            raise ValueError("history must be at least 1")
        task = _Task(_pair(env, obs))
        self._setup(env, obs, _Own(task, history, step, init, reset, encode, physics_loss), "own")
        if not callable(init):
            self.params = jax.tree.map(lambda x: jnp.asarray(x)[None], init)         # weights that need no fit

    def _setup(self, env, obs, net, kind):
        self.env, self.obs, self.net, self.kind = env, obs, net, kind
        self.params, self.scales, self.trust, self.info = None, None, None, {"plant_steps": 0, "twin_steps": 0, "fit_time_s": 0.0}

    def __repr__(self):
        return f"<Surrogate {self.kind} of {self.env}, {self.members} members, fit {self.info.get('fit_id', 'none')}>"

    @property
    def members(self) -> int:
        """Number of networks."""
        return 0 if self.params is None else jax.tree.leaves(self.params)[0].shape[0]

    @property
    def _shared_state(self):
        return not isinstance(self.net, _Own) or self.net._encode is None

    def spread(self, inner, u, key):
        """Disagreement of the members about the next readings: standard deviation in units of the usual change per step, root mean square."""
        if not self._shared_state:
            raise ValueError("spread needs a shared state. Omit custom encode and use the twin state")
        o = jax.vmap(lambda th: self.net.step(th, inner, u, key)[1])(self.params)
        return jnp.sqrt(jnp.mean(jnp.square(jnp.std(o, 0) / self.scales["step_std"])))

    def outside(self, inner, u, key, member=0):
        """(does this step leave the range of the data, disagreement): the disagreement is above the 99 % quantile of held-out data, or a reading
        above the largest or below the smallest one by more than 5 % of the range."""
        z = self.scales
        room = 0.05 * (z["data_max"] - z["data_min"]) + 1e-6
        o = self.net.step(self._member(member), inner, u, key)[1]
        far = jnp.any(~jnp.isfinite(o) | (o > z["data_max"] + room) | (o < z["data_min"] - room))
        if self.members < 2 or not self._shared_state:
            return far, jnp.float32(0.0)
        d = self.spread(inner, u, key)
        return far | ~jnp.isfinite(d) | (d > z["spread_q99"]), d

    def _member(self, i):
        return jax.tree.map(lambda x: x[i], self.params)

    def register(self, name: str) -> None:
        """Register fitted dynamics for both roles in this process. Score on the original plant."""
        from .core.registry import register, registered
        from .envs import twin_name
        from .mbrl import available, register_pair

        twin = twin_name(name)
        if twin == name or "-twin-v" in name or name in available() or {name, twin} & registered().keys():
            raise ValueError("use an unused name ending in -v<number>")
        if not self.members:
            raise ValueError("fit or load the network before registration")
        if isinstance(self.net, _Own) and self.net._reset is not None and self.net._encode is None:
            raise ValueError("planning needs encode to start from readings")
        source = self.net.task.pair

        def build(role="plant", obs_level=None):
            env = SurrogateEnv(self, source, estimator=role == "twin")
            if obs_level is not None and obs_level != env.obs_level:
                raise ValueError(f"this network uses {env.obs_level!r} observations")
            env.name, env.role = (name if role == "plant" else twin), role
            return env

        def pair(**kw):
            plant, model = build(**kw), build(role="twin", **kw)
            plant.task = model.task  # both roles share the training discount
            return source._replace(name=name, plant=Plant(ContinuousAction(plant), plant.sample_params, allow_oracle=True),
                                   twin=ContinuousAction(model), twin_sample=model.sample_params, mismatch={}, differentiable=model.differentiable)

        register(name, build)
        register(twin, build, role="twin")
        register_pair(name, pair)

    # ---- for `learn`
    def attach(self, pair: Pair, algo: str) -> Pair:
        """`pair` with the surrogate in place of plant and twin, for the learner `algo`."""
        if algo == "ppo_twin":
            raise ValueError("ppo_twin trains in the twin; to train PPO in a surrogate use algo='ppo' with model=")
        if algo in OWN_MODEL:
            raise ValueError(f"{algo} learns its own model: leave model out")
        if self.params is None:
            raise ValueError("the network has no weights yet: call fit_surrogate(env, kind=surrogate, ...) first")
        if algo in PLANNERS and self.net.from_twin_state is False and isinstance(self.net, _Own) and self.net._encode is None:
            raise ValueError(f"{algo} must start from readings: give the network `encode`")
        env = SurrogateEnv(self, pair, estimator=algo in PLANNERS)
        twin = ContinuousAction(env)
        if algo == "shac":
            self._check_gradient(env, twin)
        return pair._replace(twin=twin, twin_sample=env.sample_params, plant=Plant(twin, env.sample_params, allow_oracle=True))

    def _check_gradient(self, env, twin):
        if not self.net.logit and not isinstance(self.net, _Residual) and self.info.get("ends") != 0:
            raise ValueError("shac follows gradients through the surrogate, and a flag for the end of an episode has none: return a logit as `terminated` "
                             "and let the reward contain what an early end costs")
        if isinstance(self.net, _Residual) and not env.task.pair.differentiable:
            raise ValueError(f"shac follows gradients through the surrogate, and the twin of {self.env} inside it is not differentiable")

        def total(u, k):
            kp, kr, ks = jax.random.split(k, 3)
            p = env.sample_params(kp)
            return jax.lax.scan(lambda s, x: twin.step(s, x[0], x[1], p)[0:3:2], twin.reset(kr, p)[0], (u, jax.random.split(ks, len(u))))[1].sum()
        keys = jax.random.split(jax.random.PRNGKey(0), 17)
        g = jax.jit(jax.vmap(jax.grad(total)))(0.5 * jax.random.normal(keys[0], (16, 8, env.task.n_act)), keys[1:])
        if not bool(jnp.all(jnp.isfinite(g))) or not bool(jnp.any(g != 0)):
            raise ValueError("shac needs finite gradients through `step`; jax.grad of the reward of 8 steps with respect to the actions gives "
                             + ("NaN or infinity" if bool(jnp.any(~jnp.isfinite(g))) else "zero everywhere"))

    def ledger(self, used: dict, policy: Policy, pair: Pair, algo: str) -> dict:
        """The entries of a `learn` log that differ with a surrogate."""
        out = {k: v for k, v in used.items() if k not in ("plant_steps", "twin_steps", "model_steps", "twin_steps_per_decision")}
        if used.get("model_steps"):
            out["model_steps"] = used["model_steps"]
        if "twin_steps_per_decision" in used:
            out["surrogate_steps_per_decision"] = used["twin_steps_per_decision"]
        return {**out, "plant_steps": self.info["plant_steps"], "twin_steps": self.info["twin_steps"], "fit_time_s": self.info["fit_time_s"],
                "fit_id": self.info.get("fit_id"), "surrogate_steps": used["plant_steps"] + used["twin_steps"], "trust": self.trust,
                "range_check": self.range_check(policy, pair, episodes=2 if algo in PLANNERS else 32, steps=25 if algo in PLANNERS else 200)}

    def range_check(self, policy: Policy, pair: Pair, *, episodes: int = 32, steps: int = 200, seed: int = 0) -> dict:
        """How often `policy` takes the surrogate out of the range of the data it was fitted to; a warning above 5 %."""
        if self.scales is None:
            return {"share_outside": None, "disagreement_q99": None, "steps": 0}
        env, keys = pair.twin.env, jax.random.split(jax.random.PRNGKey(seed), 3)

        def run():
            p = jax.vmap(env.sample_params)(jax.random.split(keys[0], episodes))
            s, o = jax.vmap(env.reset)(jax.random.split(keys[1], episodes), p)

            def body(c, x):
                s, o, mem, first, alive = c
                k1, k2 = jax.random.split(x)
                a, mem = policy.apply(None, mem, o, first, k1)
                ks = jax.random.split(k2, episodes)
                out, d = jax.vmap(lambda s, a, k: self.outside(s.inner, encode_action(env.task.twin, a), jax.random.split(k, 3)[0], s.member))(s, a, ks)
                s, o, _, done, _ = jax.vmap(env.step)(s, a, ks, p)
                return (s, o, mem, jnp.zeros(episodes, bool), alive & ~done), (out, d, alive)
            return jax.lax.scan(body, (s, o, policy.init_carry(episodes), jnp.ones(episodes, bool), jnp.ones(episodes, bool)),
                                jax.random.split(keys[2], min(steps, pair.episode_steps)))[1]
        out, d, alive = map(np.asarray, jax.jit(run)())
        share = float(out[alive].mean())
        if share > 0.05 and self.trust is None:
            warnings.warn(f"the policy leaves the range of the data in {100 * share:.0f} % of its steps in the surrogate, where predictions are guesses. "
                          "Add data from similar policies.", stacklevel=4)
        return {"share_outside": share, "disagreement_q99": float(np.quantile(d[alive], 0.99)) if self.members > 1 and self._shared_state else None,
                "limit": float(self.scales["spread_q99"]) if self.members > 1 and self._shared_state else None, "steps": int(alive.sum())}

    # ---- files
    def save(self, path) -> None:
        """Weights, scales and description in one .npz file; functions of your own are not stored."""
        if self.params is None:
            raise ValueError("nothing to save: the network has no weights")
        about = {"env": self.env, "obs": self.obs, "kind": self.kind, "history": self.net.history, "hidden": self.net.hidden, "trust": self.trust,
                 "members": self.members, "info": self.info, "tree": str(jax.tree.structure(self.params))}
        with open(path, "wb") as f:
            np.savez(f, about=json.dumps(about), **{f"p{i}": np.asarray(x) for i, x in enumerate(jax.tree.leaves(self.params))},
                     **{f"scale_{k}": np.asarray(v) for k, v in (self.scales or {}).items()})

    @classmethod
    def load(cls, path, like: "Surrogate | None" = None) -> "Surrogate":
        """Read what `save` wrote. `like`: for a network of your own, a Surrogate with the same functions."""
        with np.load(path, allow_pickle=False) as f:
            z = {k: f[k] for k in f.files}
        about = json.loads(str(z["about"]))
        if about["kind"] == "own":
            if like is None:
                raise ValueError("this file holds the weights of a network of your own: pass like=Surrogate(env, step, init, ...)")
            if (like.kind, like.env, like.obs, like.net.history) != ("own", about["env"], about["obs"], about["history"]):
                raise ValueError("like must match the saved network's kind, environment, observations and history")
            new, net = cls.__new__(cls), like.net
        else:
            new, task = cls.__new__(cls), _Task(_pair(about["env"], about["obs"]))
            net = {"mlp": _Net, "residual": _Residual}[about["kind"]](task, about["history"], about["hidden"])
        new._setup(about["env"], about["obs"], net, about["kind"])
        shapes = jax.eval_shape(lambda k: jax.vmap(net.init)(jax.random.split(k, about["members"])), jax.random.PRNGKey(0))
        leaves, tree = jax.tree.flatten(shapes)
        if "tree" in about and about["tree"] != str(tree):
            raise ValueError("the saved parameter tree does not match the network")
        stored = [z.get(f"p{i}") for i in range(len(leaves))]
        if f"p{len(leaves)}" in z or any(a is None or a.shape != b.shape for a, b in zip(stored, leaves)):
            raise ValueError("the weights in the file do not fit the network")
        new.params = jax.tree.unflatten(tree, [jnp.asarray(a) for a in stored])
        new.scales = {k[6:]: jnp.asarray(v) for k, v in z.items() if k.startswith("scale_")} or None
        new.trust, new.info = about["trust"], about["info"]
        if about["kind"] != "own":
            net.scales = new.scales
        return new


class SurrogateEnv(Env):
    """The surrogate as an environment for learners and planners. It has no place in a score: `evaluate` refuses it."""
    is_surrogate = True
    differentiable = True
    estimator_has_prior = True
    step_batch = log_likelihood = None

    def __init__(self, sur: Surrogate, pair: Pair, estimator: bool = False):
        from copy import copy
        self.sur, self.net = sur, sur.net
        self.task = copy(self.net.task) if pair is self.net.task.pair else _Task(pair)
        self.name, self.dt_s, self.obs_level = f"{sur.env} (surrogate)", self.task.env.dt_s, getattr(self.task.env, "obs_level", "sensors")
        self.obs_levels = (self.obs_level,)
        self.nominal = planners.nominal_params(pair) if isinstance(self.net, _Residual) else None
        if sur.members == 1 and isinstance(self.net, _Own) and self.net.from_twin_state and hasattr(self.task.env, "state_from_obs"):
            def rebuild(obs, params, t=0):
                s = self.task.env.state_from_obs(obs, params.twin, t=t)
                return SurrogateState(TwinState(s, params.twin), jnp.int32(t), params.member)
            self.state_from_obs = rebuild
        for hook in ("split_obs", "baselines"):
            if hasattr(self.task.env, hook):
                setattr(self, hook, getattr(self.task.env, hook))
        if not hasattr(self, "baselines"):
            from .envs import baselines
            self.baselines = lambda: baselines(sur.env)
        if estimator:
            self.estimator = lambda params=None, **options: _FromReadings(self)

    def default_params(self):
        return Draw(jnp.int32(0), self.task.twin.default_params() if self.nominal is None else self.nominal)

    def sample_params(self, key):
        k1, k2 = jax.random.split(key)
        p = self.task.pair.twin_sample(k2) if self.nominal is None else self.nominal
        return Draw(jax.random.randint(k1, (), 0, self.sur.members), p)

    def observation_space(self, params=None):
        return self.task.space

    def action_space(self, params=None):
        return self.task.env.action_space(self.task.env.default_params())

    def reset(self, key, params):
        inner, o = self.net.reset(self.sur._member(params.member), key, params.twin)
        return SurrogateState(inner, jnp.int32(0), params.member), self.task.unflat(o)

    def step(self, state, action, key, params):
        u, t = encode_action(self.task.twin, action), state.t + 1
        key, k1, k2 = jax.random.split(key, 3)
        inner, o, r, term, broken = self.net.step(self.sur._member(state.member), state.inner, u, key)
        term, broken = _draw(term, k1), _draw(broken, k2)
        if self.sur.trust is not None:                  # not to be believed: ends, and the rest counts as the worst step seen in the data
            far = self.sur.spread(state.inner, u, key) > self.sur.trust * self.sur.scales["spread_q99"]
            g, n = self.task.gamma, jnp.maximum(self.task.steps - t, 0)
            count = n + 1
            factor = count if g == 1.0 else 1.0
            if g > 0 and g != 1.0:
                factor = -jnp.expm1(count * np.log(g)) / (1.0 - g)
            r = jnp.where(far, self.sur.scales["reward_min"] * factor, r)
            term = term | far
        truncated = (t >= self.task.steps) & ~term
        info = {"truncated": truncated, "converged": all_finite((o, r)), "costs": {"total": -r},
                "violations": {k: broken[i] for i, k in enumerate(self.task.limits)}}
        return SurrogateState(inner, t, state.member), self.task.unflat(o), jnp.asarray(r, jnp.float32), term | truncated, info


class _FromReadings:
    """States of the surrogate from the readings, in the form in which the planner asks an estimator for them."""

    def __init__(self, env: SurrogateEnv):
        self.net, self.sur, self.task = env.net, env.sur, env.task
        self.est, self.begin, self.p = self.task.observer() if self.net.from_twin_state else (None, None, None)

    def start(self, key, obs):
        o = self.task.flat(obs)
        return (self.net.first(o), () if self.est is None else self.est.start(key, obs)[0], jnp.int32(0)), None

    def advance(self, belief, action, obs, k, key):
        w, b, _ = belief
        b = () if self.est is None else self.est.advance(b, action, obs, k, key)[0]
        return (_push(w, self.task.flat(obs), encode_action(self.task.twin, action)), b, jnp.asarray(k, jnp.int32)), None

    def twin_states(self, belief, key, n):
        w, b, t = belief
        if self.est is None:
            obs = self.task.unflat(w.obs[-1])
            state = (self.task.env.state_from_obs(obs, self.p, t=t), self.p) if hasattr(self.task.env, "state_from_obs") else self.begin(obs, self.p)
            return jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *jnp.shape(x))), TwinState(*state))
        return TwinState(*jax.vmap(lambda x: self.begin(x, self.p))(self.est.ensemble(b, key, n)))

    def ensemble(self, belief, key, n):
        w, _, t = belief
        i = jnp.arange(n) % self.sur.members
        s = self.twin_states(belief, key, n) if self.net.from_twin_state else None
        inner = jax.vmap(lambda i, s: self.net.build(self.sur._member(i), w, s))(i, s)
        return SurrogateState(inner, jnp.full(n, t), i)


# ---- data --------------------------------------------------------------------------------------------
class _Open(Env):
    """The twin with its parameters in its state, a new draw at every reset."""
    step_batch = None

    def __init__(self, pair: Pair, sample: Callable):
        self.twin, self.sample = pair.twin, sample

    def reset(self, key, params=None):
        k1, k2 = jax.random.split(key)
        p = self.sample(k1)
        s, o = self.twin.reset(k2, p)
        return TwinState(s, p), o

    def step(self, state, action, key, params=None):
        s, o, r, d, info = self.twin.step(state.env_state, action, key, state.params)
        return TwinState(s, state.params), o, r, d, info


def _pair(env: str, obs) -> Pair:
    return make_pair(env) if obs is None else make_pair(env, obs_level=obs)


def _behaviour(env: str, spec, cfg: SurrogateConfig, n: int, extreme: bool = False):
    """The policies that produce the data, as one: (memory, function (memory, obs, first, key) -> flat actions [n, d], memory)."""
    from .correction import readings
    from .envs import baselines
    mix = spec if isinstance(spec, dict) else {spec: 1.0} if isinstance(spec, str) else [(spec, 1.0)]
    mix = list(mix.items()) if isinstance(mix, dict) else mix
    share = np.asarray([float(w) for _, w in mix])
    if (share < 0).any() or share.sum() <= 0:
        raise ValueError("the shares of a mixture of policies must be positive")
    who = np.searchsorted(np.cumsum(share / share.sum()), (np.arange(n) + 0.5) / n)          # fixed share of the recorded sequences each
    offered = baselines(env) if any(isinstance(p, str) and p != "random" for p, _ in mix) else {}
    parts = []
    for p, _ in mix:
        if isinstance(p, str) and p != "random":
            if p not in offered:
                raise ValueError(f"{env} has no controller {p!r}; it offers {sorted(offered)}")
            parts.append((offered[p], readings))
        elif p != "random":
            parts.append((as_policy(p), lambda o: o))
        else:
            parts.append(None)

    def make(twin):
        d = twin.act_dim

        def act(mem, obs, first, key):
            keys, out, new = jax.random.split(key, len(parts) + 2), [], []
            for part, m, k in zip(parts, mem, keys):
                k1, k2 = jax.random.split(k)
                if part is None:                       # hold an action, now and then draw another one
                    u = jax.random.uniform(k1, (n, d), minval=-1.0, maxval=1.0)
                    u = jnp.sign(u) if extreme else u
                    again = first | (jax.random.uniform(k2, (n,)) < 1.0 / (4 * cfg.hold if extreme else cfg.hold))
                    m = u = jnp.where(again[:, None], u, m)
                else:
                    m = tree_where(first, part[0].init_carry(n), m)
                    a, m = part[0].apply(None, m, part[1](obs), first, k1)
                    u = jnp.clip(jax.vmap(lambda a: encode_action(twin, a))(a) + cfg.noise * jax.random.normal(k2, (n, d)), -1.0, 1.0)
                out.append(u)
                new.append(m)
            return jnp.stack(out)[who, jnp.arange(n)], new
        return [jnp.zeros((n, d)) if q is None else q[0].init_carry(n) for q in parts], act
    return make


@full_precision
def _record(task: _Task, source: str, behaviour, n: int, steps: int, key, sample=None, keep_state=False) -> Data:
    """`steps` steps of `n` environments side by side, new episodes as the old ones end."""
    if source == "plant":
        vec = VecPlant(task.pair.plant, n)
        reset, step = vec.reset, vec.step
    else:
        vec = VecEnv(AutoReset(_Open(task.pair, sample or task.pair.twin_sample)), n)
        reset, step = lambda k: vec.reset(k, ()), lambda s, u, k: vec.step(s, u, k, ())
    mem, act = behaviour(task.twin)
    flat = jax.vmap(task.flat)

    def run(key):
        k0, k1 = jax.random.split(key)
        s, o = reset(k0)

        def body(c, x):
            s, o, mem, first, start = c
            t, k = x
            k1, k2 = jax.random.split(k)
            start = jnp.where(first, t, start)
            u, mem = act(mem, o, first, k1)
            s1, o1, r, d, info = step(s, u, k2)
            broken = info.get("violations", {})
            row = Data(flat(o), u, r, d & ~jnp.asarray(info["truncated"], bool), d, jnp.stack([broken[k] for k in task.limits], -1).astype(bool)
                       if task.limits else jnp.zeros((n, 0), bool), flat(info["terminal_obs"]), start, s.env_state if keep_state else None)
            return (s1, o1, mem, d, start), row
        first = jnp.ones(n, bool)
        return jax.lax.scan(body, (s, o, mem, first, jnp.zeros(n, jnp.int32)), (jnp.arange(steps, dtype=jnp.int32), jax.random.split(k1, steps)))[1]
    return jax.jit(run)(key)


@full_precision
def _follow(task: _Task, data: Data, key) -> Data:
    """`data` with the state of the twin at every step, found from the readings and actions alone."""
    from .assim.wrapper import BeliefEnv, BeliefState
    from .correction import readings
    est, begin, p = task.observer()
    if est is None:
        if hasattr(task.env, "state_from_obs"):
            age = jnp.arange(len(data.obs), dtype=jnp.int32)[:, None] - data.start
            rebuild = lambda o, t: TwinState(task.env.state_from_obs(task.unflat(o), p, t=t), p)
            return data._replace(state=jax.jit(jax.vmap(jax.vmap(rebuild)))(data.obs, age))
        return data._replace(state=jax.jit(jax.vmap(jax.vmap(lambda o: TwinState(*begin(task.unflat(o), p)))))(data.obs))
    n = data.obs.shape[1]

    def one(b, last, o, u, t0, t, k):
        k1, k2, k3 = jax.random.split(k, 3)
        o = readings(task.unflat(o))
        b = tree_where(t == t0, est.start(k1, o)[0], est.advance(b, task.twin.decode(last), o, t - t0, k2)[0])
        s, params = begin(jax.tree.map(lambda x: x[0], est.ensemble(b, k3, 1)), p)
        if isinstance(task.env, BeliefEnv):
            s = BeliefState(s, b, t - t0)
        return b, TwinState(s, params)

    def run(data):
        b0 = jax.eval_shape(jax.vmap(lambda o, k: est.start(k, readings(task.unflat(o)))[0]), data.obs[0], jax.random.split(key, n))
        b0 = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), b0)

        def body(c, x):
            b, last = c
            o, u, t0, t, k = x
            b, s = jax.vmap(one, (0, 0, 0, 0, 0, None, 0))(b, last, o, u, t0, t, jax.random.split(k, n))
            return (b, u), s
        steps = len(data.obs)
        return jax.lax.scan(body, (b0, jnp.zeros_like(data.act[0])), (data.obs, data.act, data.start, jnp.arange(steps, dtype=jnp.int32), jax.random.split(key, steps)))[1]
    return data._replace(state=jax.jit(run)(data))


def _window(data: Data, t, n, history: int) -> Window:
    at = t - history + 1 + jnp.arange(history)
    t0 = data.start[t, n]
    before = jnp.where((at[:-1] >= t0)[:, None], data.act[jnp.maximum(at[:-1], 0), n], 0.0)
    return Window(data.obs[jnp.maximum(at, t0), n], before)


def _scales(data: Data, kind: str, twin_next=None) -> dict:
    """Units of the inputs and targets, and the range of the data."""
    flat = lambda x: np.asarray(x, np.float64).reshape(-1, x.shape[-1])
    o, new, r = flat(data.obs), flat(data.next_obs), np.asarray(data.reward, np.float64).ravel()
    unit = lambda s: np.where(s > 1e-8, s, 1.0)
    base_o, base_r = (o, 0.0) if twin_next is None else (flat(twin_next[0]), np.asarray(twin_next[1], np.float64).ravel())
    lo, hi = np.minimum(o.min(0), new.min(0)), np.maximum(o.max(0), new.max(0))
    n, yes = data.term.size, np.concatenate([[np.sum(np.asarray(data.term))], np.asarray(data.limits, np.float64).reshape(data.term.size, -1).sum(0)])
    room = 0.0 if kind == "own" else 0.5 * (hi - lo)
    # what an early end costs is often a hundred times an ordinary reward; in one unit the network would not see the ordinary one
    end = np.asarray(data.term, bool).ravel() & (kind == "mlp") & (not np.asarray(data.term, bool).all())
    end, on, gap = r[end], r[~end], (r - base_r)[~end]
    slack = 0.5 * (on.max() - on.min())
    out = dict(obs_mean=o.mean(0), obs_std=unit(o.std(0)), step_mean=(new - base_o).mean(0), step_std=unit((new - base_o).std(0)), data_min=lo, data_max=hi,
               obs_min=lo - room, obs_max=hi + room, reward_mean=gap.mean(), reward_std=unit(gap.std()),
               reward_low=on.min() - slack, reward_high=on.max() + slack, end_mean=end.mean() if len(end) else 0.0, end_std=unit(end.std()) if len(end) else 1.0,
               reward_min=r.min(), reward_max=r.max(),
               spread_q99=np.inf, log_odds=np.where(yes == 0, -30.0, np.log((yes + 0.5) / (n - yes + 0.5))))      # of an end and of each limit: where the network starts
    return {k: jnp.asarray(v, jnp.float32) for k, v in out.items()}


# ---- fit -----------------------------------------------------------------------------------------------
def fit_surrogate(env: str, *, data: str | None = "twin", steps: int = 100_000, kind: "str | Surrogate" = "mlp", members: int = 5, seed: int = 0,
                  obs: str | None = None, policy: Any = "random", history: int = 4, trust: float | None = None, physics_loss: Callable | None = None,
                  physics_weight: float = 1.0, collocation: Callable | None = None, **config) -> tuple[Surrogate, dict]:
    """Fit a neural surrogate of environment `env`. Returns (surrogate, log). Experimental.

    `steps` is a limit that is never exceeded, the log has the number used; every member gets exactly `iterations` gradient steps and
    keeps the weights that did best on held-out sequences (`best_iteration` in the log). Equation-only fits keep the last weights.

    data, kind      see the description of this module. `steps`: how many steps of the twin or the plant are recorded
    members         networks in the ensemble; training and planning use one at a time, only `trust` and the range check compare all of them
    obs             what the surrogate predicts: None, the readings, or "belief" (readings plus reconstructed state); as in `learn`
    policy          what acts while the data are recorded: "random" (held random actions), the name of a controller of `baselines(env)`, a policy, or
                    a mixture such as {"random": 0.5, "rule": 0.5}. All but "random" get noise added
    trust           None: off. Otherwise an episode in the surrogate ends as a failure where the members disagree by more than `trust` times
                    the 99 % quantile on held-out data; every step that is left is charged the worst reward in the data
    physics_loss    (state, action, next_state) -> residuals; their mean square times `physics_weight` is added to the loss. The built-in
                    networks pass readings as states
    collocation     key -> (state, action): points at which a network of your own meets the equations, besides or instead of data
    config          fields of `SurrogateConfig`
    """
    t0 = time.perf_counter()
    cfg = SurrogateConfig(**config)
    task = _Task(_pair(env, obs))
    own = isinstance(kind, Surrogate)
    if own:
        if (kind.env, kind.obs) != (env, obs):
            raise ValueError(f"the network was made for {kind.env!r} with obs={kind.obs!r}")
        net, name, physics_loss = kind.net, "own", physics_loss or kind.net.physics_loss
        if members > 1 and not net.many:
            members = 1                                   # one set of weights was given
    elif kind in ("mlp", "residual"):
        net, name = {"mlp": _Net, "residual": _Residual}[kind](task, history, cfg.hidden), kind
    else:
        raise ValueError("kind must be 'mlp', 'residual' or a Surrogate made from your own functions")
    if data not in ("twin", "plant", None):
        raise ValueError("data must be 'twin', 'plant' or None")
    if min(history, members, cfg.iterations, cfg.unroll, cfg.batch) < 1:
        raise ValueError("history, members, iterations, unroll and batch must be at least 1")
    if name == "residual" and data == "twin":
        raise ValueError("a residual learns what the twin gets wrong about the plant; data from the twin cannot show that. Use data='plant'")
    if name == "residual" and obs is not None:
        raise ValueError("a residual corrects the readings of the twin: leave obs out")
    if data is None and (not own or physics_loss is None or collocation is None):
        raise ValueError("without data only a network of your own can be fitted, and it needs physics_loss and collocation")
    if collocation is not None and (not own or physics_loss is None):
        raise ValueError("collocation needs a network of your own and physics_loss")
    if data == "plant" and own and net._encode is None:
        raise ValueError("the state of the plant is sealed, so plant data cannot give a network its state: give it `encode(params, readings, actions)`")
    if data == "twin" and own and net._encode is None and net._reset is not None:
        raise ValueError("a network with a state of its own (`reset`) needs `encode` to be compared with data")
    if trust is not None and own and net._encode is not None:
        raise ValueError("trust needs a shared state. Use trust=None with custom encode")
    if trust is not None and members < 2:
        raise ValueError("trust compares the members of an ensemble: it needs at least 2")

    sur = Surrogate.__new__(Surrogate)
    sur._setup(env, obs, net, name)
    keys = jax.random.split(jax.random.PRNGKey(seed), 8)
    rec, used, n, length = None, 0, 0, 0
    held = train = None
    if data is not None:
        if cfg.num_envs < 2 or not 0 < cfg.holdout < 1:
            raise ValueError("a data fit needs num_envs >= 2 and 0 < holdout < 1")
        n = int(np.clip(steps // task.steps, 4, cfg.num_envs))
        mixed = np.asarray(jax.random.permutation(keys[4], n))
        held, train = np.split(mixed, [min(n - 1, max(1, round(cfg.holdout * n)))])
        length = steps // n
        if length < cfg.unroll + 1:
            raise ValueError(f"steps={steps} is too short: at least {n * (cfg.unroll + 1)}")
        used = n * length
        rec = _record(task, data, _behaviour(env, policy, cfg, n), n, length, keys[0], keep_state=net.from_twin_state and data == "twin")
        if not all(bool(jnp.all(jnp.isfinite(x))) for x in (rec.obs, rec.next_obs, rec.reward)):
            raise ValueError("the recorded data contain NaN or infinity")
        if net.from_twin_state and data == "plant":
            rec = _follow(task, rec, keys[1])
    twin_next = None
    if name == "residual":
        go = lambda s, u, k: (lambda x: (task.flat(x[1]), x[2]))(task.twin.step(s.env_state, u, k, s.params))
        twin_next = jax.jit(jax.vmap(jax.vmap(go)))(rec.state, rec.act, jax.random.split(keys[2], used).reshape(length, n, -1))
    if rec is not None:
        training, targets = jax.tree.map(lambda x: x[:, train], (rec._replace(state=None), twin_next))
        sur.scales = _scales(training, name, targets)
        del training, targets, twin_next
        if not own:
            net.scales = sur.scales
    t1 = time.perf_counter()
    sur.params, held, curves = _train(net, sur, rec, cfg, members, keys[3], keys[6], physics_loss, physics_weight, collocation, train, held)
    if sur.scales is None:
        sur.scales = _collocation_scales(net, sur, collocation, keys[5])
    if members > 1 and sur._shared_state:
        sur.scales["spread_q99"] = _spread_quantile(net, sur, rec, held, collocation, keys[7])
        if trust is not None:
            sur.trust = float(trust)
    if not own:
        net.scales = sur.scales
    digest = hashlib.sha256(env.encode())
    for x in jax.tree.leaves((sur.params, sur.scales)):
        digest.update(np.asarray(x).tobytes())
    named = lambda p: p if isinstance(p, str) else {str(k): float(v) for k, v in p.items()} if isinstance(p, dict) else "own"
    sur.info = {"env": env, "kind": name, "data": data, "seed": seed, "members": members, "policy": named(policy), "fit_id": digest.hexdigest()[:12],
                "plant_steps": used if data == "plant" else 0, "twin_steps": used if data == "twin" else 0, "ends": None if rec is None else int(np.sum(np.asarray(rec.term))),
                "hold": cfg.hold, "noise": cfg.noise, "record_time_s": t1 - t0, "fit_time_s": time.perf_counter() - t0, **curves}
    return sur, dict(sur.info)


def _predict(net, theta, data: Data, t, n, key, unroll: int):
    """The network from recorded step (t, n) on under the recorded actions, `unroll` steps: (first state, second state, errors and masks)."""
    first = net.build(theta, _window(data, t, n, net.history), None if data.state is None else jax.tree.map(lambda x: x[t, n], data.state))

    def body(c, x):
        s, on = c
        i, k = x
        j = jnp.minimum(t + i, len(data.act) - 1)
        on = on & (t + i < len(data.act))
        # Pad with a valid transition instead of stepping beyond a terminal state.
        s, o, r, term, limits = net.parts(theta, tree_where(on, s, first), data.act[jnp.where(on, j, t), n], k)
        return (s, on & ~data.over[j, n]), (o, r, term, limits, j, on)
    keys = jax.random.split(key, unroll)
    carry, head = body((first, jnp.bool_(True)), (0, keys[0]))
    s1 = carry[0]
    tail = jax.lax.scan(body, carry, (jnp.arange(1, unroll), keys[1:]))[1]
    out = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), head, tail)
    return first, s1, out


@full_precision
def _train(net, sur, rec, cfg: SurrogateConfig, members: int, key, validation_key, physics_loss, physics_weight, collocation, train, held):
    """(weights [members, ...], held-out sequences, loss curves). With data every member keeps the weights that did best on the held-out sequences."""
    if rec is not None:
        length = len(rec.act)
        train, z = jnp.asarray(train), sur.scales
        state_unit = None
        if isinstance(net, _Own) and rec.state is not None:                    # the state of the twin is known at every step: compare it too
            state_unit = jax.tree.map(lambda x: jnp.maximum(jnp.std(x[:, train], (0, 1)), 1e-6) if jnp.issubdtype(x.dtype, jnp.floating) else None, rec.state)
    bce = lambda y, yes: jax.nn.softplus(y) - y * yes

    def from_data(theta, key, pool, size, rec):
        k1, k2, k3 = jax.random.split(key, 3)
        t, who = jax.random.randint(k1, (size,), 0, length), pool[jax.random.randint(k2, (size,), 0, len(pool))]

        def one(t, m, k):
            first, second, (o, r, term, limits, j, on) = _predict(net, theta, rec, t, m, k, cfg.unroll)
            e = jnp.mean(jnp.square((o - rec.next_obs[j, m]) / z["step_std"]), -1) + jnp.square(jnp.where(rec.term[j, m] > 0, (r[1] - rec.reward[j, m]) / z["end_std"], (r[0] - rec.reward[j, m]) / z["reward_std"]))
            if jnp.issubdtype(term.dtype, jnp.floating):
                e = e + bce(term, rec.term[j, m])
            if isinstance(limits, tuple):
                losses = [bce(v, rec.limits[j, m, i]) for i, v in enumerate(limits) if jnp.issubdtype(v.dtype, jnp.floating)]
                e = e + jnp.mean(jnp.stack(losses), 0)
            elif jnp.issubdtype(limits.dtype, jnp.floating) and limits.shape[-1]:
                e = e + jnp.mean(bce(limits, rec.limits[j, m]), -1)
            loss = jnp.sum(jnp.where(on, e, 0.0)) / jnp.sum(on)
            if state_unit is not None:
                go = (t + 1 < length) & ~rec.over[t, m]
                err = [jnp.mean(jnp.square((a - b[jnp.minimum(t + 1, length - 1), m]) / s)) for a, b, s in
                       zip(jax.tree.leaves(second), jax.tree.leaves(rec.state), jax.tree.leaves(state_unit, is_leaf=lambda x: x is None)) if s is not None]
                loss = loss + jnp.where(go, sum(err) / max(len(err), 1), 0.0)
            if physics_loss is not None:
                loss = loss + physics_weight * _square(net.pde(physics_loss, first, rec.act[t, m], second))
            return loss
        return jnp.mean(jax.vmap(one)(t, who, jax.random.split(k3, size)))

    def from_equations(theta, key):
        def one(k):
            k1, k2 = jax.random.split(k)
            s, a = collocation(k1)
            u = encode_action(net.task.twin, a)
            return _square(net.pde(physics_loss, s, u, net.step(theta, s, u, k2)[0]))
        return physics_weight * jnp.mean(jax.vmap(one)(jax.random.split(key, cfg.batch)))

    def loss(theta, key, rec):
        k1, k2 = jax.random.split(key)
        return (0.0 if rec is None else from_data(theta, k1, train, cfg.batch, rec)) + (0.0 if collocation is None else from_equations(theta, k2))

    def one(key, rec):
        k0, k1 = jax.random.split(key)
        theta = net.init(k0)

        def update(c, x):
            theta, opt, best = c
            i, k = x
            value, g = jax.value_and_grad(loss)(theta, k, rec)
            ok = jnp.isfinite(value) & all_finite(g)
            lr = cfg.lr * 0.5 * (1.0 + jnp.cos(jnp.pi * i / cfg.iterations))
            new, opt1, _ = adam_update(theta, g, opt, lr, max_grad_norm=cfg.grad_clip)
            theta, opt = keep_if(ok, new, theta), keep_if(ok, opt1, opt)
            if rec is not None:
                due = ((i + 1) % every == 0) | (i + 1 == cfg.iterations)
                best = jax.lax.cond(due, lambda: test(theta, best), lambda: best)
            return (theta, opt, best), (value, ok, best[1])

        def test(theta, best):
            e = from_data(theta, validation_key, jnp.asarray(held), 1024, rec)
            return keep_if(e < best[1], (theta, e), best)
        (last, _, best), out = jax.lax.scan(update, (theta, adam_init(theta), (theta, jnp.float32(jnp.inf))), (jnp.arange(cfg.iterations), jax.random.split(k1, cfg.iterations)))
        return (last if rec is None else best[0]), out
    every = max(1, cfg.iterations // 20)
    theta, (value, ok, best) = jax.jit(jax.vmap(one, (0, None)))(jax.random.split(key, members), rec)
    check_nonfinite("fit of the surrogate", int(np.sum(~np.asarray(ok))), ok.size, 0.01)
    value, best = np.asarray(value).mean(0), np.asarray(best)
    curves = {"loss": [float(np.nanmean(p)) for p in np.array_split(value, min(100, len(value)))]}
    if rec is not None:
        if not np.isfinite(best[:, -1]).all():
            raise FloatingPointError("a member never produced a finite validation loss")
        curves |= {"heldout_loss": float(best[:, -1].mean()), "best_iteration": [int(np.argmax(b == b[-1])) + 1 for b in best]}
    return theta, held, curves


def _square(residual):
    return sum(jnp.mean(jnp.square(x)) for x in jax.tree.leaves(residual))


def _spread_quantile(net, sur, rec, held, collocation, key, n: int = 4096):
    k1, k2, k3 = jax.random.split(key, 3)
    if rec is None:
        def one(k):
            point, k = jax.random.split(k)
            s, a = collocation(point)
            return sur.spread(s, encode_action(net.task.twin, a), k)
        return jnp.quantile(jax.jit(jax.vmap(one))(jax.random.split(k1, n)), 0.99)
    t, who = jax.random.randint(k1, (n,), 0, len(rec.act)), jnp.asarray(held)[jax.random.randint(k2, (n,), 0, len(held))]

    def one(t, m, k, rec):
        s = net.build(sur._member(0), _window(rec, t, m, net.history), None if rec.state is None else jax.tree.map(lambda x: x[t, m], rec.state))
        return sur.spread(s, rec.act[t, m], k)
    return jnp.quantile(jax.jit(jax.vmap(one, (0, 0, 0, None)))(t, who, jax.random.split(k3, n), rec), 0.99)


def _collocation_scales(net, sur, collocation, key, n: int = 4096) -> dict:
    """Units and range of a network that was fitted without data: from its own predictions at the points where it met the equations."""
    def one(k):
        point, k = jax.random.split(k)
        s, a = collocation(point)
        return net.step(sur._member(0), s, encode_action(net.task.twin, a), k)[1:3]
    o, r = jax.jit(jax.vmap(one))(jax.random.split(key, n))
    std = jnp.std(o, 0)
    return dict(step_std=jnp.where(std > 1e-8, std, 1.0), data_min=o.min(0), data_max=o.max(0), reward_min=r.min(), reward_max=r.max(), spread_q99=jnp.float32(jnp.inf))


# ---- check ---------------------------------------------------------------------------------------------
class Report(dict):
    """Result of `check_surrogate`; prints as a table."""

    def __str__(self):
        lost = self["inside_dropped"] + self["outside_dropped"]
        lines = [f"surrogate of {self['env']} against the {self['against']}; plant steps {self['plant_steps']}, twin steps {self['twin_steps']}",
                 f"{'':9s}{'model':12s}{'steps':>6s}{'distinct':>10s}{'error':>9s}{'reward':>9s}{'failures':>10s}{'predicted':>10s}{'missed':>8s}{'false':>7s}"]
        for where in ("inside", "outside"):
            for model, rows in self[where].items():
                for h, x in rows.items():
                    lines.append(f"{where:9s}{model:12s}{h:6d}{x['distinct_starts']:10d}{x['error']:9.3f}{x['reward_error']:9.3f}"
                                 f"{x['failures']:10d}{x['predicted']:10d}{x['missed']:8d}{x['false_alarms']:7d}")
        return "\n".join([*lines, *([f"left out: {lost} episodes in which the {self['against']} itself gives NaN or infinity"] if lost else []),
                          "Distinct starts count record and time pairs that reach the horizon. All horizons share the starts drawn for the longest.",
                          "No change holds readings fixed and uses the mean reward over all retained validation steps in the group.",
                          "Error is the RMS reading error in units of the inside spread. Reward is mean absolute error in the summed reward.",
                          "failures: recorded early ends or broken limits, predicted: those of the surrogate, drawn with its own probability. Outside uses actions held at their extremes"
                          + (", twin parameters 1.5 times as far from nominal" if self["against"] == "twin" else "")])


@full_precision
def check_surrogate(env: str, sur: Surrogate, *, against: str | None = None, policy: Any = None, horizons=(1, 5, 20), episodes: int = 64,
                    seed: int = 1000) -> Report:
    """Compare predictions of the surrogate with new episodes of `against`: "twin" or "plant" (default: what it was fitted to).

    From 16 random moments of every episode the surrogate runs on alone under the recorded actions; each start uses one member. Reported for every horizon:
    the error of the readings and of the summed reward, how many failures there were (early end or broken limit), how many of them the
    surrogate missed and how many it invented. The same twice: `inside`, with the policy of the fit (or `policy`) on new instances, and
    `outside`, with actions held at their extremes and, against the twin, parameters 1.5 times as far from nominal.
    All horizons share draws with replacement from starts that fit the longest horizon.
    "no change" holds the readings fixed and uses the mean reward of all retained validation steps in that group.
    Against the plant the twin starts from the same moments, with its state
    found from the readings and its nominal parameters. That costs plant steps, which the report counts. Episodes in which the simulator itself
    gives NaN or infinity, possible with parameters that far out, are left out and counted.
    """
    against = against or sur.info.get("data") or "twin"
    if against not in ("twin", "plant"):
        raise ValueError("against must be 'twin' or 'plant'")
    if env != sur.env:
        raise ValueError(f"the surrogate was made for {sur.env!r}")
    if sur.params is None:
        raise ValueError("the network has no weights yet")
    if isinstance(sur.net, _Own) and sur.net._reset is not None and sur.net._encode is None:
        raise ValueError("checking a network with its own reset needs encode to start from readings")
    if policy is None:
        policy = sur.info.get("policy", "random")
        if policy == "own" or isinstance(policy, dict) and any(k.startswith("Policy(") for k in policy):
            raise ValueError("the surrogate was fitted to data of a policy of your own: pass policy=")
    task, net = _Task(_pair(env, sur.obs)), sur.net
    cfg = SurrogateConfig(hold=sur.info.get("hold", 5), noise=sur.info.get("noise", 0.3))
    if episodes < 1 or len(horizons) == 0 or min(horizons) < 1:
        raise ValueError("episodes and horizons must be positive")
    longest, length = max(horizons), task.steps
    if longest > length:
        raise ValueError(f"an episode has {length} steps")
    if min(horizons) < longest and length - longest + 1 < 16:
        warnings.warn(f"Horizon {longest} leaves only {length - longest + 1} distinct start times per record for shorter horizons. "
                      "Check shorter horizons separately for more starts.", stacklevel=2)
    keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), 0xC4EC), 6)
    nominal = planners.nominal_params(task.pair)

    def wide(key):
        far = lambda x, m: (m + 1.5 * (x - m)).astype(x.dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x
        return jax.tree.map(far, task.pair.twin_sample(key), nominal)
    out = Report(env=env, against=against, fit_id=sur.info.get("fit_id"), horizons=list(horizons), episodes=episodes)
    unit = None
    for i, where in enumerate(("inside", "outside")):
        act = _behaviour(env, policy if i == 0 else "random", cfg, episodes, extreme=i == 1)
        keep = against == "twin" and net.from_twin_state and not isinstance(net, _Residual)
        rec = _record(task, against, act, episodes, length, keys[2 * i], sample=wide if i else None, keep_state=keep)
        finite = np.isfinite(np.asarray(rec.reward)).all(0) & np.isfinite(np.asarray(rec.next_obs)).all((0, 2)) & np.isfinite(np.asarray(rec.obs)).all((0, 2))
        good = np.flatnonzero(finite)                       # far from nominal the simulator itself may have no answer
        if not len(good):
            raise ValueError(f"no episode of the {against} has finite readings and rewards ({where})")
        out[where + "_dropped"] = episodes - len(good)
        if against == "plant" or isinstance(net, _Residual):
            try:
                rec = _follow(task, rec, keys[2 * i + 1])
            except ValueError:
                if net.from_twin_state:
                    raise
        if unit is None:
            unit = jnp.std(rec.obs[:, good], (0, 1))
            unit = jnp.where(unit > 1e-8, unit, 1.0)
        t = jax.random.randint(keys[4], (16, len(good)), 0, length - longest + 1).ravel()
        n = jnp.asarray(np.tile(good, 16))
        ks = jax.random.split(keys[5], len(t))
        out[where] = {"surrogate": _errors(rec, t, n, unit, horizons, *_run(task, sur, rec, t, n, ks, longest))}
        if against == "plant" and rec.state is not None:
            out[where]["twin"] = _errors(rec, t, n, unit, horizons, *_run(task, None, rec, t, n, ks, longest))
        still = jnp.broadcast_to(rec.obs[t, n][:, None], (len(t), longest, task.n_obs))
        none = jnp.zeros((len(t), longest), bool)
        out[where]["no change"] = _errors(rec, t, n, unit, horizons, still, jnp.broadcast_to(jnp.mean(rec.reward[:, good]), none.shape), none)
    total = 2 * episodes * length
    out["plant_steps"], out["twin_steps"] = (total, 0) if against == "plant" else (0, total)
    return out


def _run(task, sur, rec, t, n, keys, steps):
    """Replay the actions from the same starts, freezing each prediction at its own end."""
    model = task.twin if sur is None else ContinuousAction(SurrogateEnv(sur, task.pair))
    env = FreezeDone(model)

    def one(t, n, k, i, rec):
        twin = None if rec.state is None else jax.tree.map(lambda x: x[t, n], rec.state)
        if sur is None:
            state, params = twin
        else:
            net = sur.net
            inner = net.build(sur._member(i), _window(rec, t, n, net.history), twin)
            state, params = SurrogateState(inner, t - rec.start[t, n], i), None

        def body(s, x):
            u, key = x
            s, o, r, d, info = env.step(s, u, key, params)
            bad = (d & ~info["truncated"]) | jnp.any(jnp.asarray([info["violations"][k] for k in task.limits], bool))
            return s, (task.flat(o), r, bad & ~info["frozen"])

        initial = FreezeDoneState(state, task.unflat(rec.obs[t, n]), jnp.bool_(False))
        u = jax.lax.dynamic_slice_in_dim(rec.act[:, n], t, steps)
        return jax.lax.scan(body, initial, (u, jax.random.split(k, steps)))[1]

    members = 1 if sur is None else sur.members
    return jax.jit(jax.vmap(one, (0, 0, 0, 0, None)))(t, n, keys, jnp.arange(len(t)) % members, rec)


def _errors(rec, t, n, unit, horizons, obs, reward, bad) -> dict:
    """Errors of predictions [starts, steps, ...]; starts whose episode ends on the way count for failures, not for the error of the readings."""
    at = np.asarray(t)[:, None] + np.arange(obs.shape[1])
    who = np.asarray(n)[:, None]
    get = lambda x: np.asarray(x)[at, who]
    over, true_bad = get(rec.over), get(rec.term) | get(rec.limits).any(-1)
    alive = np.cumsum(over, 1) - over == 0                                       # the episode still ran when this step was taken
    err, r_err = (np.asarray(obs) - get(rec.next_obs)) / np.asarray(unit), np.asarray(reward) - get(rec.reward)
    true_bad, bad = true_bad & alive, np.asarray(bad, bool) & alive
    out = {}
    for h in horizons:
        ok = alive[:, h - 1]
        a, b = true_bad[:, :h].any(1), bad[:, :h].any(1)
        distinct = len(set(zip(np.asarray(n)[ok].tolist(), np.asarray(t)[ok].tolist())))
        out[h] = {"distinct_starts": distinct, "error": float(np.sqrt(np.mean(np.square(err[ok, h - 1])))) if ok.any() else float("nan"),
                  "reward_error": float(np.mean(np.abs(r_err[ok, :h].sum(1)))) if ok.any() else float("nan"),
                  "starts": len(ok), "failures": int(a.sum()), "predicted": int(b.sum()), "missed": int((a & ~b).sum()), "clean": int((~a).sum()), "false_alarms": int((b & ~a).sum())}
    return out

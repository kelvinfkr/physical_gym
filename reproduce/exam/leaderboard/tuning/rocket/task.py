# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Booster features, ignition commands and corrections of the guidance rule."""
from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import physical_gym as pg
from physical_gym.core import spaces as S
from physical_gym.core.env import Env, Wrapper, tree_where
from physical_gym.core.rollout import Policy
from physical_gym.mbrl.plant import PUBLIC_INFO_KEYS, ContinuousAction, Plant, Sealed, _open
from physical_gym.mbrl.scenarios import Pair

GAMMA, GAMMA_ALT, REWARD_SCALE = 0.9995, 0.999, 0.1
PLANT, TWIN = "rocket-landing-v1", "rocket-landing-twin-v2"
PERIODS = 1500


class TaskState(NamedTuple):
    env: Any
    obs: Any
    rule: Any            # memory of the rule, () without residual
    clock: jax.Array     # control periods since reset
    base: jax.Array      # rule action for the current observation, in [-1, 1]


def _ms(x, scales):
    return jnp.concatenate([jnp.tanh(jnp.atleast_1d(x) / s) for s in scales], -1)


def features(o, sd=None):
    """Observation dictionary of ONE environment -> vector."""
    from physical_gym.envs.rocket_landing import jax_core as jc
    from physical_gym.envs.rocket_landing.estimator import sounding_wind
    p, v, h = o["nav_pos"], o["nav_vel"], o["height"]
    rot = jc.quat_to_mat(o["attitude"])
    zb = rot[:, 2]
    sink = jnp.maximum(-v[2], 0.5)
    tgo = jnp.clip(jnp.maximum(h, 0.0) / sink, 0.0, 100.0)
    wind = sounding_wind(o["sounding"], jnp.maximum(p[2], 0.0))
    speed = jnp.sqrt(jnp.sum(v ** 2)) + 1e-3
    lit = o["engine"]
    parts = [
        _ms(p[:2], (5.0, 50.0, 500.0, 5000.0)), _ms(h, (3.0, 30.0, 300.0, 3000.0, 30000.0)),
        _ms(v[:2], (1.0, 10.0, 100.0)), _ms(v[2], (3.0, 30.0, 300.0)),
        _ms(p[:2] + v[:2] * tgo, (10.0, 100.0, 1000.0)), _ms(tgo, (2.0, 10.0, 50.0)),
        # stopping demand v^2 / 2h, the quantity that decides on ignition and throttle
        _ms(v[2] ** 2 / (2.0 * jnp.maximum(h, 1.0)), (5.0, 20.0)),
        _ms(zb[:2], (0.03, 0.3)), _ms(zb[:2] + v[:2] / speed, (0.03, 0.3)), rot[:2, 0], rot[:2, 1],
        _ms(o["body_rate"], (0.03, 0.3)), _ms((rot @ o["specific_force"]), (2.0, 20.0)),
        _ms(o["attitude_cmd"][:2] - zb[:2], (0.03,)), _ms(wind, (10.0, 40.0)),
        o["chamber_pressure"][None], o["fin_angle"] * 3.0, o["gimbal_angle"] * 10.0, o["propellant_book"][None] / 5.0 - 1.5,
        lit[None], jnp.tanh(o["burn_time"] / 10.0)[None], o["legs"][None], o["radar_valid"][None],
    ]
    if "belief_mean" in o:
        m, d = o["belief_mean"], o["belief_std"]
        parts += [m[:1] / 5.0 - 1.5, m[1:4] * jnp.array([5.0, 5.0, 50.0]), _ms(m[4:6] - wind, (3.0, 15.0)), _ms(m[6:10], (0.1, 1.0)),
                  d[:1], d[1:4] * jnp.array([10.0, 10.0, 100.0]), d[4:6] / 3.0]
    if "truth" in o:
        parts += [_truth(o["truth"], p, v)]
    return jnp.concatenate([jnp.atleast_1d(x).astype(jnp.float32) for x in parts], -1)


def _truth(t, p, v):
    """Reference column only: what the instruments hide (layout: env._truth)."""
    y, w, k, m = t[:-18], t[-18:-14], t[-14:-10], t[-6:]         # between k and m: the wind profile the sounding is taken from
    return jnp.concatenate([_ms(y[:3] - p, (1.0, 5.0)), _ms(y[3:6] - v, (0.2, 1.0)), y[13:15] / 5000.0, _ms(w[:2], (5.0, 30.0)), _ms(w[2:4], (3.0,)),
                            k * jnp.array([5.0, 5.0, 50.0, 20.0]), jnp.tanh(y[15:24]), _ms(m, (0.02, 0.5))])


class BoosterTask(Env):
    log_likelihood = None

    def __init__(self, env, *, use_features=True, repeat=1, ignite_map=0.0, residual=None, base="rule_twin", reward_scale=1.0):
        self.env, self.repeat, self.ignite_map = env, int(repeat), float(ignite_map)
        self.use_features, self.reward_scale = use_features, float(reward_scale)
        self.residual = None if residual is None else np.broadcast_to(np.asarray(residual, np.float32), (4,))
        self.name, self.dt_s, self.obs_level = env.name, env.dt_s * self.repeat, env.obs_level
        self.obs_levels, self.act_dim = env.obs_levels, 4
        self.residual_input = True    # False: the action is the booster's own although the rule runs along (``ReadRule``)
        self.shaping = None           # discount per decision, or None
        self.differentiable = getattr(env, "differentiable", False)
        self.max_steps = math.ceil(PERIODS / self.repeat)
        from physical_gym.envs.rocket_landing import jax_core, policies
        self._pol, self.base = policies, base
        self.gains, self.tables = {
            "rule_twin": (policies.TWIN_GAINS, jax_core.TWIN), "rule": (policies.RuleGains(), jax_core.PLANT),
            "rule_twin_cem": (policies.TWIN_GAINS_CEM, jax_core.TWIN), "rule_cem": (policies.GAINS_CEM, jax_core.PLANT),
            "rule_twin_over_cap": (policies.TWIN_GAINS_OVER_CAP, jax_core.TWIN), "rule_over_cap": (policies.GAINS_OVER_CAP, jax_core.PLANT)}[base]
        b = env.action_space(None)
        self._mid, self._half = 0.5 * (b.low + b.high), 0.5 * (b.high - b.low)
        shape = jax.eval_shape(lambda k: self.reset(k, env.default_params())[1], jax.random.PRNGKey(0)).shape
        self._space = S.Box(-np.inf, np.inf, shape)

    # -- Env
    def default_params(self):
        return self.env.default_params()

    def sample_params(self, key):
        return self.env.sample_params(key)

    def observation_space(self, params=None):
        return self._space

    def action_space(self, params=None):
        return S.Box(-1.0, 1.0, (4,))

    def privileged(self, state, params):
        return self.env.privileged(state.env, params)

    def training_potential(self, state, params=None):
        """The environment's potential, for ``runs.shaping`` (which passes the state; only the instruments in it are used)."""
        return self.env.training_potential(state.obs)

    # -- pieces, batched
    def _rule(self, carry, obs):
        if self.residual is None:
            return carry, jnp.zeros((obs["height"].shape[0], 4))
        any_due = jnp.any(self._pol.refresh_due(carry))          # saves the computation when no flight is due; each flight still follows its own clock
        a, carry = jax.vmap(lambda c, o, r: self._pol.rule_act(self.env.p.veh, self.env.p.plat, self.gains, c, o, r, self.tables), (0, 0, None))(carry, obs, any_due)
        return carry, jnp.clip((a - self._mid) / self._half, -1.0, 1.0)

    def _see(self, st: TaskState):
        if self.use_features:
            f = jax.vmap(features)(st.obs)
        else:
            f = jnp.concatenate([x.reshape(x.shape[0], -1) for _, x in sorted(st.obs.items())], -1)
        if self.residual is not None:
            c = st.rule
            f = jnp.concatenate([f, st.base, _ms_b(c.miss, (3.0, 30.0, 300.0)), jnp.tanh(c.est.wind / 10.0), 5.0 * (c.est.k_acc - 1.0)[:, None],
                                 20.0 * (c.est.k_thr - 1.0)[:, None]], -1)
        return f

    def _physical(self, u, st: TaskState):
        u = jnp.clip(jnp.asarray(u, jnp.float32), -1.0, 1.0)
        if self.residual is not None and self.residual_input:
            u = jnp.clip(st.base + self.residual * u, -1.0, 1.0)
        elif self.residual is None and self.ignite_map > 0:
            at = self.ignite_map * (1.0 + u[:, 3])
            if getattr(self.env, "smooth", False):       # it ignites where the request crosses zero between two decisions, so there the request keeps its size
                ask = jnp.clip((at - st.obs["height"]) / self.ignite_map, -1.0, 1.0)
            else:
                ask = jnp.where(st.obs["height"] < at, 1.0, -1.0)
            u = u.at[:, 3].set(ask)
        return self._mid + self._half * u

    def reset_batch(self, keys, params, batched_params=False):
        s, o = jax.vmap(self.env.reset, in_axes=(0, 0 if batched_params else None))(keys, params)
        n = keys.shape[0]
        clock = jnp.zeros(n, jnp.int32)
        rule = () if self.residual is None else jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + x.shape), self._pol.rule_init())
        rule, base = self._rule(rule, o)
        st = TaskState(s, o, rule, clock, base)
        return st, self._see(st)

    def step_batch(self, st, u, keys, params, batched_params=False):
        n = keys.shape[0]
        step = jax.vmap(self.env.step, in_axes=(0, 0, 0, 0 if batched_params else None))

        def body(c, i):
            st, done, out = c
            ks = keys if self.repeat == 1 else jax.vmap(lambda k: jax.random.fold_in(k, i))(keys)       # one period: the noise of the bare environment
            s1, o1, r, d, info = step(st.env, self._physical(u, st), ks, params)
            clock = st.clock + 1
            rule, base = self._rule(st.rule, o1)
            new = (TaskState(s1, o1, rule, clock, base), d, dict(info, reward=r, costs=info["costs"], violations=info["violations"]))
            if out is None:
                return new, None
            keep = tree_where(done, (st, done), new[:2])
            old, now = out, new[2]
            merged = tree_where(done, old, dict(now, reward=old["reward"] + r, costs=jax.tree.map(jnp.add, old["costs"], now["costs"]),
                                                violations=jax.tree.map(jnp.logical_or, old["violations"], now["violations"])))
            return (*keep, merged), None

        before = st.obs
        c, _ = body((st, jnp.zeros(n, bool), None), 0)
        if self.repeat > 1:
            c, _ = jax.lax.scan(body, c, jnp.arange(1, self.repeat))
        st, done, info = c
        r = info.pop("reward")
        info["raw_reward"] = r * self.reward_scale          # for the scorer; not a public key, learners never see it
        if self.shaping is not None:
            r = r + self.shaping * jnp.where(done, 0.0, jax.vmap(self.env.training_potential)(st.obs)) - jax.vmap(self.env.training_potential)(before)
        r = r * self.reward_scale
        return st, self._see(st), r, done, info

    # -- one environment
    def reset(self, key, params):
        one = lambda t: jax.tree.map(lambda x: x[0], t)
        return one(self.reset_batch(key[None], params))

    def step(self, state, action, key, params):
        up, one = (lambda t: jax.tree.map(lambda x: x[None], t)), (lambda t: jax.tree.map(lambda x: x[0], t))
        return one(self.step_batch(up(state), up(jnp.asarray(action)), key[None], params))


def _ms_b(x, scales):
    return jnp.concatenate([jnp.tanh(x / s) for s in scales], -1)


class BatchPlant(Plant):
    """``Plant`` (sealed state, public info only) that keeps the batched step of the task."""

    def step_batch(self, state, actions, keys, params=None, batched_params=False):
        ns, obs, r, d, info = self._batch(state, actions, keys)
        return ns, obs, r, d, {k: info[k] for k in PUBLIC_INFO_KEYS if k in info}

    def _batch(self, state, actions, keys):
        s, inst = _open(state)
        ns, obs, r, d, info = self._env.step_batch(s, actions, keys, inst, True)
        return Sealed((ns, inst)), obs, r, d, info

    # scoring uses the environment reward even with shaping
    def scored_step(self, state, action, key):
        ns, obs, _, d, info = self._scored(state, action, key)
        return ns, obs, info["raw_reward"], d, info


def make_pair(obs="sensors", gamma=GAMMA, reward_scale=REWARD_SCALE, twin_kw=None, **kw) -> Pair:
    """The plant pays the raw reward; learners multiply by ``pair.reward_scale``."""
    plant = BoosterTask(pg.make(PLANT, obs=obs)[0].core, **kw)
    twin = BoosterTask(pg.make(TWIN, obs=obs, **(twin_kw or {}))[0].core, **kw)
    from physical_gym.envs.rocket_landing import MISMATCH
    return Pair(PLANT, BatchPlant(plant, plant.sample_params, allow_oracle=obs == "full"), twin, twin.sample_params, MISMATCH,
                lambda i: i["violations"], True, gamma ** plant.repeat, plant.max_steps, reward_scale)


class ReadRule(Wrapper):
    """For ``mbrl.residual.ResidualEnv``: the learner's features and, in their own field, the action of the rule that runs (with its memory) inside
    the task; the action is the booster's own in [-1, 1].  "The rule" of this view reads that field."""

    def _show(self, st, obs):
        return {"features": obs, "rule_action": st.base}

    def observation_space(self, params=None):
        return S.Dict({"features": self.env.observation_space(params), "rule_action": S.Box(-1.0, 1.0, (4,))})

    def reset(self, key, params=None):
        s, o = self.env.reset(key, params)
        return s, self._show(s, o)

    def step(self, state, action, key, params=None):
        s, o, r, d, info = self.env.step(state, action, key, params)
        return s, self._show(s, o), r, d, info

    def baselines(self):
        return {"rule": Policy(lambda pp, c, o, first, key: (o["rule_action"], c), lambda n: ())}


def make_task(obs="sensors", algo=None, corrects_rule=False):
    """The booster as ``runs.tune`` and ``runs.confirm`` expect it, with one decision every control period (the learners have ``action_repeat``).
    ``corrects_rule``: for learners that add a correction to ``rule``.  Rules and other finished policies run on ``raw_plant``."""
    from reproduce.exam.leaderboard.tasks import Task
    kw = dict(residual=1.0, base="rule") if corrects_rule else dict(ignite_map=3000.0)
    pair = make_pair(obs, **kw)            # SHAC trains in a copy of the twin with smoothed costs (``mbrl.scenarios.smooth_costs``); settings are chosen on the costs of the environment
    raw = make_pair(obs)
    if corrects_rule:
        def view(e):
            e.residual_input = False
            return ContinuousAction(ReadRule(e))
        twin = view(pair.twin)
        pair = pair._replace(plant=Plant(view(pair.plant._env), pair.plant._sample, allow_oracle=obs == "full"), twin=twin, twin_sample=pair.twin_sample)

    class BoosterRuns(Task):
        raw_plant = property(lambda self: Plant(raw.plant._env.env, raw.plant._sample, allow_oracle=obs == "full"))
        raw_twin = property(lambda self: Plant(raw.twin.env, raw.twin_sample, allow_oracle=obs == "full"))
    return BoosterRuns(pair, obs, pg.baselines(PLANT), {},
                       gamma={"default": GAMMA, "alternative": GAMMA_ALT, "source": "declared by the environment", "reason": "0.9995 and 0.999 per control period of 0.1 s"})

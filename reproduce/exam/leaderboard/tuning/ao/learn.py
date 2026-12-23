# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Training programs and search spaces for the two mirrors."""
from __future__ import annotations

import dataclasses
import importlib
import json

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core import spaces as S
from physical_gym.core.env import Env
from reproduce.exam.leaderboard.learners import planner_steps, policy_of
from physical_gym.leaderboard.protocol import instance_keys, rules_to_beat
from physical_gym.leaderboard.violations import count, share
from physical_gym.mbrl.plant import Plant
from physical_gym.mbrl.scenarios import Pair
from physical_gym.train.spaces_util import ObsFlattener

_WIDE = dict(lr=("log", 1e-5, 3e-3), gae_lambda=("u", 0.7, 0.98), gamma=[0.5, 0.8, 0.9, 0.97], ent_coef=("log", 1e-7, 1e-3), clip_eps=("log", 0.1, 0.8), num_epochs=[1, 3, 10],
             init_log_std=[-0.5, -1.5, -2.5, -3.5], norm_obs=[True, False], num_steps=[16, 64])
G = [0.99, 0.97]                              # the two discounts the environment declares; no others
SPACES = {                                    # ("log"|"u", low, high) or a list of choices
    "ppo": dict(lr=("log", 1e-5, 3e-3), gae_lambda=("u", 0.85, 0.995), gamma=G, ent_coef=("log", 1e-6, 1e-2), clip_eps=("log", 0.1, 0.8), num_epochs=[1, 3, 10], init_log_std=[-0.5, -1.0, -2.0]),
    "sac": dict(lr=("log", 1e-4, 5e-3), gamma=G, tau=("log", 2e-3, 5e-2), init_alpha=("log", 1e-3, 1.0), target_entropy_per_dim=("u", -5.0, -0.5)),
    "td3": dict(lr=("log", 1e-4, 5e-3), gamma=G, tau=("log", 2e-3, 5e-2), expl_noise=("log", 0.005, 0.3), target_noise=("log", 0.005, 0.3)),
    "shac": dict(actor_lr=("log", 1e-4, 1e-2), critic_lr=("log", 5e-4, 1e-2), gamma=G, horizon=[16, 32, 64, 128], init_log_std=[-2.0, -4.0]),
    "mbpo": dict(lr=("log", 1e-4, 3e-3), gamma=G, init_alpha=("log", 1e-3, 1.0), real_ratio=[0.05, 0.25, 0.5], updates_per_step=[5, 10, 20], model_lr=("log", 3e-4, 3e-3)),
    "pets": dict(horizon=[2, 3, 5, 10, 25], epochs=[5, 20], lr=("log", 3e-4, 3e-3), propagation=["ts1", "tsinf"], iterations=[5, 8]),
    "tdmpc2": dict(lr=("log", 1e-4, 3e-3), gamma=G, entropy_coef=("log", 1e-5, 1e-2), horizon=[1, 3, 5], min_std=[0.01, 0.05], max_std=[0.2, 0.5, 2.0]),
    "dreamer": dict(lr=("log", 1e-4, 2e-3), gamma=G, entropy=("log", 1e-5, 3e-3), imag_length=[5, 15, 30], train_ratio=[128.0, 512.0]),
}
_PLAN = dict(horizon=[1, 2, 3, 5], init_std=("log", 0.02, 0.5), base=["none", "rule"], residual_scale=("log", 0.05, 1.0), twin_params=["nominal", "prior"], iterations=[3, 5, 8])
SPACES["cem"], SPACES["mppi"] = dict(_PLAN, elites=[10, 20, 40]), dict(_PLAN, temperature=("log", 0.01, 10.0))
for _k in ("rppo", "ppo_dr"):
    SPACES[_k] = SPACES["ppo"]
_PPO = dict(num_envs=128, num_steps=32, num_epochs=4, num_minibatches=8, hidden_dim=256, anneal_lr=True, vf_clip_eps=1e9, center_neg_reward=True)
FIXED = {
    "ppo": _PPO, "ppo_dr": _PPO, "rppo": dict(_PPO, recurrent=True),
    "sac": dict(num_envs=8, grad_steps=1, hidden=256, buffer_size=100_000), "td3": dict(num_envs=8, grad_steps=1, hidden=256, buffer_size=100_000), "shac": dict(num_envs=256, hidden=(256, 256), num_checkpoints=1, critic_warmup=100),
    "mbpo": dict(num_envs=4), "pets": dict(hidden=(200, 200, 200)), "tdmpc2": dict(num_envs=4, mlp_dim=384, latent_dim=128, num_q=2, utd=0.25, temperature=0.5), "dreamer": dict(),
    "cem": dict(samples=256, particles=4), "mppi": dict(samples=256, particles=4),
}


def own_space(algo, base):
    """What every search tried beside the settings of the method: share of the action range, frames in the observation, a training reward less the mean of the rule."""
    short = algo in ("ppo", "ppo_dr", "sac", "td3", "shac")
    return {"stack": [1, 5] if short else [1], "scale": [0.02, 0.05, 0.1] if base else [0.1, 0.3, 1.0],
            **({"center": [True, False]} if algo in ("ppo", "ppo_dr", "rppo", "sac", "td3") else {})}


class OnBase(Env):
    """applied action = clip(base(observation) + scale * action). Observation: the flat observation followed by the base action.
    ``base`` None: the scale alone. Works around the sealed plant and around the twin, and is differentiable."""

    step_batch = None

    def __init__(self, inner, env, base, scale, coords=False, stack=1, shift=0.0):
        self.env, self.coords, self.stack, self.shift = env, coords, int(stack), float(shift)
        self.inner, self.scale, self.name, self.dt_s, self.act_dim = inner, float(scale), inner.name, inner.dt_s, env.act_dim
        self.obs_level = getattr(inner, "obs_level", "sensors")

        self.recompute = False
        self.flat = ObsFlattener(inner.observation_space(inner.default_params()))
        self.dim = jax.eval_shape(lambda: self._flat(jax.tree.map(jnp.zeros_like, inner.observation_space(inner.default_params()).sample(jax.random.PRNGKey(0))))).shape[0]
        self.hist_dim = env.split_obs(jnp.zeros(env.observation_space(env.default_params()).shape))[0].shape[0] + self.act_dim
        if base == "lqg":
            from physical_gym.envs.adaptive_optics.lqg import tuned
            self.base = tuned(env)                                                              # its settings were chosen on the twin
        else:
            self.base = env.baselines()[{"polc": "rule"}.get(base, base)] if base else None

    def default_params(self):
        return self.inner.default_params()

    def observation_space(self, params=None):
        return S.Box(-jnp.inf, jnp.inf, (self.dim + (self.stack - 1) * self.hist_dim + (self.act_dim if self.base else 0),))

    def action_space(self, params=None):
        return S.Box(-1.0, 1.0, (self.act_dim,))

    def _flat(self, obs):
        """The observation as a vector; with ``coords`` after an invertible linear map that takes the differences of nearly equal channels."""
        if not self.coords:
            return self.flat(obs)
        d = obs if isinstance(obs, dict) else {"sensors": obs}
        full, sc = self.env.n_modes is None, jnp.asarray(self.env.act_scale, jnp.float32)
        y, c, c1 = self.env.split_obs(d["sensors"])
        out = [y / (1.0 if full else sc), c, (c - c1) / sc]
        if "belief_mean" in d:
            k = d["belief_mean"].shape[-1] // 2
            m = c @ jnp.asarray(np.linalg.inv(self.env.V).T[:, :k], jnp.float32) if full else c                       # the command as mode amplitudes
            now, ahead = d["belief_mean"][:k], d["belief_mean"][k:]
            unit = jnp.asarray(self.env.mode_sd[:k], jnp.float32)
            out += [(ahead + m) / unit, (ahead - now) / unit] + [d[q].ravel() for q in sorted(d) if q not in ("sensors", "belief_mean")]
        return jnp.concatenate(out)

    def _frame(self, obs):
        y, c, c1 = self.env.split_obs(obs["sensors"] if isinstance(obs, dict) else obs)
        if not self.coords:
            return jnp.concatenate([y, c])                                                       # as observed
        sc = jnp.asarray(self.env.act_scale, jnp.float32)
        return jnp.concatenate([y / (1.0 if self.env.n_modes is None else sc), (c - c1) / sc])

    def _see(self, obs, hist, mem, first):
        """(observation, base action, frames for the next step, memory of the base)."""
        o, b, f = jnp.concatenate([self._flat(obs), hist.ravel()]), jnp.zeros(self.act_dim), self._frame(obs)
        hist = jnp.concatenate([f[None], hist])[:self.stack - 1]
        if self.base is None:
            return o, b, hist, mem
        raw = obs["sensors"] if isinstance(obs, dict) else obs
        b, mem = self.base.apply(None, mem, raw[None], jnp.full(1, first), None)
        return jnp.concatenate([o, b[0]]), b[0], hist, mem

    def reset(self, key, params=None):
        s, obs = self.inner.reset(key, params)
        o, b, h, m = self._see(obs, jnp.tile(self._frame(obs), (self.stack - 1, 1)), self.base.init_carry(1) if self.base else (), True)
        return (s, b, h, m), o

    def _step(self, fn, state, action, key, *p):
        s, obs, r, d, info = fn(state[0], jnp.clip(state[1] + self.scale * action, -1.0, 1.0), key, *p)
        o, b, h, m = self._see(obs, state[2], state[3], False)
        return (s, b, h, m), o, r - self.shift, d, info

    def step(self, state, action, key, params=None):
        if not self.recompute:
            return self._step(self.inner.step, state, action, key, params)
        return jax.checkpoint(lambda s, a, k: self._step(self.inner.step, s, a, k, params))(state, action, key)

    def scored_step(self, state, action, key):
        return self._step(self.inner.scored_step, state, action, key)


def wrapped(pair, raw_p, raw_t, base=None, scale=1.0, coords=False, stack=1, shift=0.0) -> Pair:
    """``pair`` as the learners see it; unchanged with the default arguments."""
    if not (base or coords or stack > 1 or shift or scale != 1.0):
        return pair
    return pair._replace(plant=OnBase(pair.plant, raw_p, base, scale, coords, stack, shift), twin=OnBase(pair.twin, raw_t, base, scale, coords, stack, shift))


# ---- one entry per family: (pair, configs, steps, seeds) -> [(policy, params, plant steps, twin steps, curve)]
def _slim(x, y, n=40):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    b = np.array_split(np.arange(len(x)), min(n, len(x))) if len(x) else []
    return {"step": [int(x[i[-1]]) for i in b], "return": [round(float(y[i].mean()), 1) for i in b]}


def _at(tree, i):
    return jax.tree.map(lambda a: a[i], tree)


def _ppo(pair, configs, steps, seeds, twin=False):
    from reproduce.exam.train.ppo import PPOConfig, make_ppo
    env = Plant(pair.twin, pair.twin_sample, allow_oracle=True) if twin else pair.plant
    cfg = PPOConfig(total_timesteps=int(steps), **{k: v for k, v in configs[0].items() if k not in TRACED["ppo"]})
    prog = make_ppo(env, (), cfg)

    def one(key, h):
        with jax.ensure_compile_time_eval():
            train = make_ppo(env, (), dataclasses.replace(cfg, **h)).train
        return train((), key)
    h = {k: jnp.asarray([c.get(k, getattr(cfg, k)) for c in configs], jnp.float32) for k in TRACED["ppo"]}
    pp, m = jax.device_get(jax.jit(jax.vmap(one))(jnp.stack([jax.random.PRNGKey(s) for s in seeds]), h))
    pol, n = prog.agent.make_policy(deterministic=True), prog.num_updates * prog.steps_per_update
    x = np.arange(1, prog.num_updates + 1) * prog.steps_per_update
    return [(pol, _at(pp, i), 0 if twin else n, n if twin else 0, _slim(x, np.where(m.completed_episodes[i] > 0, m.mean_return[i], np.nan))) for i in range(len(seeds))]


def _offpolicy(which):
    def train(pair, configs, steps, seeds):
        mod = importlib.import_module(f"reproduce.exam.train.{which}")
        Config, fn = (mod.SACConfig, mod.train_sac) if which == "sac" else (mod.TD3Config, mod.train_td3)
        static = {k: v for k, v in configs[0].items() if k not in TRACED[which]}
        out = fn(pair.plant, (), Config(total_steps=int(steps), **static), [int(s) for s in seeds], [{k: v for k, v in c.items() if k in TRACED[which]} for c in configs])
        pp = jax.device_get(out[1])
        return [(out[0], _at(pp, i), out[2]["env_steps"], 0, _slim(out[2]["episodes"][i]["env_step"], out[2]["episodes"][i]["return"])) for i in range(len(seeds))]
    return train


def _shac(pair, configs, steps, seeds):
    from reproduce.exam.mbrl import shac as M
    setting = {**FIXED["shac"], **configs[0]}
    base = M.resolve(M.SHACConfig(twin_steps=int(steps), **{k: v for k, v in setting.items() if k not in TRACED["shac"]}))

    def one(key, h):
        h = dict(h)
        p = pair._replace(gamma=h.pop("gamma"))
        return M.train_shac(p, dataclasses.replace(base, **h), key)[::2]
    h = {k: jnp.asarray([c[k] for c in configs], jnp.float32) for k in TRACED["shac"]}
    keys, run = jnp.stack([jax.random.PRNGKey(s) for s in seeds]), jax.jit(jax.vmap(one))
    most = 2 if getattr(pair.twin, "recompute", False) else len(seeds)
    parts = [jax.device_get(run(keys[i:i + most], {k: v[i:i + most] for k, v in h.items()})) for i in range(0, len(seeds), most)]
    pp, m = jax.tree.map(lambda *x: np.concatenate(x), *parts)
    x = np.arange(1, base.iterations + 1) * base.num_envs * base.horizon
    out = []
    for i in range(len(seeds)):
        c = _slim(x, 1000 * m["mean_step_reward"][i])                                      # in the twin, 1000 x mean reward per step
        c["nonfinite_gradient_share"] = float(1 - np.mean(m["grad_finite"][i]))
        out.append((policy_of(pair, *M.make_act(pair, base), _at(pp, i)), _at(pp, i), 0, int(x[-1]), c))
    return out


def _registry(name):
    def train(pair, configs, steps, seeds):
        from reproduce.exam.runs.learners import all_learners
        runs = all_learners()[name].train(pair, configs, int(steps), [int(s) for s in seeds])
        return [(r.policy, r.policy_params, r.plant_steps, r.twin_steps, {**_slim(r.curve["step"], r.curve["return"]), "model_steps": r.model_steps}) for r in runs]
    return train


def _planner(kind):
    """Sampling MPC in the twin; nothing is learned. The twin steps are those of the search over one episode."""
    def train(pair, configs, steps, seeds):
        from physical_gym.core.rollout import Policy
        from reproduce.exam.mbrl.planners import Config, _make_loop, train as twin_parameters
        cfg = Config(planner=kind, **configs[0])
        raw = pair.twin.env.unwrapped
        raw.estimator = lambda params=None, _f=type(raw).estimator, **kw: _f(raw, None, **kw)       # the estimator has its prior centres built in and refuses parameters
        pp = twin_parameters(pair, cfg, jax.random.PRNGKey(int(seeds[0])), 0)[0]
        memory, act = _make_loop(pair, cfg)[:2]
        pol = Policy(lambda pp, c, obs, first, key: act(pp, c, obs, first, key), lambda n: jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), memory))
        per = planner_steps(cfg)
        decisions = (pair.episode_steps + cfg.hold - 1) // cfg.hold
        return [(pol, jax.device_get(pp), 0, decisions * per, {**_slim([], []), "twin_steps_per_decision": per})] * len(seeds)
    return train


TRACED = {"ppo": ("lr", "gamma", "gae_lambda", "ent_coef", "clip_eps"), "sac": ("lr", "gamma", "tau", "init_alpha", "target_entropy_per_dim"),
          "td3": ("lr", "gamma", "tau", "expl_noise", "target_noise"), "shac": ("actor_lr", "critic_lr", "gamma")}
TRAIN = {"ppo": _ppo, "rppo": _ppo, "ppo_dr": lambda *a: _ppo(*a, twin=True), "sac": _offpolicy("sac"), "td3": _offpolicy("td3"),
         "shac": _shac, **{k: _registry(k) for k in ("mbpo", "pets", "tdmpc2", "dreamer")}, "cem": _planner("icem"), "mppi": _planner("mppi")}


def draw(rng, space, best=None):
    x, c = {}, best[rng.integers(len(best))] if best else None
    for k, r in space.items():
        if isinstance(r, list):
            x[k] = r[rng.integers(len(r))] if c is None or rng.random() < 0.25 else c[k]
            continue
        f, g = (np.log, np.exp) if r[0] == "log" else (float, float)
        lo, hi = f(r[1]), f(r[2])
        x[k] = float(f"{g(rng.uniform(lo, hi) if c is None else np.clip(f(c[k]) + 0.3 * (hi - lo) * rng.uniform(-0.5, 0.5), lo, hi)):.3g}")
    return x


def _violations(episodes):
    return count([(e["stroke_frame"] > 0) | (e["sensor_frame"] > 0) for e in episodes])


def _stage(task, entry, configs, steps, seeds, keys):
    """Train settings that share static arguments in batches of at most 24 runs."""
    from .common import rollout
    from .task import OWN, mirror

    algo, base = entry
    traced = TRACED.get({"rppo": "ppo", "ppo_dr": "ppo"}.get(algo, algo), ())
    groups, rows = {}, []
    for c in configs:
        groups.setdefault(repr(sorted((k, v) for k, v in c.items() if k not in traced)), []).append(c)
    per = max(1, 24 // len(seeds))
    for group in groups.values():
        for i in range(0, len(group), per):
            part = group[i:i + per]
            bare = [{k: v for k, v in c.items() if k not in OWN} for c in part for _ in seeds]
            out = TRAIN[algo](mirror(task.pair, base, part[0]), bare, int(steps), seeds * len(part))
            pp = jax.tree.map(lambda *x: np.stack(x), *(o[1] for o in out))
            plant = mirror(task.pair, base, {**part[0], "reward_shift": 0.0}).plant
            eps = rollout(plant, out[0][0], keys, pp, many=True)
            for j, c in enumerate(part):
                mine = eps[j * len(seeds):(j + 1) * len(seeds)]
                bad = [not np.isfinite(e["ret"]).all() for e in mine]
                returns = [-1e9 if b else float(e["ret"].mean()) for e, b in zip(mine, bad)]
                rec = {"setting": c, "returns": returns, "return": float(np.mean(returns))}
                if not any(bad):
                    rec["violated_episodes"] = _violations(mine)
                    rec["violation_episode_rate"] = float(share(rec))
                rows.append(rec)
            print("settings scored", len(rows), flush=True)
    return sorted(rows, key=lambda r: -r["return"])


def search(task, entry, row, steps):
    from ...learners import resolve
    from ...run import settings_from_json
    from ...tasks import load_task
    from .common import rollout, tune_keys
    from .task import config_of

    algo, base = entry
    cfg = resolve(settings_from_json(row["config"]), task.gamma)
    space = _WIDE if algo in ("ppo", "rppo") and not base and cfg.get("gamma") in (0.5, 0.8, 0.9) else SPACES[algo]
    space = {**space, **own_space(algo, base)}
    fixed = {**{k: v for k, v in cfg.items() if k not in space and k != "reward_shift"}, **{k: v for k, v in FIXED[algo].items() if k == "center_neg_reward"}}
    sensors = load_task(task.name)
    shift = float(rollout(sensors.pair.plant, sensors.baselines["rule"], tune_keys(64))["ret"].mean()) / 1000
    rows = []
    for rnd, n, seeds in ((1, 24, [11, 12]), (2, 12, [11, 12, 13, 14])):
        rng = np.random.default_rng([21, rnd])
        best = [r["setting"] for r in rows[:4]]
        configs = [config_of(draw(rng, space, best), fixed, shift) for _ in range(n)]
        rows.extend(_stage(task, entry, configs, steps, seeds, tune_keys(64)))
    return {"rows": sorted(rows, key=lambda r: -r["return"]), "steps": steps}


def choose(task, entry, st):
    from ...run import settings_from_json
    from ...tasks import load_task
    from ....runs.confirm import EPISODES, SEED, TOP
    from .common import rollout

    keys = instance_keys(SEED, EPISODES)
    sensors = load_task(task.name)
    rates = []
    for name in rules_to_beat(task.name):
        e = rollout(sensors.pair.plant, sensors.baselines[name], keys)
        rates.append(share({"violated_episodes": _violations([e])}))
    limit = min(rates)
    distinct = {}
    for r in st["rows"]:
        distinct.setdefault(json.dumps(r["setting"], sort_keys=True), r["setting"])
    configs = [settings_from_json(c) for c in list(distinct.values())[:TOP]]
    seeds = [201, 202, 203, 204, 205]
    rows = _stage(task, entry, configs, st["steps"], seeds, keys)

    def rate(r):
        # A run with a non-finite return has no rate. Count every episode as a violation.
        return share({"violation_episode_rate": 1.0, **r}, EPISODES * len(seeds))

    ok = [r for r in rows if rate(r) <= limit]
    # Without a setting that keeps to the limit: the fewest violations, and among equals the one that stood higher in the search, as for the official rows.
    best = max(ok, key=lambda r: r["return"]) if ok else min(rows, key=lambda r: (rate(r), configs.index(r["setting"])))
    return {"best": best["setting"], "best_score": best["return"], "limit": float(limit), "met_limit": bool(ok), "candidates": rows}

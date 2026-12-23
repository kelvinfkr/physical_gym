# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Learners and their search spaces.

A search space maps a setting to ``("log", lo, hi)``, ``("uniform", lo, hi)`` or ``("choice", a, b, ...)``. Settings
that need their own compiled program are listed in ``static``; the random search draws them in blocks to save compile time.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core.env import tree_where
from physical_gym.core.rollout import Policy
from ..leaderboard.learners import Learner, Trained, _curve, _keys, grouped, learners, policy_of, scored_in_twin, shac_refusal
from ..leaderboard.episodes import LoggedVecPlant, training_curves
from physical_gym.leaderboard.protocol import PROTOCOL
from physical_gym.mbrl.plant import Plant
from ..mbrl.train import load_algo


def _seeded(algo: str, twin_only: bool = False):
    """Training entry for a module with ``train_seeds(pair, cfg, keys, budget) -> (params, usage)``."""
    def train(pair, configs, steps, seeds):
        spec, Config, make_act = load_algo(algo)
        mod = importlib.import_module(spec.module)
        names = {f.name for f in dataclasses.fields(Config)}
        if twin_only:                               # the twin episodes behind the tuning score come out of the same budget
            steps = int(steps) - PROTOCOL["twin_score_episodes"] * int(pair.episode_steps)
            if steps <= 0:
                raise ValueError("the twin budget does not even cover the episodes that are scored")
        out: list = [None] * len(seeds)
        traced = [k for k in getattr(mod, "TRACED", None) or getattr(importlib.import_module("reproduce.exam.train.td3"), "TRACED") if all(k in c for c in configs)]
        for c, idx, _ in grouped(configs, traced):
            p = pair._replace(gamma=c.pop("gamma")) if "gamma" in c else pair
            k = int(c.pop("rollout", 0))
            if k:                                   # PPO family: one rollout is ``rollout`` steps over all plants
                c["num_steps"] = max(8, min(k, int(steps) // 10) // c["num_envs"])
            cfg = Config(**c, **({"twin_steps": int(steps)} if twin_only and "twin_steps" in names and "twin_steps" not in c else {}))
            params, used = mod.train_seeds(p, cfg, _keys(seeds, idx), int(steps), [{k: configs[i][k] for k in traced} for i in idx])
            policy = policy_of(p, *make_act(p, used.get("config", cfg)), jax.tree.map(lambda x: x[0], params), spec.flat_obs)
            if twin_only:
                done = scored_in_twin(p, policy, params, int(used["twin_steps"]), len(idx))
            else:
                e, cur, n = used.get("episodes"), used.get("curves"), int(used["real_steps"])
                done = [Trained(policy, jax.device_get(jax.tree.map(lambda x: x[j], params)), n,
                                _curve(e[j]["env_step"], e[j]["return"], np.ones(len(e[j]["return"]))) if e is not None else
                                _curve(cur["train_steps"], np.nan_to_num(np.asarray(cur["mean_return"][j])), np.isfinite(np.asarray(cur["mean_return"][j]))))
                        for j in range(len(idx))]
            for j, i in enumerate(idx):
                out[i] = done[j]
                out[i].extra.setdefault("plan", used.get("plan", {}))
                out[i].extra["twin_steps_training"] = int(used.get("twin_steps", 0))       # without those of the score
                out[i].twin_steps = out[i].twin_steps or int(used.get("twin_steps", 0))
                if "model_check" in used:               # errors of the plain and the corrected twin on held-out episodes
                    out[i].extra["model_check"] = used["model_check"][j]
        return out
    return train


def _twin_residual(pair, configs, steps, seeds):
    """``outcomes="twin"``: the reward of the twin with its mean corrected."""
    return _seeded("twin_residual")(pair, [{**c, "fix_reward": c["outcomes"] == "twin"} for c in configs], steps, seeds)


def _dreamer(pair, configs, steps, seeds):
    """Runs that share the shape of the program train in one ``vmap``, also if their scalar settings differ."""
    from ..mbrl import dreamer as mod
    out: list = [None] * len(seeds)
    traced = [k for k in mod.TRACEABLE if k in configs[0]]
    for c, idx, hyper in grouped(configs, traced):
        base = mod.Config(num_checkpoints=1, **c)
        real = LoggedVecPlant(pair.plant, mod.plan(base, int(steps))["num_envs"], int(steps))
        pl, _ = mod.make_program(pair, base, int(steps), real)
        run = lambda key, h: mod.make_program(pair, dataclasses.replace(base, **h), int(steps), real)[1](key)
        params, _, metrics, plant = jax.block_until_ready(jax.jit(jax.vmap(run))(_keys(seeds, idx), hyper))
        used = set(np.asarray(plant.real_steps).ravel().tolist())
        if used != {pl["real_steps"]}:
            raise RuntimeError(f"plant-step ledger mismatch: counted {sorted(used)}, planned {pl['real_steps']}")
        curves, params = training_curves(plant), jax.device_get(params)
        finite = 1.0 - np.asarray(metrics["skipped"]).mean(-1)
        policy = policy_of(pair, *mod.make_act(pair, base), jax.tree.map(lambda x: x[0], params))
        for j, i in enumerate(idx):
            model = pl["gradient_steps"] * base.batch_size * (base.imag_last or base.batch_length) * base.imag_length
            out[i] = Trained(policy, jax.tree.map(lambda x: x[j], params), pl["real_steps"], curves[j], 0, model,
                             {"plan": pl, "finite_gradients": float(finite[j])})
    return out


def held(learner: Learner) -> Learner:
    """The same learner with ``action_repeat``: one decision for that many plant steps (``train/hold.py``)."""
    def train(pair, configs, steps, seeds):
        from ..train.hold import Held, check_hold, hold_policy
        out: list = [None] * len(seeds)
        groups: dict = {}
        for i, c in enumerate(configs):
            k = check_hold(c.get("action_repeat", 1), pair.episode_steps)
            groups.setdefault((k, float(c.get("gamma", pair.gamma)) if k > 1 else None), []).append(i)
        for (k, g), idx in groups.items():
            inner = [{n: v for n, v in configs[i].items() if n != "action_repeat"} for i in idx]
            p = pair
            if k > 1:
                p = pair._replace(plant=Held(pair.plant, k, g), gamma=g ** k)
                inner = [{**c, "gamma": g ** k} for c in inner]
                a = jax.eval_shape(p.plant.action_space(p.plant.default_params()).sample, jax.random.PRNGKey(0))
                example = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), a)
            for i, r in zip(idx, learner.train(p, inner, int(steps) // k, [seeds[i] for i in idx])):
                if k > 1:
                    r.policy, r.plant_steps = hold_policy(r.policy, k, example), r.plant_steps * k
                    r.curve = {**r.curve, "step": (np.asarray(r.curve["step"]) * k).tolist()}
                out[i] = r
        return out
    return dataclasses.replace(learner, train=train, defaults={**learner.defaults, "action_repeat": 1})


def on_rule(learner: Learner, rule: str = "rule") -> Learner:
    """The same learner, but its action is a correction of the environment's rule (``rule``: which version of it):
    ``clip(rule + scale * correction)``. It also sees the rule's action (``mbrl.residual.ResidualEnv``)."""
    def train(pair, configs, steps, seeds):
        from ..mbrl.residual import Config, ResidualEnv
        out: list = [None] * len(seeds)
        by_scale: dict = {}
        for i, c in enumerate(configs):
            by_scale.setdefault(float(c["scale"]), []).append(i)
        for scale, idx in by_scale.items():
            env = ResidualEnv(pair, Config(scale=scale, rule=rule))
            inner = [{k: v for k, v in configs[i].items() if k != "scale"} for i in idx]
            for i, r in zip(idx, learner.train(pair._replace(plant=env), inner, steps, [seeds[i] for i in idx])):
                r.policy = _corrected(env, r.policy)
                out[i] = r
        return out
    return dataclasses.replace(learner, name=f"{learner.name}_on_{rule}", tier="T3", label=learner.label + ({"rule": " on the rule", "rule_over_cap": " on the rule tuned over the limit", "twin_mpc": " on the MPC in the twin"}[rule]), train=train, obs=("sensors",),
                               defaults={**learner.defaults, "scale": 0.3}, deviations=[*learner.deviations, "learns a correction of the environment's rule"])


def _corrected(env, policy: Policy) -> Policy:
    from ..mbrl.planners import carried_out

    def apply(pp, c, obs, first, key):
        mem, inner = c
        k1, k2 = jax.random.split(key)
        n = first.shape[0]
        mem = tree_where(first, jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), env.mem0), mem)
        u0, mem = jax.vmap(env.base)(mem, obs, first, jax.random.split(k1, n))
        a, inner = policy.apply(pp, inner, jnp.concatenate([jax.vmap(env.flat)(obs), u0], -1), first, k2)
        u = jnp.clip(u0 + env.scale * a, -1.0, 1.0)
        return u, (jax.vmap(lambda m, x: carried_out(env.twin, m, x))(mem, u), inner)
    return Policy(apply, lambda n: (jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), env.mem0), policy.init_carry(n)))


def _train_shac_on_rule(pair, configs, steps, seeds):
    """SHAC in the twin, where the policy corrects the environment's rule (``mbrl.shac_residual``). No plant step."""
    from ..leaderboard.learners import SHAC_TRACED
    from ..mbrl import shac, shac_residual as sr
    from physical_gym.mbrl.scenarios import smooth_costs
    pair = pair._replace(twin=smooth_costs(pair.twin, True))
    out: list = [None] * len(seeds)
    steps = int(steps) - PROTOCOL["twin_score_episodes"] * int(pair.episode_steps)
    for c, idx, hyper in grouped(configs, SHAC_TRACED):
        base = shac.resolve(sr.Config(twin_steps=steps, num_checkpoints=1, **c))
        inner = sr.residual_pair(pair, base)

        def one(key, h):
            h = dict(h)
            return shac.train_shac(inner._replace(gamma=h.pop("gamma")), dataclasses.replace(base, **h), key)[::2]

        params, m = jax.jit(jax.vmap(one))(_keys(seeds, idx), hyper)
        policy = policy_of(pair, *sr.make_act(pair, base), params, False)
        done = scored_in_twin(pair, policy, params, base.iterations * base.num_envs * base.horizon, len(idx))
        for j, i in enumerate(idx):
            out[i] = done[j]
            out[i].extra["finite_gradients"] = float(np.mean(m["grad_finite"][j]))
    return out


_NO_CANDIDATES = [{}]
_PPO = dict(rollout=2048, num_envs=8, num_epochs=10, num_minibatches=32, lr=3e-4, gamma="task", gae_lambda=0.95, clip_eps=0.2, ent_coef=0.0,
            hidden_dim=64, anneal_lr=False, norm_obs=True, norm_reward=True, max_grad_norm=0.5)
EXTRA = [
    Learner("td3", "T0", "TD3", "arXiv:1802.09477; settings in train/td3.py",
            dict(num_envs=1, grad_steps=1, lr=3e-4, gamma="task", tau=0.005, expl_noise=0.1, target_noise=0.2, n_step=1, norm_reward=True), [],
            _NO_CANDIDATES, _seeded("td3")),
    Learner("ppo_recurrent", "T0", "PPO with a GRU", "arXiv:1707.06347; settings in mbrl/ppo_recurrent.py",
            dict(_PPO, num_envs=16, num_minibatches=4), ["minibatches are made of whole sequences"], _NO_CANDIDATES, _seeded("ppo_recurrent")),
    Learner("ppo_dr", "T2", "PPO in the randomised twin", "arXiv:1703.06907; arXiv:1710.06537; mbrl/ppo_dr.py",
            dict(num_envs=256, num_steps=64, num_epochs=4, num_minibatches=16, lr=3e-4, gamma="task", ent_coef=0.0, spread=1.0, anneal_lr=True),
            ["PPO instead of an off-policy learner"], _NO_CANDIDATES, _seeded("ppo_dr", twin_only=True), uses_plant=False),
    Learner("twin_residual", "T3", "PPO in the twin plus learned residual", "after CoRL 2018 (own design); mbrl/twin_residual.py",
            dict(num_envs=256, num_steps=64, num_epochs=4, num_minibatches=16, lr=3e-4, gamma="task", gae_lambda=0.95, ent_coef=0.0, anneal_lr=True,
                 twin_steps=4_000_000, on_rule=0.2, init_log_std=-2.5, outcomes="readings"),
            ["all plant steps are data from the perturbed rule; the policy is trained in the corrected twin and corrects the rule"],
            _NO_CANDIDATES, _twin_residual, obs=("sensors",)),
    Learner("ppo_dr_on_rule", "T3", "PPO on the rule in the randomised twin", "arXiv:1710.06537; arXiv:1812.06298; mbrl/ppo_dr.py",
            dict(num_envs=256, num_steps=64, num_epochs=4, num_minibatches=16, lr=3e-4, gamma="task", ent_coef=0.0, spread=1.0, anneal_lr=True,
                 on_rule=0.2, init_log_std=-2.5),
            ["PPO instead of an off-policy learner", "as the row with the corrected twin, without the correction and without plant steps"], _NO_CANDIDATES,
            _seeded("ppo_dr", twin_only=True), uses_plant=False, obs=("sensors",)),
    Learner("shac_on_rule", "T2", "SHAC on the rule (twin only)", "arXiv:2204.07137; arXiv:1812.06298; mbrl/shac_residual.py",
            dict(num_envs=64, horizon=32, actor_lr=3e-4, critic_lr=5e-4, gamma="task", lam=0.95, target_alpha=0.9, init_log_std=-2.0, scale=0.3, base_gradient=True),
            ["learns a correction of the environment's rule by back-propagation through the twin and the rule; twin parameters are drawn anew every episode"],
            _NO_CANDIDATES, _train_shac_on_rule, uses_plant=False, obs=("sensors",), refuse=shac_refusal),
    Learner("shac_on_lqg", "T2", "SHAC on the LQG controller (twin only)", "arXiv:2204.07137; arXiv:1812.06298; mbrl/shac_residual.py",
            dict(num_envs=64, horizon=32, actor_lr=3e-4, critic_lr=5e-4, gamma="task", lam=0.95, target_alpha=0.9, init_log_std=-2.0, scale=0.1, base_gradient=True, base="lqg"),
            ["learns a correction of the environment's LQG controller by back-propagation through the twin, the state estimator and the controller"],
            _NO_CANDIDATES, _train_shac_on_rule, uses_plant=False, obs=("sensors",), refuse=shac_refusal),
]

GAMMA = ("choice", "task", "alternative")
LR = ("log", 3e-5, 1e-2)
CLIP = ("log", 0.1, 0.8)
"""Of the probability ratio; the default stays 0.2. Searched together with the passes over the data, on which the useful range depends."""
_ON_TWIN_RULE = dict(on_rule=("choice", 0.1, 0.2, 0.3, 0.4), init_log_std=("choice", -3.0, -2.5, -2.0), twin_steps=("choice", 2_000_000, 4_000_000, 12_000_000))
"""Corrections of the rule that are trained in the twin: scales of the correction."""
SPACES: dict[str, dict] = {
    "ppo": dict(static=("num_envs", "rollout", "num_epochs", "minibatch_size", "hidden_dim", "history", "init_log_std", "action_repeat", "anneal_lr"),
                lr=LR, gamma=GAMMA, action_repeat=("choice", 1, 2, 5, 10), anneal_lr=("choice", False, True), gae_lambda=("choice", 0.8, 0.9, 0.95, 0.98, 1.0), ent_coef=("log", 1e-5, 3e-2),
                num_envs=("choice", 2, 4, 8, 16, 32, 128), rollout=("choice", 1024, 2048, 4096, 8192, 16384), num_epochs=("choice", 1, 2, 3, 5, 10, 20), minibatch_size=("choice", 64, 256),
                hidden_dim=("choice", 32, 64, 128, 256), history=("choice", 1, 4), init_log_std=("choice", -2.0, -1.0, -0.5, 0.0), clip_eps=CLIP),
    "ppo_recurrent": dict(static=("num_envs", "rollout", "num_epochs", "num_minibatches", "hidden_dim", "init_log_std", "action_repeat", "anneal_lr"), lr=LR, gamma=GAMMA, action_repeat=("choice", 1, 2, 5, 10), anneal_lr=("choice", False, True), gae_lambda=("choice", 0.8, 0.9, 0.95, 0.98, 1.0), ent_coef=("log", 1e-5, 3e-2),
                          num_envs=("choice", 16, 32, 128), rollout=("choice", 2048, 4096, 8192), num_epochs=("choice", 1, 2, 3, 5, 10, 20), num_minibatches=("choice", 4, 8),
                          hidden_dim=("choice", 64, 128, 256), init_log_std=("choice", -2.0, -1.0, -0.5, 0.0), clip_eps=CLIP),
    "sac": dict(static=("grad_steps", "batch_size", "hidden", "history", "num_envs", "action_repeat"),
                lr=LR, gamma=GAMMA, tau=("log", 5e-3, 1e-1), n_step=("choice", 1, 3, 5, 10, 20), action_repeat=("choice", 1, 2, 5, 10), init_alpha=("log", 1e-3, 1.0), target_entropy_per_dim=("uniform", -4.0, 0.0),
                norm_reward=("choice", True, False), noise_corr=("choice", 0.0, 0.5, 0.8, 0.95), grad_steps=("choice", 1, 2, 4), batch_size=("choice", 256, 512), hidden=("choice", 128, 256, 512),
                history=("choice", 1, 4), num_envs=("choice", 1, 4, 16)),
    "td3": dict(static=("num_envs", "grad_steps", "hidden", "policy_delay", "action_repeat"), lr=LR, gamma=GAMMA, tau=("log", 5e-3, 1e-1), n_step=("choice", 1, 3, 5, 10, 20), action_repeat=("choice", 1, 2, 5, 10), expl_noise=("log", 0.02, 0.5), noise_corr=("choice", 0.0, 0.8, 0.95),
                target_noise=("choice", 0.05, 0.1, 0.2), num_envs=("choice", 1, 4, 16), grad_steps=("choice", 1, 2, 4), hidden=("choice", 128, 256, 512), policy_delay=("choice", 1, 2, 4)),
    "residual": dict(static=("num_envs", "scale", "hidden", "policy_delay", "action_repeat"), lr=LR, gamma=GAMMA, tau=("log", 5e-3, 1e-1), n_step=("choice", 1, 3, 5, 10, 20), action_repeat=("choice", 1, 2, 5, 10), expl_noise=("log", 0.02, 0.5), noise_corr=("choice", 0.0, 0.8, 0.95),
                     target_noise=("choice", 0.05, 0.1, 0.2), num_envs=("choice", 1, 4, 16), scale=("choice", 0.05, 0.1, 0.2, 0.3, 0.5, 0.8), hidden=("choice", 128, 256, 512), policy_delay=("choice", 1, 2, 4)),
    "ppo_dr": dict(static=("num_steps", "num_epochs", "hidden_dim", "recurrent", "init_log_std", "anneal_lr"), lr=LR, gamma=GAMMA, anneal_lr=("choice", False, True), gae_lambda=("choice", 0.8, 0.9, 0.95, 0.98, 1.0), ent_coef=("log", 1e-5, 3e-2),
                   num_steps=("choice", 32, 64, 128), num_epochs=("choice", 4, 10), hidden_dim=("choice", 64, 128, 256), recurrent=("choice", False, True),
                   init_log_std=("choice", -2.0, -1.0, -0.5), spread=("choice", 0.5, 1.0, 1.5)),
    "twin_residual": dict(static=("num_steps", "num_epochs", "hidden_dim", "init_log_std", "anneal_lr", *_ON_TWIN_RULE, "outcomes"), lr=LR, gamma=GAMMA, anneal_lr=("choice", False, True),
                          gae_lambda=("choice", 0.8, 0.9, 0.95, 0.98, 1.0), ent_coef=("log", 1e-5, 3e-2), num_steps=("choice", 32, 64, 128), num_epochs=("choice", 4, 10),
                          hidden_dim=("choice", 64, 128, 256), outcomes=("choice", "readings", "twin"), **_ON_TWIN_RULE),
    "shac": dict(static=("num_envs", "horizon", "init_log_std", "critic_iters", "hidden", "lam", "target_alpha", "critic_warmup"),
                 actor_lr=("log", 3e-5, 1e-3), critic_lr=("log", 1e-4, 1e-2), gamma=GAMMA, target_alpha=("choice", 0.0, 0.5, 0.8, 0.9, 0.95), critic_warmup=("choice", 0, 50, 100, 200),
                 num_envs=("choice", 64, 128, 256), horizon=("choice", 16, 32, 64, 128),
                 init_log_std=("choice", -3.0, -2.0, -1.0), critic_iters=("choice", 16, 32),
                 hidden=("choice", (64, 64), (128, 128)), lam=("choice", 0.95, 0.99)),
    "mbpo": dict(static=("updates_per_step", "real_ratio", "rollout_schedule", "epoch_steps"), lr=LR, gamma=GAMMA, init_alpha=("log", 1e-3, 1.0), updates_per_step=("choice", 5, 10, 20), real_ratio=("choice", 0.05, 0.25, 0.5),
                 model_lr=("log", 1e-4, 3e-3), rollout_schedule=("choice", (1, 1, 0, 1), (1, 5, 2, 6), (5, 5, 0, 1)), epoch_steps=("choice", 250, 1000)),
    "pets": dict(static=("propagation", "horizon", "epochs", "iterations", "action_repeat"), lr=("log", 1e-4, 3e-3), propagation=("choice", "ts1", "tsinf"), horizon=("choice", 15, 25, 40, 60), epochs=("choice", 5, 20, 50),
                 iterations=("choice", 5, 8), action_repeat=("choice", 1, 2, 4, 10)),
    "tdmpc2": dict(static=("history", "horizon", "action_repeat", "utd", "mlp_dim"), lr=("log", 5e-5, 5e-3), gamma=GAMMA, entropy_coef=("log", 1e-6, 1e-2), temperature=("log", 0.05, 5.0), history=("choice", 1, 4),
                   horizon=("choice", 2, 3, 5, 8), action_repeat=("choice", 2, 5, 10, 20), utd=("choice", 0.5, 1.0, 2.0, 4.0), mlp_dim=("choice", 256, 512)),
    "dreamer": dict(static=("train_ratio", "imag_length", "action_repeat", "known_clock"), known_clock=("choice", False, True), lr=("log", 5e-5, 2e-3), gamma=GAMMA, entropy=("log", 1e-5, 3e-2),
                    ac_lr=("log", 0.1, 1.0), lr_end=("choice", 0.0, 0.1, 1.0), lam=("choice", 0.9, 0.95, 0.98, 0.995), slow_rate=("log", 2e-3, 0.1),
                    train_ratio=("choice", 128.0, 256.0, 512.0), imag_length=("choice", 8, 15, 30), action_repeat=("choice", 1, 2, 5, 10)),
}


SPACES["shac_on_lqg"] = SPACES["shac_on_rule"] = {**SPACES["shac"], "static": (*SPACES["shac"]["static"], "scale", "base_gradient"), "scale": ("choice", 0.05, 0.1, 0.2, 0.3, 0.5),
                          "base_gradient": ("choice", True, False)}
SPACES["ppo_dr_on_rule"] = {**SPACES["ppo_dr"], "static": (*SPACES["ppo_dr"]["static"], "on_rule"), **{k: v for k, v in _ON_TWIN_RULE.items() if k != "twin_steps"}}
"""Its training in the twin has the two lengths of the protocol, as of every method that never sees the plant."""
for _a in ("ppo", "sac"):
    _s = SPACES[_a]["static"]
    SPACES[_a + "_on_rule"] = {**SPACES[_a], "static": (*_s, "scale"), "scale": ("choice", 0.05, 0.1, 0.2, 0.3, 0.5)}
    SPACES[_a + "_on_rule_over_cap"] = SPACES[_a + "_on_twin_mpc"] = SPACES[_a + "_on_rule"]


_RARE = dict(num_envs=("choice", 16, 64, 256), grad_steps=("choice", 1 / 64, 1 / 16, 1 / 4), batch_size=("choice", 256, 1024, 4096))
SPACES["shac_in_pinn"] = SPACES["shac"]
SPACES["sac_in_pinn"] = SPACES["sac_in_twin"] = {**SPACES["sac"], **_RARE}
SPACES["ppo_in_pinn"] = SPACES["ppo_in_twin"] = {
    **SPACES["ppo"], "num_envs": ("choice", 64, 128, 256), "rollout": ("choice", 8192, 16_384, 32_768), "num_epochs": ("choice", 4, 10), "minibatch_size": ("choice", 512, 1024, 4096)}
"""In a simulator the steps are cheap: SAC gets the ranges for long runs, PPO many environments and the batches of ``ppo_dr``."""


PETS_SMALL = dict(hidden=(200, 200, 200, 200), weight_decay=(2.5e-5, 5e-5, 7.5e-5, 7.5e-5, 1e-4), batch=256, refit_growth=0.1, min_fit_steps=500, num_envs=10, samples=400, elites=40, particles=10,
                  plan_dtype="bfloat16")


def in_pinn(learner: Learner, name: str, network: bool = True) -> Learner:
    """Train or plan in the network, or in the twin for comparison. Keep the observation and reward wrappers."""
    def model(env, pair_name):
        if "env" in env.__dict__:
            out = copy.copy(env)
            out.env = model(env.env, pair_name)
            return out
        from .pinn import network_env
        return network_env(pair_name, env)

    def train(pair, configs, steps, seeds):
        p = pair._replace(twin=model(pair.twin, pair.name)) if network else pair
        if learner.uses_plant:
            p = p._replace(plant=Plant(p.twin, pair.twin_sample, allow_oracle=True))
        runs = learner.train(p, configs, steps, seeds)
        for r in runs:
            n, r.plant_steps, r.twin_steps, r.model_steps = r.plant_steps + r.twin_steps + r.model_steps, 0, 0, 0
            setattr(r, "model_steps" if network else "twin_steps", n)
            if network and "twin_steps_per_decision" in r.extra:
                r.extra["model_steps_per_decision"] = r.extra.pop("twin_steps_per_decision")
        return runs
    where = "in the network" if network else "in the twin"
    return dataclasses.replace(learner, name=name, tier="T2", label=f"{learner.label.replace(' in the twin', '')} {where}", train=train, uses_plant=False,
                               obs=("sensors",), deviations=[*learner.deviations, f"every {'planning' if learner.plans else 'training'} step is one {where}"
                                                             + (": a stand-in for the twin trained on its equations" if network else "")])


def all_learners() -> dict[str, Learner]:
    base = {**{x.name: x for x in EXTRA}, **learners()}
    d = base["dreamer"]
    base["dreamer"] = dataclasses.replace(d, train=_dreamer, defaults={**d.defaults, "ac_lr": 1.0, "lr_end": 0.0, "lam": 0.95, "slow_rate": 0.02, "action_repeat": 1, "known_clock": False})
    p = base["pets"]
    base["pets"] = dataclasses.replace(p, defaults={**p.defaults, **PETS_SMALL}, deviations=[*p.deviations,
        "four layers of 200 units instead of three of 500; batches of 256 instead of 32, at least 500 gradient steps per fit",
        "10 particles instead of 20; hidden layers in bfloat16 inside a plan",
        "10 plants run in parallel, all steps counted; the ensemble is fitted again when the data have grown by a tenth, not before every episode"])
    for a in ("td3", "sac", "ppo", "ppo_recurrent"):
        base[a] = held(base[a])
    r = base["td3"]
    base["residual"] = dataclasses.replace(
        on_rule(dataclasses.replace(r, defaults={**r.defaults, "zero_init": True, "policy_start": 2000})), name="residual", label="Residual TD3 on the rule",
        reference="arXiv:1812.03201; arXiv:1812.06298; train/td3.py and mbrl/residual.py",
        deviations=["the policy starts at zero correction; its first update comes after 2000 decisions, when only the critics have learned"])
    base |= {"ppo_in_pinn": in_pinn(base["ppo"], "ppo_in_pinn"), "ppo_in_twin": in_pinn(base["ppo"], "ppo_in_twin", network=False), "shac_in_pinn": in_pinn(base["shac"], "shac_in_pinn"),
             **{n: dataclasses.replace(in_pinn(base["sac"], n, n == "sac_in_pinn"), twin_steps=1_000_000) for n in ("sac_in_pinn", "sac_in_twin")}}
    return {**base, **{f"{a}_on_rule": on_rule(base[a]) for a in ("ppo", "sac")},
            **{f"{a}_on_{b}": on_rule(base[a], b) for a in ("ppo", "sac") for b in ("rule_over_cap", "twin_mpc")}}

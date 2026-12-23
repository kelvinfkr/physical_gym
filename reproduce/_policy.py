# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Build the action function around saved parameters. No training steps."""
from dataclasses import fields

import jax
import jax.numpy as jnp

from .exam.leaderboard.learners import _skip_held, _with_history, policy_of
from .exam.leaderboard.run import method, optics
from .exam.mbrl.train import load_algo
from .exam.train import ppo, sac, td3
from .exam.train.hold import hold_policy


def _config(cls, cfg):
    return cls(**{f.name: cfg[f.name] for f in fields(cls) if f.name in cfg})


def _policy(pair, algo, cfg, params, mirror=False):
    if algo in ("ppo", "rppo", "sac") or mirror and algo in ("td3", "ppo_dr"):
        env, finish = _with_history(pair.plant, int(cfg.get("history", 1)))
        if algo == "sac":
            return finish(sac.make_policy(env, (), _config(sac.SACConfig, cfg)))
        if algo == "td3":
            return td3.make_policy(env, (), _config(td3.TD3Config, cfg))
        agent, _ = ppo.build_agent_spec(env, (), _config(ppo.PPOConfig, cfg))
        return finish(agent.make_policy(deterministic=True))
    if algo == "tdmpc2":
        from .exam.mbrl.tdmpc import act_fn, init_carry
        return _skip_held(policy_of(pair, act_fn, init_carry, params))
    if algo.startswith("shac_on_"):
        from .exam.mbrl.shac_residual import Config, make_act
        return policy_of(pair, *make_act(pair, _config(Config, cfg)), params, False)
    spec, cls, make_act = load_algo(algo)
    return policy_of(pair, *make_act(pair, _config(cls, cfg)), params, spec.flat_obs)


def restore(task, name, cfg, params):
    pair = task.pair
    if entry := optics(task.name, name):
        from .exam.leaderboard.tuning.ao import learn, task as ao
        algo, base = entry
        view = ao.mirror(pair, base, cfg)
        policy = _policy(view, algo, cfg, params, mirror=True)
        return ao.plain(view.plant, policy) if isinstance(view.plant, learn.OnBase) else policy
    algo = method(name).removesuffix("_in_twin").removesuffix("_in_pinn")
    if algo == "sysid_mpc":
        from .exam.mbrl.control.search_battery import registered
        return registered(task, algo, cfg, params)[1]
    if algo == "ppo_dr_on_rule":
        algo = "ppo_dr"
    if algo.startswith("shac") or algo in ("ppo_dr", "twin_residual", "mbpo", "pets", "dreamer", "tdmpc2"):
        return _policy(pair, algo, cfg, params)

    from .exam.mbrl import residual
    from .exam.runs.learners import _corrected
    algo, _, base = algo.partition("_on_")
    if algo == "residual":
        algo, base = "td3", base or "rule"
    if base:
        scale = cfg["scale"]
        if task.name == "tokamak-v2" and base in ("rule", "lqg"):
            names = pair.twin.env.unwrapped.coil_names
            env = residual.ResidualEnv(pair._replace(name=f"{task.name}/{base}"), residual.Config(scale=scale))
            env.scale = scale * jnp.asarray([0.0 if n == "G" else 1.0 for n in names], jnp.float32)
        else:
            env = residual.ResidualEnv(pair, residual.Config(scale=scale, rule=base))
        pair = pair._replace(plant=env)
    policy = _policy(pair, algo, cfg, params)
    k = int(cfg.get("action_repeat", 1))
    if k > 1:
        a = jax.eval_shape(pair.plant.action_space(pair.plant.default_params()).sample, jax.random.PRNGKey(0))
        policy = hold_policy(policy, k, jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), a))
    return _corrected(env, policy) if base else policy

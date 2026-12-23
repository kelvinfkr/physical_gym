# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""One call per learning method. Each returns (policy, log); `policy` acts on the plant's own observations
and actions, so it can be passed to `evaluate` or `rollout` directly."""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from .core.rollout import Policy

ALGOS = {"ppo": "model-free: learns on the plant", "shac": "model-based: learns by differentiating through the twin",
         **dict.fromkeys(("ppo_recurrent", "sac", "td3"), "model-free: learns on the plant"),
         "ppo_twin": "trains in the twin, whose parameters are drawn anew for every episode",
         **dict.fromkeys(("cem", "mppi"), "plans in the twin, nothing is learned"),
         **dict.fromkeys(("mbpo", "tdmpc2", "dreamer", "pets"), "model-based: learns a model from plant data")}


def register_algo(name: str, module, description: str = "", *, config: str = "Config", train: str = "train", make_act: str = "make_act",
                  flat_obs: bool = True) -> None:
    """Make your own learning method available as `learn(env, name, steps=...)`, without a change to the package.

    `module` is an imported module, or its import path. It defines `Config`, `train` and `make_act` (or the names given here), see
    docs/adding_an_algorithm.md. `flat_obs`: observations arrive as one vector. Then run `check_algo(name)`."""
    from .mbrl.train import algorithms
    from .mbrl.train import register_algo as add
    if not isinstance(name, str) or not name.strip():
        raise ValueError("a method needs a name")
    if name in ALGOS or name in algorithms():
        raise ValueError(f"there is already a method {name!r}. Choose a new name or restart the kernel and import the module once under one name.")
    add(name, "own", module if isinstance(module, str) else module.__name__, config=config, train=train, make_act=make_act, flat_obs=flat_obs, note=description)
    ALGOS[name] = description or "registered by the user"


def _native(decode, policy: Policy) -> Policy:
    """A policy with flat actions in [-1, 1] as one with the plant's own actions."""
    def apply(theta, carry, obs, done, key):
        u, carry = policy.apply(theta, carry, obs, done, key)
        return jax.vmap(decode)(u), carry
    return Policy(apply, policy.init_carry)


def learn(env: str, algo: str, *, model=None, steps: int = 0, seed: int = 0, obs: str | None = None, on: str | None = None, scale: float = 1.0,
          stack: int = 1, reward_shift: float = 0.0, **config) -> tuple[Policy, dict]:
    """Train on environment `env`.

    algo   "ppo", "ppo_recurrent", "sac", "td3"       model-free. `steps` counts plant steps.
           "mbpo", "tdmpc2", "dreamer", "pets"        model-based, the model is learned from plant data. `steps` counts plant steps.
           "shac"  model-based (Xu et al. 2022), through the twin. `steps` counts twin steps; the plant is never used.
           "ppo_twin"  PPO in the twin with randomised parameters. `steps` counts twin steps.
           "cem", "mppi"  sampling MPC in the twin, from the state that the estimator of the environment reconstructs (`mbrl/planners.py`;
                   "cem" with the improvements of Pinneri et al., arXiv:2008.06389). Nothing is learned: leave `steps` out.
    model  a neural surrogate (`fit_surrogate`, experimental) that takes the place of plant and twin: "ppo", "ppo_recurrent", "sac", "td3" and
           "shac" train in it, as do methods of your own (`register_algo`), "cem" and "mppi" plan in it, each candidate averaged over particles.
           Particle i uses member i % members. With 16 particles and 5 members the weights are 4/16, 3/16, 3/16, 3/16, 3/16.
           `steps` counts surrogate steps. The log holds the steps and the time of the fit in every run (`fit_id` tells whether two runs share a fit),
           `surrogate_steps` and `range_check`: how often the policy leaves the range of the data. Fit and learn with the same `obs`.
           Or the name of an environment whose physics is a network that comes with the package, `physical_gym.envs.NETWORKS` (docs/envs/pinn.md)
    obs    what the learner and its policy see: None, the readings (default of the environment), or "belief", the readings plus the
           reconstructed state. Score the policy with the same choice: `evaluate(env, policy, obs="belief")`.
    on     a controller of `baselines(env)`, e.g. "rule": the method learns a correction that is added to its action, and sees that
           action (`correction.py`). `scale` is the largest correction, 1 being half the range of the action.
    stack  how many frames the learner sees, the present one included
    reward_shift  subtracted from the reward of every training step; scores always use the reward of the environment.
           Only where all episodes have the same length, otherwise it changes the task
    config `gamma` is the discount for training (default: that of the environment). The others override fields of `train.PPOConfig`, `mbrl.shac.SHACConfig`, `mbrl.planners.Config` or `mbrl.train.load_algo(algo)[1]`.

    The returned policy takes the mean action. Exploration noise is used while learning only. "tdmpc2" and "pets" plan by
    sampling, so their actions still depend on the key.

    The plant is sealed during training: a new instance is drawn at every reset, and its state and
    parameters cannot be read. `steps` is a ceiling: a method takes whole updates and stops below it, and refuses a budget that is too
    small for one. `log` holds the steps taken, the wall time and the learning curves. Updates with a NaN or
    infinite gradient are skipped and counted (`log["nonfinite_updates"]` for SHAC, `log["nonfinite_update_fraction"]` for
    PPO); more than `max_nonfinite_fraction` (1 %) of them raise a `FloatingPointError`.
    """
    if algo not in ALGOS:
        raise ValueError(f"algo must be one of {sorted(ALGOS)}")
    plans = algo in ("cem", "mppi")
    if plans and obs is not None:
        raise ValueError(f"{algo} reads the instruments and reconstructs the state itself: leave obs out")
    if (plans and steps != 0) or (not plans and steps <= 0):
        raise ValueError(f"{algo} learns nothing: leave steps out" if plans else "steps must be positive")
    from .mbrl import make_pair
    from .assim.wrapper import is_view
    from .correction import check_selection, plain, wrap
    from .envs import NETWORKS, learner_defaults, learner_hooks
    if env in NETWORKS:
        plant = NETWORKS[env]
        raise ValueError(f"{env} is a model: train in it with learn({plant!r}, {algo!r}, model={env!r}, ...) and score on {plant!r}")
    if isinstance(model, str):
        from .envs.pinn import Model
        model = Model(model, obs)
    pair = make_pair(env) if obs is None else make_pair(env, obs_level=obs)
    registered = pair.twin.env.sur if getattr(pair.twin.env, "is_surrogate", False) else None
    source = registered.env if registered is not None else env
    hooks = learner_hooks(source)
    if hooks.view and not plans and is_view(env, obs):
        check_selection(env, obs, pair.twin, hooks.view)
    config = {**learner_defaults(source, "ppo" if algo == "ppo_twin" else algo, on), **config}
    if "gamma" in config:
        pair = pair._replace(gamma=float(config.pop("gamma")))              # the learners take the discount from the task
    if model is not None:
        if (model.env, model.obs) != (env, obs):
            raise ValueError(f"this model stands for {model.env!r} with obs={model.obs!r}")
        pair = model.attach(pair, algo)
    elif registered is not None:
        model = registered
        pair.twin.env.task.gamma = pair.gamma
        if algo == "shac":
            model._check_gradient(pair.twin.env, pair.twin)
    decode, own = pair.twin.decode, pair.plant
    controller = None
    if on is not None:
        from .envs import baselines
        offered = baselines(source)
        if on not in offered:
            raise ValueError(f"{env} has no controller {on!r}; it offers {sorted(offered)}")
        controller = offered[on]
    t0 = time.perf_counter()
    if plans:
        from .mbrl import planners
        if stack != 1 or reward_shift:
            raise ValueError(f"{algo} plans from the reconstructed state: stack and reward_shift do not apply")
        if on is not None and config.get("base", on) != on:
            raise ValueError("base conflicts with on. Use on alone or give both the same controller")
        if on is not None or scale != 1.0:
            if not np.array_equal(config.get("residual_scale", scale), scale):
                raise ValueError("residual_scale conflicts with scale. Use scale alone or give both the same value")
            config["residual_scale"] = scale
        if on is not None:
            config["base"] = on
        cfg = planners.Config(planner="icem" if algo == "cem" else algo, **config)
        if cfg.base == "none" and "residual_scale" in config:
            raise ValueError("scale and residual_scale require a controller. Set on or base")
        if model is not None and cfg.particles < model.members:
            raise ValueError(f"every candidate is scored on all members: particles must be at least {model.members}")
        if hasattr(pair.twin.env, "task"):
            pair.twin.env.task.gamma = cfg.plan_gamma
        policy = planners.mpc_policy(pair, cfg, jax.random.PRNGKey(seed))
        used = {"plant_steps": 0, "twin_steps": 0, "twin_steps_per_decision": planners.make_planner(planners._planner_config(cfg), None, 1).samples_per_call * cfg.particles * (cfg.rollout or cfg.horizon * cfg.hold)}
        if model is not None:
            used = model.ledger(used, policy, pair, algo)
        return policy, {"env": env, "algo": algo, "seed": seed, "on": None if cfg.base == "none" else cfg.base,
                        "base": cfg.base, "residual_scale": cfg.residual_scale, **used, "wall_time_s": time.perf_counter() - t0, "curves": {}}
    model_pair, discount = pair, pair.gamma
    if algo == "shac":
        from .mbrl.scenarios import costs_with_gradients
        pair = pair._replace(twin=costs_with_gradients(pair.twin))                # gradients have to see the limits
    pair = wrap(pair, controller, scale=scale, stack=stack, reward_shift=reward_shift, hooks=hooks)
    finish = lambda flat: _native(decode, flat if pair.plant is own else plain(pair.plant, flat))
    taken = {"ppo": ("total_timesteps", "seed"), "ppo_twin": ("total_timesteps", "seed"), "shac": ("iterations",)}.get(algo, ())
    if set(taken) & set(config):
        raise ValueError(f"{sorted(set(taken) & set(config))}: `steps` and `seed` of learn set this")
    if algo in ("ppo", "ppo_twin"):
        from .mbrl.plant import Plant
        from .train import PPOConfig, train_ppo
        cfg = PPOConfig(**{"num_envs": 64, "num_steps": 128, "lr": 1e-3, "recurrent": True, "gamma": pair.gamma,
                           "seed": seed, "total_timesteps": steps, **config})
        in_twin = algo == "ppo_twin"
        plant = Plant(pair.twin, pair.twin_sample, allow_oracle=True) if in_twin else pair.plant
        theta, inner, history = train_ppo(plant, (), cfg)
        policy = finish(Policy(lambda _, c, o, d, k: inner.apply(theta, c, o, d, k), inner.init_carry))
        n = history["config"]["actual_timesteps"]
        used = {"plant_steps": 0 if in_twin else n, "twin_steps": n if in_twin else 0,
                "nonfinite_update_fraction": history["summary"]["nonfinite_update_fraction"]}
        curves = history["curves"]
    elif algo == "shac":
        from .mbrl.common import ObsFlattener, policy_act
        from .mbrl.shac import SHACConfig, train_shac
        cfg = SHACConfig(**{"num_checkpoints": 1, **config})
        cfg.iterations = steps // (cfg.num_envs * cfg.horizon)
        if not cfg.iterations:
            raise ValueError(f"budget of {steps} steps is less than one update of {cfg.num_envs * cfg.horizon}")
        theta, _, curves, usage = train_shac(pair, cfg, jax.random.PRNGKey(seed))
        flatten = ObsFlattener(pair.twin.observation_space(pair.twin.default_params()))

        def act(_, carry, obs, done, key):
            return policy_act(theta, jax.vmap(flatten)(obs), key, True), carry
        policy = finish(Policy(act, lambda n: ()))
        used = {"plant_steps": 0, "twin_steps": usage["twin_steps"], "nonfinite_updates": usage["nonfinite_updates"]}
    else:
        import dataclasses

        from .mbrl.common import ObsFlattener
        from .mbrl.train import load_algo
        spec, Config, train, make_act = load_algo(algo)
        fields = {f.name for f in dataclasses.fields(Config)}
        cfg = Config(**{**({"num_checkpoints": 1} if "num_checkpoints" in fields else {}), **({"seed": seed} if spec.tier == "own" and "seed" in fields else {}), **config})
        theta, _, curves, usage = train(pair, cfg, jax.random.PRNGKey(seed), steps)
        curves = {**curves, **usage.get("curves", {})}
        act_one, memory = make_act(pair, usage.get("config", cfg))
        if algo == "tdmpc2":
            from .mbrl.tdmpc import _step_discount
            discount = _step_discount(usage.get("config", cfg), pair)
        see = ObsFlattener(pair.plant.observation_space()) if spec.flat_obs else (lambda o: o)

        def act(_, carry, obs, done, key):
            keys = jax.random.split(key, len(done))
            if memory is None:
                return jax.vmap(lambda o, k: act_one(theta, see(o), k))(obs, keys), carry
            return jax.vmap(lambda c, o, d, k: act_one(theta, c, see(o), d, k))(carry, obs, done, keys)

        def init_carry(n):
            one = memory(theta) if callable(memory) else memory
            return () if one is None else jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), one)
        policy = finish(Policy(act, init_carry))
        if usage["real_steps"] > steps:
            raise RuntimeError(f"{algo} took {usage['real_steps']} plant steps, the budget is {steps}")
        used = {"plant_steps": int(usage["real_steps"]), "twin_steps": int(usage.get("twin_steps", 0)), "model_steps": int(usage.get("model_steps", 0)),
                **({"state": usage["state"]} if "state" in usage else {}),
                **{k: usage[k] for k in ("nonfinite_updates", "nonfinite_model_updates") if k in usage}}
    if model is not None:
        used = model.ledger(used, policy, model_pair, algo)
    return policy, {"env": env, "algo": algo, "seed": seed, "on": on, "gamma": discount, **used, "wall_time_s": time.perf_counter() - t0,
                    "curves": curves}

"""One call per learning method. Each returns (policy, log); `policy` acts on the plant's own observations
and actions, so it can be passed to `evaluate` or `rollout` directly."""
from __future__ import annotations

import time

import jax

from .core.rollout import Policy

ALGOS = {"ppo": "model-free: learns on the plant", "shac": "model-based: learns by differentiating through the twin"}


def _native(pair, act):
    """Turn act(obs, carry, done, key) -> (flat actions, carry) into the `apply` of a policy
    with the plant's own actions."""
    def apply(theta, carry, obs, done, key):
        u, carry = act(obs, carry, done, key)
        return jax.vmap(pair.twin.decode)(u), carry
    return apply


def learn(env: str, algo: str, *, steps: int, seed: int = 0, **config) -> tuple[Policy, dict]:
    """Train on environment `env`.

    algo   "ppo"   model-free. `steps` counts plant steps.
           "shac"  model-based (Xu et al. 2022). `steps` counts twin steps; the plant is never used.
    config overrides fields of `train.PPOConfig` or `mbrl.shac.SHACConfig`.

    The returned policy takes the mean action. Exploration noise is used while learning only.

    The plant is sealed during training: a new instance is drawn at every reset, and its state and
    parameters cannot be read. `log` holds the step counts, the wall time and the learning curves. Updates with a NaN or
    infinite gradient are skipped and counted (`log["nonfinite_updates"]` for SHAC, `log["nonfinite_update_fraction"]` for
    PPO); more than `max_nonfinite_fraction` (1 %) of them raise a `FloatingPointError`.
    """
    from .mbrl import make_pair
    from .envs import learner_defaults
    pair = make_pair(env)
    config = {**learner_defaults(env, algo), **config}
    t0 = time.perf_counter()
    if algo == "ppo":
        from .train import PPOConfig, train_ppo
        cfg = PPOConfig(**{"num_envs": 64, "num_steps": 128, "lr": 1e-3, "recurrent": True, "gamma": pair.gamma,
                           "seed": seed, "total_timesteps": steps, **config})
        theta, inner, history = train_ppo(pair.plant, (), cfg)
        policy = Policy(_native(pair, lambda o, c, d, k: inner.apply(theta, c, o, d, k)), inner.init_carry)
        used = {"plant_steps": history["config"]["actual_timesteps"], "twin_steps": 0,
                "nonfinite_update_fraction": history["summary"]["nonfinite_update_fraction"]}
        curves = history["curves"]
    elif algo == "shac":
        from .mbrl.common import ObsFlattener, policy_act
        from .mbrl.shac import SHACConfig, train_shac
        cfg = SHACConfig(**{"num_checkpoints": 1, **config})
        cfg.iterations = max(1, steps // (cfg.num_envs * cfg.horizon))
        theta, _, curves, usage = train_shac(pair, cfg, jax.random.PRNGKey(seed))
        flatten = ObsFlattener(pair.twin.observation_space(pair.twin.default_params()))

        def act(obs, carry, done, key):
            return policy_act(theta, jax.vmap(flatten)(obs), key, True), carry
        policy = Policy(_native(pair, act), lambda n: ())
        used = {"plant_steps": 0, "twin_steps": usage["twin_steps"], "nonfinite_updates": usage["nonfinite_updates"]}
    else:
        raise ValueError(f"algo must be one of {sorted(ALGOS)}")
    return policy, {"env": env, "algo": algo, "seed": seed, **used, "wall_time_s": time.perf_counter() - t0,
                    "curves": curves}

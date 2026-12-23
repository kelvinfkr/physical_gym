# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The two PPO rows of rocket-landing-v1 with budget "long".

They use one setting and one program per seed. A decision lasts five control periods, 4,096 rockets fly side by side, and the training reward is shaped
with the potential of the environment.

  ppo                2 billion steps with a constant learning rate, in one piece.
  ppo+falling_rate   800 million steps in 16 pieces. The learning rate falls by one sixteenth from piece to piece. Each piece starts Adam and the rockets anew.
"""
import dataclasses
import math

import jax
import jax.numpy as jnp

ENV = "rocket-landing-v1"
ENVS, ROLLOUT, MINIBATCH = 4096, 128, 65536


def unit(row):
    """Steps of the shortest run: one update in each of the pieces."""
    return pieces(row) * ENVS * ROLLOUT * row["config"]["action_repeat"]


def pieces(row):
    return 16 if row["config"]["anneal_lr"] else 40


def train(row, steps, seed):
    """Return the last policy and the number of control periods flown."""
    from .exam.leaderboard.tuning.rocket import task
    from .exam.train.ppo import PPOConfig, make_ppo

    c, n = row["config"], pieces(row)
    pair = task.make_pair(row["obs"], gamma=c["gamma"], repeat=c["action_repeat"], ignite_map=3000.0)
    env = pair.plant
    env._env.reward_scale, env._env.shaping = task.REWARD_SCALE, pair.gamma
    updates = max(1, math.floor(steps / unit(row)))
    cfg = PPOConfig(num_envs=ENVS, num_steps=ROLLOUT, total_timesteps=updates * ENVS * ROLLOUT, lr=c["lr"], anneal_lr=False, gamma=pair.gamma, gae_lambda=c["gae_lambda"],
                    num_epochs=c["num_epochs"], num_minibatches=ENVS * ROLLOUT // MINIBATCH, clip_eps=c["clip_eps"], vf_clip_eps=1e9, ent_coef=c["ent_coef"],
                    hidden_dim=c["hidden_dim"], norm_reward=False, center_neg_reward=False, init_log_std=c["init_log_std"])
    key = jax.random.PRNGKey(seed)
    if not c["anneal_lr"]:
        whole = dataclasses.replace(cfg, total_timesteps=n * cfg.total_timesteps)
        params, _ = jax.jit(lambda k, lr: make_ppo(env, (), dataclasses.replace(whole, lr=lr)).train((), k))(key, jnp.float32(c["lr"]))
        return jax.device_get(params), n * updates * ENVS * ROLLOUT * c["action_repeat"]

    @jax.jit
    def piece(params, k, lr):
        program = make_ppo(env, (), dataclasses.replace(cfg, lr=lr))
        program.agent.init = lambda _: params
        return program.train((), k)[0]

    params = make_ppo(env, (), cfg).agent.init(key)
    for i in range(1, n + 1):
        params = jax.device_get(piece(params, jax.random.fold_in(jax.random.PRNGKey(1000 + seed), i), jnp.float32(c["lr"] * (1 - (i - 1) / n))))
        print(f"Seed {seed}: piece {i} of {n}", flush=True)
    return params, n * updates * ENVS * ROLLOUT * c["action_repeat"]

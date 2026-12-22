# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Train PPO with the tuned settings of docs/envs/adaptive_optics.md and score it on the 512 episodes of the tables there."""
import argparse

import jax

import physical_gym as pg
from physical_gym.train import PPOConfig, evaluate_policy, train_ppo

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=2_000_000)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--episodes", type=int, default=512)
a = ap.parse_args()
env = pg.core.make("adaptive-optics-modal14-v1")
params = env.default_params()


def score(policy):
    """Return of a policy on the evaluation episodes."""
    return evaluate_policy(env, params, policy, None, jax.random.PRNGKey(2102), num_steps=env.T, num_envs=a.episodes, auto_reset=False)["eval_mean_return"]


print(f"rule: {score(env.baselines()['rule']):.1f}", flush=True)
for seed in range(a.seeds):
    cfg = PPOConfig(total_timesteps=a.steps, num_envs=128, num_steps=32, num_epochs=4, num_minibatches=8, hidden_dim=256, lr=3.84e-5, gae_lambda=0.984,
                    gamma=0.97, ent_coef=0.00444, init_log_std=-1.0, vf_clip_eps=1e9, center_neg_reward=False, seed=seed)
    _, policy, log = train_ppo(env, params, cfg)
    print(f"PPO, seed {seed}, {log['config']['actual_timesteps']:,} plant steps: {score(policy):.1f}", flush=True)

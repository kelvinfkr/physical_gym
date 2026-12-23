# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""PureJaxRL-style end-to-end ``jax.jit`` + ``jax.lax.scan`` PPO trainer.

Works unchanged across all ``physical_gym`` environments via the generic pytree observation flattener and hybrid action adapter.
Supports MLP & Recurrent GRU policies, Asymmetric Critic (``WithPrivileged`` inside ``AutoReset``),
and exact time-limit truncation bootstrapping in GAE.

CLI example::

    python -m physical_gym.train.ppo --env toy-tank-v1 --obs-level sensors \\
        --recurrent --asymmetric --num-envs 16 --num-steps 64 --total-timesteps 32768 \\
        --out-dir runs/ppo_tank
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core import make
from physical_gym.core.env import Env
from physical_gym.core.rollout import Policy, rollout as pg_rollout
from physical_gym.core.wrappers import AutoReset, EpisodeStats, VecEnv, WithPrivileged, costly_reset

from .networks import (
    ActorCritic,
    AdamState,
    AgentParams,
    adam_init,
    adam_update,
    rms_update,
)
from .spaces_util import ActionAdapter, ObsFlattener, sanitize_array
from physical_gym.device import full_precision


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PPOConfig:
    """Settings of the trainer."""
    num_envs: int = 32
    num_steps: int = 128
    total_timesteps: int = 100_000
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_epochs: int = 4
    num_minibatches: int = 4
    clip_eps: float = 0.2
    vf_clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    max_nonfinite_fraction: float = 0.01   # more skipped (non-finite gradient) updates than this stops the run
    hidden_dim: int = 64
    recurrent: bool = False
    asymmetric: bool = False
    norm_obs: bool = True
    norm_reward: bool = True
    center_neg_reward: bool = False
    reward_clip: float = 0.0   # clip of the scaled reward at +-this; 0 = no clip (a clip cuts rare large terminal costs)
    init_log_std: float = -0.5
    batched_params: bool = False
    seed: int = 0


def _effective_minibatches(axis_size: int, requested: int) -> int:
    """Return the largest divisor of ``axis_size`` that is <= ``requested`` (at least 1)."""
    k = max(1, min(int(requested), int(axis_size)))
    while k > 1 and axis_size % k != 0:
        k -= 1
    return k


# ---------------------------------------------------------------------------
# Truncated-episode GAE & running return normalizer
# ---------------------------------------------------------------------------

def compute_gae(
    rewards: jax.Array,
    values: jax.Array,
    dones: jax.Array,
    truncated: jax.Array,
    last_value: jax.Array,
    terminal_values: jax.Array,
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    """Generalized Advantage Estimation with exact truncation bootstrapping.

    Args:
        rewards: ``[T, N]`` step rewards (raw or scaled).
        values: ``[T, N]`` critic value estimates ``V(s_t)``.
        dones: ``[T, N]`` bool; True when an episode ended at step ``t``.
        truncated: ``[T, N]`` bool; True when episode end was a time-limit truncation.
        last_value: ``[N]`` critic value estimate ``V(s_T)`` at the rollout boundary.
        terminal_values: ``[T, N]`` critic value estimates ``V(terminal_s_t)`` evaluated on
            ``(info["terminal_obs"], info["privileged"])``; used strictly where
            ``dones & truncated``.
        gamma: discount factor.
        gae_lambda: GAE trace decay parameter.

    Returns:
        ``(advantages, returns)``, each of shape ``[T, N]``.
    """
    gamma_f = jnp.float32(gamma)
    lam_f = jnp.float32(gae_lambda)

    def body(carry, step_in):
        next_gae, next_val = carry
        r, v, d, tr, v_term = step_in
        d_bool = jnp.asarray(d, jnp.bool_)
        tr_bool = jnp.asarray(tr, jnp.bool_) & d_bool
        bootstrap = jnp.where(d_bool, jnp.where(tr_bool, v_term, jnp.float32(0.0)), next_val)
        delta = r + gamma_f * bootstrap - v
        not_done = jnp.float32(1.0) - d_bool.astype(jnp.float32)
        gae = delta + gamma_f * lam_f * not_done * next_gae
        return (gae, v), gae

    init_carry = (jnp.zeros_like(last_value, dtype=jnp.float32), last_value.astype(jnp.float32))
    _, advantages = jax.lax.scan(
        body,
        init_carry,
        (
            rewards.astype(jnp.float32),
            values.astype(jnp.float32),
            dones,
            truncated,
            terminal_values.astype(jnp.float32),
        ),
        reverse=True,
    )
    returns = advantages + values.astype(jnp.float32)
    return advantages, returns


class _ReturnNormState(NamedTuple):
    ret: jax.Array     # [N] running discounted return per env
    mean: jax.Array    # scalar running mean of discounted return
    var: jax.Array     # scalar running var of discounted return
    count: jax.Array   # scalar sample count
    r_mean: jax.Array  # scalar running mean of raw per-step reward


def _ret_norm_init(num_envs: int) -> _ReturnNormState:
    return _ReturnNormState(
        ret=jnp.zeros((num_envs,), jnp.float32),
        mean=jnp.float32(0.0),
        var=jnp.float32(1.0),
        count=jnp.float32(1e-4),
        r_mean=jnp.float32(0.0),
    )


def _ret_norm_update(
    state: _ReturnNormState,
    rewards: jax.Array,
    dones: jax.Array,
    gamma: float,
    center_neg_reward: bool = False,
    reward_clip: float = 0.0,
) -> tuple[_ReturnNormState, jax.Array]:
    """Update running return-variance and step-reward-mean statistics.

    When ``center_neg_reward=True``, subtracts ``min(running_step_reward_mean, 0)`` from step
    rewards before scaling. A negative mean gives each surviving step a training bonus,
    changing trajectory preferences when actions can shorten an episode. The return-variance
    normalization and clipping below also act on training rewards. Evaluation uses raw rewards.
    """
    r_raw = rewards.astype(jnp.float32)
    b_cnt = jnp.float32(r_raw.size)
    tot = state.count + b_cnt
    b_rmean = jnp.mean(r_raw)
    new_r_mean = state.r_mean + (b_rmean - state.r_mean) * (b_cnt / tot)

    r_shift = jnp.minimum(new_r_mean, jnp.float32(0.0)) if center_neg_reward else jnp.float32(0.0)
    r_eff = r_raw - r_shift

    gamma_f = jnp.float32(gamma)

    def step_fn(g, rd):
        r, d = rd
        g_cur = g * gamma_f + r
        g_next = jnp.where(d, jnp.float32(0.0), g_cur)
        return g_next, g_cur

    last_g, g_seq = jax.lax.scan(step_fn, state.ret, (r_eff, dones))
    flat = g_seq.reshape((-1,))
    b_mean = jnp.mean(flat)
    b_var = jnp.var(flat)
    delta = b_mean - state.mean
    new_mean = state.mean + delta * (b_cnt / tot)
    m2 = state.var * state.count + b_var * b_cnt + jnp.square(delta) * (state.count * b_cnt / tot)
    new_var = jnp.maximum(m2 / tot, jnp.float32(1e-6))
    new_state = _ReturnNormState(last_g, new_mean, new_var, tot, new_r_mean)
    r_scale = jnp.sqrt(new_var + jnp.float32(1e-8))
    scaled = r_eff / r_scale
    if reward_clip and reward_clip > 0:
        scaled = jnp.clip(scaled, jnp.float32(-reward_clip), jnp.float32(reward_clip))
    return new_state, scaled


# ---------------------------------------------------------------------------
# Internal training containers
# ---------------------------------------------------------------------------

class _RolloutBatch(NamedTuple):
    obs_flat: jax.Array        # [T, N, obs_dim]
    priv_flat: jax.Array       # [T, N, priv_dim]
    latent: Any                # pytree [T, N, ...]: Gaussian samples before squashing; discrete actions as they are
    log_prob: jax.Array        # [T, N]
    value: jax.Array           # [T, N]
    reward: jax.Array          # [T, N]
    done: jax.Array            # [T, N] bool
    first: jax.Array           # [T, N] bool
    truncated: jax.Array       # [T, N] bool
    terminal_value: jax.Array  # [T, N]
    ep_return: jax.Array       # [T, N] from AutoReset (valid where done)
    ep_length: jax.Array       # [T, N] from AutoReset (valid where done)
    returned_return: jax.Array # [T, N] from EpisodeStats


class _TrainState(NamedTuple):
    params: AgentParams
    opt_state: AdamState
    env_state: Any
    obs_flat: jax.Array
    priv_flat: jax.Array
    first: jax.Array
    actor_carry: Any
    critic_carry: Any
    ret_norm: _ReturnNormState
    key: jax.Array


class _UpdateMetrics(NamedTuple):
    mean_return: jax.Array
    returned_return: jax.Array
    mean_length: jax.Array
    truncation_rate: jax.Array
    completed_episodes: jax.Array
    mean_step_reward: jax.Array
    pg_loss: jax.Array
    vf_loss: jax.Array
    entropy: jax.Array
    approx_kl: jax.Array
    clip_frac: jax.Array
    grad_norm: jax.Array
    skipped_fraction: jax.Array   # share of this update's minibatch steps whose gradient was not finite
    lr: jax.Array


# ---------------------------------------------------------------------------
# Main training API
# ---------------------------------------------------------------------------

def build_agent_spec(env: Env, params: Any, cfg: PPOConfig) -> tuple[ActorCritic, int]:
    """Inspect spaces and privileged view statically to construct :class:`ActorCritic`."""
    single_params = jax.tree.map(lambda x: x[0], params) if cfg.batched_params else params
    obs_space = env.observation_space(single_params)
    act_space = env.action_space(single_params)
    obs_flattener = ObsFlattener(obs_space)
    action_adapter = ActionAdapter(act_space)

    priv_dim = 0
    if cfg.asymmetric:
        priv_env = WithPrivileged(env, flatten=True)
        priv_shape = jax.eval_shape(
            lambda k: priv_env.privileged_of(priv_env.reset(k, single_params)[0], single_params),
            jax.random.PRNGKey(0),
        )
        priv_dim = int(priv_shape.shape[0])

    ac = ActorCritic(
        obs_flattener,
        action_adapter,
        priv_dim=priv_dim,
        hidden_dim=cfg.hidden_dim,
        recurrent=cfg.recurrent,
        asymmetric=cfg.asymmetric,
        norm_obs=cfg.norm_obs,
        init_log_std=cfg.init_log_std,
    )
    return ac, priv_dim


class PPOProgram(NamedTuple):
    """The traceable part of :func:`train_ppo` and the static numbers that go with it."""
    train: Any              # (env_params, key) -> (AgentParams, _UpdateMetrics); jit and vmap it freely
    agent: ActorCritic
    priv_dim: int
    steps_per_update: int
    num_updates: int
    effective_minibatches: int


def make_ppo(env: Env, params: Any, cfg: PPOConfig) -> PPOProgram:
    """Build the training function without compiling it.

    The float fields of ``cfg`` that only enter the update (``lr``, ``gamma``, ``gae_lambda``,
    ``ent_coef``, ``vf_coef``) may be tracers, so runs with different values can share one ``vmap``.
    """
    ac, priv_dim = build_agent_spec(env, params, cfg)

    # Build wrapper stack: WithPrivileged INSIDE AutoReset so info["privileged"] holds the
    # terminal state's privileged vector on done, while EpisodeStats stays OUTSIDE AutoReset.
    priv_wrapper = WithPrivileged(env, flatten=True) if cfg.asymmetric else None
    inner_env: Env = priv_wrapper if priv_wrapper is not None else env
    venv = VecEnv(
        EpisodeStats(AutoReset(inner_env, no_grad_reset=costly_reset(inner_env))),
        num_envs=cfg.num_envs,
        batched_params=cfg.batched_params,
    )

    pa = 0 if cfg.batched_params else None
    if priv_wrapper is not None:
        vmap_priv = jax.vmap(priv_wrapper.privileged_of, in_axes=(0, pa))
    else:
        vmap_priv = None

    steps_per_update = cfg.num_envs * cfg.num_steps
    if cfg.total_timesteps < steps_per_update:
        raise ValueError(f"budget of {cfg.total_timesteps} steps is less than one rollout of {steps_per_update}")
    num_updates = int(cfg.total_timesteps) // steps_per_update

    if cfg.recurrent:
        eff_mb = _effective_minibatches(cfg.num_envs, cfg.num_minibatches)
    else:
        eff_mb = _effective_minibatches(steps_per_update, cfg.num_minibatches)

    dummy_priv_batch = jnp.zeros((cfg.num_envs, 0), jnp.float32)

    def _get_priv(env_state, env_params):
        if vmap_priv is None:
            return dummy_priv_batch
        return sanitize_array(vmap_priv(env_state, env_params))

    def _train(env_params, root_key):
        k_init, k_reset, k_loop = jax.random.split(root_key, 3)
        agent_params = ac.init(k_init)
        opt_state = adam_init((agent_params.actor, agent_params.critic))
        env_state, obs = venv.reset(k_reset, env_params)
        obs_flat = ac.obs_flattener(obs)
        priv_flat = _get_priv(env_state, env_params)
        first = jnp.ones((cfg.num_envs,), jnp.bool_)
        actor_carry = ac.init_actor_carry(cfg.num_envs)
        critic_carry = ac.init_critic_carry(cfg.num_envs)
        ret_norm = _ret_norm_init(cfg.num_envs)

        init_ts = _TrainState(
            params=agent_params,
            opt_state=opt_state,
            env_state=env_state,
            obs_flat=obs_flat,
            priv_flat=priv_flat,
            first=first,
            actor_carry=actor_carry,
            critic_carry=critic_carry,
            ret_norm=ret_norm,
            key=k_loop,
        )

        def update_step(ts: _TrainState, update_idx: jax.Array):
            k_roll, k_upd, k_next = jax.random.split(ts.key, 3)
            init_actor_carry = ts.actor_carry
            init_critic_carry = ts.critic_carry
            obs_rms = ts.params.obs_rms
            priv_rms = ts.params.priv_rms

            # ---- 1. Collect rollout of length num_steps ----
            def env_step_fn(carry, step_key):
                env_s, o_flat, p_flat, fst, a_carry, c_carry = carry
                k_act, k_env = jax.random.split(step_key)

                dp, next_a_carry = ac.actor_step(ts.params.actor, obs_rms, a_carry, o_flat, fst)
                # the rollout keeps the sample before squashing: the log probability of a policy close to a bound
                # cannot be recovered from the action
                latent = ac.action_adapter.sample_latent(dp, k_act)
                action, log_prob = ac.action_adapter.from_latent(latent), ac.action_adapter.latent_log_prob(dp, latent)
                val, next_c_carry = ac.critic_step(
                    ts.params.critic, obs_rms, priv_rms, c_carry, o_flat, p_flat, fst
                )

                next_env_s, next_obs, reward, done, info = venv.step(env_s, action, k_env, env_params)
                done_b = jnp.asarray(done, jnp.bool_)
                trunc_b = jnp.asarray(info["truncated"], jnp.bool_) & done_b
                next_o_flat = ac.obs_flattener(next_obs)

                if cfg.asymmetric:
                    term_p_flat = sanitize_array(info["privileged"])
                    next_p_flat = jax.lax.cond(
                        jnp.any(done_b),
                        lambda: _get_priv(next_env_s, env_params),
                        lambda: term_p_flat,
                    )
                else:
                    term_p_flat = dummy_priv_batch
                    next_p_flat = dummy_priv_batch

                def _eval_term_val(_):
                    term_o_flat = ac.obs_flattener(info["terminal_obs"])
                    v_t, _ = ac.critic_step(
                        ts.params.critic,
                        obs_rms,
                        priv_rms,
                        next_c_carry,
                        term_o_flat,
                        term_p_flat,
                        jnp.zeros((cfg.num_envs,), jnp.bool_),
                    )
                    return v_t.astype(jnp.float32)

                term_val = jax.lax.cond(
                    jnp.any(trunc_b),
                    _eval_term_val,
                    lambda _: jnp.zeros((cfg.num_envs,), jnp.float32),
                    operand=None,
                )

                batch_step = _RolloutBatch(
                    obs_flat=o_flat,
                    priv_flat=p_flat,
                    latent=latent,
                    log_prob=log_prob.astype(jnp.float32),
                    value=val.astype(jnp.float32),
                    reward=reward.astype(jnp.float32),
                    done=done_b,
                    first=fst,
                    truncated=trunc_b,
                    terminal_value=term_val,
                    ep_return=info["episode_return"].astype(jnp.float32),
                    ep_length=info["episode_length"].astype(jnp.float32),
                    returned_return=info["returned_episode_return"].astype(jnp.float32),
                )
                next_carry = (next_env_s, next_o_flat, next_p_flat, done_b, next_a_carry, next_c_carry)
                return next_carry, batch_step

            roll_init = (
                ts.env_state,
                ts.obs_flat,
                ts.priv_flat,
                ts.first,
                ts.actor_carry,
                ts.critic_carry,
            )
            roll_end, traj = jax.lax.scan(
                env_step_fn, roll_init, jax.random.split(k_roll, cfg.num_steps)
            )
            next_env_s, next_o_flat, next_p_flat, next_first, next_a_carry, next_c_carry = roll_end

            # ---- 2. Bootstrap value at rollout boundary & compute GAE ----
            last_val, _ = ac.critic_step(
                ts.params.critic,
                obs_rms,
                priv_rms,
                next_c_carry,
                next_o_flat,
                next_p_flat,
                next_first,
            )

            if cfg.norm_reward:
                new_ret_norm, scaled_rewards = _ret_norm_update(
                    ts.ret_norm, traj.reward, traj.done, cfg.gamma,
                    center_neg_reward=cfg.center_neg_reward, reward_clip=cfg.reward_clip,
                )
            else:
                new_ret_norm = ts.ret_norm
                scaled_rewards = traj.reward

            advantages, returns = compute_gae(
                rewards=scaled_rewards,
                values=traj.value,
                dones=traj.done,
                truncated=traj.truncated,
                last_value=last_val,
                terminal_values=traj.terminal_value,
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
            )

            # ---- 3. PPO epochs + minibatch updates ----
            frac = 1.0 - (update_idx.astype(jnp.float32) / jnp.float32(max(num_updates, 1)))
            cur_lr = jnp.float32(cfg.lr) * frac if cfg.anneal_lr else jnp.float32(cfg.lr)

            def _ppo_loss_core(dp, new_val, mb_act, mb_old_lp, mb_old_val, mb_adv, mb_ret):
                new_lp = ac.action_adapter.latent_log_prob(dp, mb_act)
                ent = ac.action_adapter.entropy(dp)

                adv_norm = (mb_adv - jnp.mean(mb_adv)) / (jnp.std(mb_adv) + jnp.float32(1e-8))
                log_ratio = jnp.clip(new_lp - mb_old_lp, jnp.float32(-20.0), jnp.float32(20.0))
                ratio = jnp.exp(log_ratio)

                pg1 = -adv_norm * ratio
                pg2 = -adv_norm * jnp.clip(
                    ratio, jnp.float32(1.0 - cfg.clip_eps), jnp.float32(1.0 + cfg.clip_eps)
                )
                pg_loss = jnp.mean(jnp.maximum(pg1, pg2))

                v_clipped = mb_old_val + jnp.clip(
                    new_val - mb_old_val, jnp.float32(-cfg.vf_clip_eps), jnp.float32(cfg.vf_clip_eps)
                )
                vf_loss1 = jnp.square(new_val - mb_ret)
                vf_loss2 = jnp.square(v_clipped - mb_ret)
                vf_loss = jnp.float32(0.5) * jnp.mean(jnp.maximum(vf_loss1, vf_loss2))

                entropy = jnp.mean(ent)
                total_loss = (
                    pg_loss
                    + jnp.float32(cfg.vf_coef) * vf_loss
                    - jnp.float32(cfg.ent_coef) * entropy
                )
                approx_kl = jnp.mean((ratio - jnp.float32(1.0)) - log_ratio)
                clip_frac = jnp.mean(
                    (jnp.abs(ratio - jnp.float32(1.0)) > jnp.float32(cfg.clip_eps)).astype(jnp.float32)
                )
                return total_loss, (pg_loss, vf_loss, entropy, approx_kl, clip_frac)

            def epoch_fn(ep_carry, ep_key):
                net_params, opt_s = ep_carry

                if cfg.recurrent:
                    perm = jax.random.permutation(ep_key, cfg.num_envs)
                    mb_envs = cfg.num_envs // eff_mb

                    def _split_env_seq(arr):
                        s = jnp.take(arr, perm, axis=1)
                        s = s.reshape((cfg.num_steps, eff_mb, mb_envs) + s.shape[2:])
                        return jnp.swapaxes(s, 0, 1)

                    def _split_carry(c):
                        s = jnp.take(c, perm, axis=0)
                        return s.reshape((eff_mb, mb_envs) + s.shape[1:])

                    mb_data = (
                        _split_env_seq(traj.obs_flat),
                        _split_env_seq(traj.priv_flat),
                        jax.tree.map(_split_env_seq, traj.latent),
                        _split_env_seq(traj.log_prob),
                        _split_env_seq(traj.value),
                        _split_env_seq(traj.first),
                        _split_env_seq(advantages),
                        _split_env_seq(returns),
                        _split_carry(init_actor_carry),
                        _split_carry(init_critic_carry),
                    )

                    def mb_fn(mb_carry, mb):
                        np_cur, os_cur = mb_carry
                        o_mb, p_mb, a_mb, lp_mb, v_mb, f_mb, adv_mb, ret_mb, ac0, cc0 = mb

                        def loss_fn(np_arg):
                            a_p, c_p = np_arg
                            dp, _ = ac.actor_scan(a_p, obs_rms, ac0, o_mb, f_mb)
                            new_v, _ = ac.critic_scan(c_p, obs_rms, priv_rms, cc0, o_mb, p_mb, f_mb)
                            return _ppo_loss_core(dp, new_v, a_mb, lp_mb, v_mb, adv_mb, ret_mb)

                        (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(np_cur)
                        np_next, os_next, gnorm = adam_update(
                            np_cur, grads, os_cur, cur_lr, max_grad_norm=cfg.max_grad_norm
                        )
                        # a non-finite gradient skips the update and is counted, never applied silently
                        ok = jnp.all(jnp.asarray([jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grads)]))
                        np_next, os_next = jax.tree.map(lambda n, o: jnp.where(ok, n, o), (np_next, os_next), (np_cur, os_cur))
                        return (np_next, os_next), (*aux, jnp.where(ok, gnorm, 0.0), 1.0 - ok)

                    (net_params, opt_s), mb_stats = jax.lax.scan(mb_fn, (net_params, opt_s), mb_data)
                else:
                    flat_n = steps_per_update
                    mb_size = flat_n // eff_mb
                    perm = jax.random.permutation(ep_key, flat_n)

                    def _split_flat(arr):
                        f = arr.reshape((flat_n,) + arr.shape[2:])
                        s = jnp.take(f, perm, axis=0)
                        return s.reshape((eff_mb, mb_size) + arr.shape[2:])

                    mb_data = (
                        _split_flat(traj.obs_flat),
                        _split_flat(traj.priv_flat),
                        jax.tree.map(_split_flat, traj.latent),
                        _split_flat(traj.log_prob),
                        _split_flat(traj.value),
                        _split_flat(advantages),
                        _split_flat(returns),
                    )

                    def mb_fn(mb_carry, mb):
                        np_cur, os_cur = mb_carry
                        o_mb, p_mb, a_mb, lp_mb, v_mb, adv_mb, ret_mb = mb
                        no_done = jnp.zeros((mb_size,), jnp.bool_)

                        def loss_fn(np_arg):
                            a_p, c_p = np_arg
                            dp, _ = ac.actor_step(a_p, obs_rms, (), o_mb, no_done)
                            new_v, _ = ac.critic_step(c_p, obs_rms, priv_rms, (), o_mb, p_mb, no_done)
                            return _ppo_loss_core(dp, new_v, a_mb, lp_mb, v_mb, adv_mb, ret_mb)

                        (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(np_cur)
                        np_next, os_next, gnorm = adam_update(
                            np_cur, grads, os_cur, cur_lr, max_grad_norm=cfg.max_grad_norm
                        )
                        # a non-finite gradient skips the update and is counted, never applied silently
                        ok = jnp.all(jnp.asarray([jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grads)]))
                        np_next, os_next = jax.tree.map(lambda n, o: jnp.where(ok, n, o), (np_next, os_next), (np_cur, os_cur))
                        return (np_next, os_next), (*aux, jnp.where(ok, gnorm, 0.0), 1.0 - ok)

                    (net_params, opt_s), mb_stats = jax.lax.scan(mb_fn, (net_params, opt_s), mb_data)

                return (net_params, opt_s), jax.tree.map(jnp.mean, mb_stats)

            ((new_actor, new_critic), new_opt_state), ep_stats = jax.lax.scan(
                epoch_fn,
                ((ts.params.actor, ts.params.critic), ts.opt_state),
                jax.random.split(k_upd, cfg.num_epochs),
            )
            pg_l, vf_l, ent_m, kl_m, clip_m, gn_m, skip_m = jax.tree.map(jnp.mean, ep_stats)

            # ---- 4. Update running normalizers AFTER PPO epochs ----
            new_obs_rms = rms_update(obs_rms, traj.obs_flat) if cfg.norm_obs else obs_rms
            new_priv_rms = (
                rms_update(priv_rms, traj.priv_flat)
                if (cfg.norm_obs and cfg.asymmetric)
                else priv_rms
            )
            new_params = AgentParams(
                actor=new_actor,
                critic=new_critic,
                obs_rms=new_obs_rms,
                priv_rms=new_priv_rms,
            )

            # ---- 5. Logging ----
            done_f = traj.done.astype(jnp.float32)
            trunc_f = traj.truncated.astype(jnp.float32)
            n_done = jnp.sum(done_f)
            has_done = n_done > jnp.float32(0.0)
            denom = jnp.maximum(n_done, jnp.float32(1.0))
            mean_ret = jnp.where(has_done, jnp.sum(traj.ep_return * done_f) / denom, jnp.float32(jnp.nan))
            mean_len = jnp.where(has_done, jnp.sum(traj.ep_length * done_f) / denom, jnp.float32(jnp.nan))
            trunc_rate = jnp.where(has_done, jnp.sum(trunc_f * done_f) / denom, jnp.float32(jnp.nan))
            returned_ret = jnp.mean(traj.returned_return[-1])
            mean_step_r = jnp.mean(traj.reward)

            metrics = _UpdateMetrics(
                mean_return=mean_ret,
                returned_return=returned_ret,
                mean_length=mean_len,
                truncation_rate=trunc_rate,
                completed_episodes=n_done,
                mean_step_reward=mean_step_r,
                pg_loss=pg_l,
                vf_loss=vf_l,
                entropy=ent_m,
                approx_kl=kl_m,
                clip_frac=clip_m,
                grad_norm=gn_m,
                skipped_fraction=skip_m,
                lr=cur_lr,
            )

            next_ts = _TrainState(
                params=new_params,
                opt_state=new_opt_state,
                env_state=next_env_s,
                obs_flat=next_o_flat,
                priv_flat=next_p_flat,
                first=next_first,
                actor_carry=next_a_carry,
                critic_carry=next_c_carry,
                ret_norm=new_ret_norm,
                key=k_next,
            )
            return next_ts, metrics

        final_ts, metrics_seq = jax.lax.scan(update_step, init_ts, jnp.arange(num_updates))
        return final_ts.params, metrics_seq

    return PPOProgram(_train, ac, priv_dim, steps_per_update, num_updates, eff_mb)


@full_precision
def train_ppo(
    env: Env,
    params: Any = None,
    cfg: PPOConfig | None = None,
    *,
    deterministic: bool = True,
    key: jax.Array | None = None,
) -> tuple[AgentParams, Policy, dict[str, Any]]:
    """Train a PPO agent end-to-end inside a single ``jax.jit`` + ``jax.lax.scan`` loop.

    Args:
        env: any ``physical_gym.core.Env`` instance.
        params: environment params pytree (defaults to ``env.default_params()``).
        cfg: :class:`PPOConfig` hyperparameters (defaults to ``PPOConfig()``).
        deterministic: the returned policy takes the mean action (the most likely one of a discrete
            action). False: it samples, as during training. Training itself does not depend on this.
        key: random key of the run (default: made from ``cfg.seed``).

    Returns:
        ``(trained_params, policy, history)`` where ``policy`` is a
        ``physical_gym.core.Policy(apply, init_carry)`` ready for ``rollout()`` and
        ``export_rollout()``, and ``history`` is a JSON-serializable dict with config,
        summary, and per-update learning curves.
    """
    cfg = PPOConfig() if cfg is None else cfg
    if params is None:
        params = env.default_params()
        if cfg.batched_params:
            from physical_gym.core.env import tile_params
            params = tile_params(params, cfg.num_envs)

    train, ac, priv_dim, steps_per_update, num_updates, eff_mb = make_ppo(env, params, cfg)
    actual_timesteps = num_updates * steps_per_update
    _train_jitted = jax.jit(train)

    t0 = time.perf_counter()
    trained_params, metrics_seq = _train_jitted(params, jax.random.PRNGKey(cfg.seed) if key is None else key)
    jax.block_until_ready(trained_params)
    wall_s = time.perf_counter() - t0

    # Convert metrics to plain JSON-friendly Python lists
    def _to_list(arr):
        vals = np.asarray(arr, dtype=np.float64).tolist()
        return [None if (isinstance(v, float) and not math.isfinite(v)) else v for v in vals]

    timesteps = [(i + 1) * steps_per_update for i in range(num_updates)]
    curves = {
        "timesteps": timesteps,
        "mean_return": _to_list(metrics_seq.mean_return),
        "returned_return": _to_list(metrics_seq.returned_return),
        "mean_length": _to_list(metrics_seq.mean_length),
        "truncation_rate": _to_list(metrics_seq.truncation_rate),
        "completed_episodes": [int(round(v)) for v in np.asarray(metrics_seq.completed_episodes)],
        "mean_step_reward": _to_list(metrics_seq.mean_step_reward),
        "pg_loss": _to_list(metrics_seq.pg_loss),
        "vf_loss": _to_list(metrics_seq.vf_loss),
        "entropy": _to_list(metrics_seq.entropy),
        "approx_kl": _to_list(metrics_seq.approx_kl),
        "clip_frac": _to_list(metrics_seq.clip_frac),
        "grad_norm": _to_list(metrics_seq.grad_norm),
        "skipped_fraction": _to_list(metrics_seq.skipped_fraction),
        "lr": _to_list(metrics_seq.lr),
    }

    valid_rets = [v for v in curves["mean_return"] if v is not None]
    valid_trunc = [v for v in curves["truncation_rate"] if v is not None]
    dev = jax.devices()[0]
    _nonfinite = float(np.mean(np.asarray(metrics_seq.skipped_fraction)))
    if _nonfinite > cfg.max_nonfinite_fraction:
        raise FloatingPointError(
            f"PPO: {100.0 * _nonfinite:.1f} % of the gradient steps were not finite and were skipped "
            f"(more than the {100.0 * cfg.max_nonfinite_fraction:.1f} % allowed). The usual cause is an environment or "
            "an observation that returns NaN or infinity. To train anyway, raise max_nonfinite_fraction.")
    history = {
        "config": {
            **dataclasses.asdict(cfg),
            "env_name": env.name,
            "obs_level": getattr(env, "obs_level", "full"),
            "obs_dim": ac.obs_dim,
            "priv_dim": priv_dim,
            "action_head_dim": ac.action_adapter.head_dim,
            "action_cont_dim": ac.action_adapter.cont_dim,
            "effective_minibatches": eff_mb,
            "num_updates": num_updates,
            "actual_timesteps": actual_timesteps,
            "device_platform": dev.platform,
            "device_kind": getattr(dev, "device_kind", str(dev)),
        },
        "summary": {                              # returns here and in "curves": training episodes, with exploration noise; no score
            "nonfinite_update_fraction": _nonfinite,
            "initial_return": valid_rets[0] if valid_rets else None,
            "final_return": valid_rets[-1] if valid_rets else None,
            "best_return": max(valid_rets) if valid_rets else None,
            "initial_truncation_rate": valid_trunc[0] if valid_trunc else None,
            "final_truncation_rate": valid_trunc[-1] if valid_trunc else None,
            "initial_step_reward": curves["mean_step_reward"][0],
            "final_step_reward": curves["mean_step_reward"][-1],
            "total_episodes": int(sum(curves["completed_episodes"])),
            "wall_time_s": wall_s,
            "steps_per_sec": actual_timesteps / max(wall_s, 1e-9),
        },
        "curves": curves,
    }

    policy = ac.make_policy(default_params=trained_params, deterministic=deterministic)
    return trained_params, policy, history


@full_precision
def evaluate_policy(
    env: Env,
    params: Any,
    policy: Policy,
    policy_params: Any,
    key: jax.Array,
    num_steps: int,
    num_envs: int = 8,
    *,
    auto_reset: bool = True,
) -> dict[str, Any]:
    """Evaluate a trained policy via ``physical_gym.core.rollout``.

    Reports both episode return/length and fixed-physical-time survival metrics
    (truncation/horizon-completion rate, early-termination & overflow counts,
    active steps, and per-active-step cost breakdown). With auto_reset=False
    the truncation rate uses all initial episodes, including those still active
    at the evaluation cutoff. With auto_reset=True it uses completed episodes.
    """
    traj, _ = pg_rollout(
        env,
        params,
        policy,
        key,
        num_steps=num_steps,
        num_envs=num_envs,
        policy_params=policy_params,
        auto_reset=auto_reset,
        episode_stats=True,
    )
    rewards = np.asarray(traj.reward, dtype=np.float64)
    done_raw = np.asarray(traj.done, dtype=bool)
    active = (
        np.ones_like(done_raw, dtype=bool)
        if auto_reset
        else ~np.asarray(traj.info["frozen"], dtype=bool)
    )
    done = done_raw & active
    trunc = (
        np.asarray(traj.info["truncated"], dtype=bool) & done
        if "truncated" in traj.info
        else np.zeros_like(done, dtype=bool)
    )
    n_done = int(done.sum())
    n_trunc = int(trunc.sum())
    n_early_term = n_done - n_trunc
    n_episodes = n_done if auto_reset else num_envs
    n_active = int(active.sum())

    if auto_reset and "episode_return" in traj.info:
        ep_rets = np.asarray(traj.info["episode_return"], dtype=np.float64)[done]
        ep_lens = np.asarray(traj.info["episode_length"], dtype=np.float64)[done]
    else:
        ep_rets = (rewards * active).sum(axis=0)
        ep_lens = active.sum(axis=0).astype(np.float64)

    costs_per_step: dict[str, float] = {}
    if "costs" in traj.info and isinstance(traj.info["costs"], dict) and n_active > 0:
        for k, v in traj.info["costs"].items():
            costs_per_step[k] = float(np.asarray(v, dtype=np.float64)[active].mean())

    overflow_count = (
        int(np.sum(np.asarray(traj.info["overflow"], dtype=bool) & active))
        if "overflow" in traj.info
        else None
    )

    return {
        "eval_auto_reset": bool(auto_reset),
        "eval_episodes": int(n_episodes),
        "eval_completed_episodes": n_done,
        "eval_num_envs": int(num_envs),
        "eval_num_steps": int(num_steps),
        "eval_active_steps": n_active,
        "eval_mean_return": float(ep_rets.mean()) if len(ep_rets) > 0 else None,
        "eval_std_return": float(ep_rets.std()) if len(ep_rets) > 0 else None,
        "eval_mean_length": float(ep_lens.mean()) if len(ep_lens) > 0 else None,
        "eval_mean_step_reward": float(rewards[active].mean()) if n_active > 0 else None,
        "eval_reached_horizon": n_trunc,
        "eval_early_terminations": n_early_term,
        "eval_truncation_rate": float(n_trunc / n_episodes) if n_episodes > 0 else None,
        "eval_overflow_count": overflow_count,
        "eval_costs_per_active_step": costs_per_step,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _configure_device(device: str) -> None:
    d = device.lower()
    if d == "auto":
        return
    if d == "cpu":
        jax.config.update("jax_platforms", "cpu")
    elif d in ("gpu", "cuda"):
        jax.config.update("jax_platforms", "cuda")
    else:
        raise ValueError(f"Unsupported --device {device!r}; choose auto, cpu, gpu, or cuda")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PureJaxRL-style PPO trainer for physical_gym")
    p.add_argument("--env", type=str, default="toy-tank-v1",
                   help="Registered env name")
    p.add_argument("--obs-level", type=str, default=None,
                   help="Observation track (full, sensors, sensors_ideal)")
    p.add_argument("--env-kwargs", type=str, default="{}",
                   help="Extra JSON kwargs passed to physical_gym.make()")
    p.add_argument("--recurrent", action="store_true", help="Use Recurrent GRU Actor-Critic")
    p.add_argument("--asymmetric", action="store_true", help="Feed privileged state to critic only")
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--num-steps", type=int, default=128)
    p.add_argument("--total-timesteps", type=int, default=100_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--no-anneal-lr", action="store_true")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--num-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--no-norm-obs", action="store_true")
    p.add_argument("--no-norm-reward", action="store_true")
    p.add_argument("--reward-clip", type=float, default=0.0,
                   help="clip the scaled reward at +-this value; 0 (default) does not clip")
    p.add_argument("--center-neg-reward", action="store_true",
                   help="subtract min(running mean step reward, 0) from the reward before scaling. Off by default: "
                        "it pays the agent for every step it stays alive and so changes the objective")
    p.add_argument("--no-center-neg-reward", action="store_true",
                   help="Disable negative-reward centering while retaining the selected reward normalization")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "gpu", "cuda"))
    p.add_argument("--out-dir", type=str, default=None, help="Directory to save metrics.json")
    p.add_argument("--eval-steps", type=int, default=0,
                   help="If >0, run post-training evaluation rollout via core.rollout")
    p.add_argument("--eval-stochastic", action="store_true",
                   help="Sample the actions of the evaluation as in training (default: mean action, no exploration noise)")
    p.add_argument("--eval-fixed-cohort", action="store_true",
                   help="Stop each evaluation trajectory at its first termination or truncation")
    p.add_argument("--eval-seed", type=int, default=None,
                   help="Hold the evaluation RNG fixed across training seeds (default: training seed + 99999)")
    p.add_argument("--eval-num-envs", type=int, default=None,
                   help="Independent evaluation batch size (default: min(16, training batch size))")
    args = p.parse_args(argv)
    if args.eval_num_envs is not None and args.eval_num_envs <= 0:
        p.error("--eval-num-envs must be positive")
    return args


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Command line: train, evaluate and write metrics.json."""
    args = _parse_args(argv)
    _configure_device(args.device)

    env_kw = json.loads(args.env_kwargs)
    if args.obs_level is not None:
        env_kw["obs_level"] = args.obs_level
    env = make(args.env, **env_kw)
    params = env.default_params()

    cfg = PPOConfig(
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        total_timesteps=args.total_timesteps,
        lr=args.lr,
        anneal_lr=not args.no_anneal_lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        num_epochs=args.num_epochs,
        num_minibatches=args.num_minibatches,
        clip_eps=args.clip_eps,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm,
        hidden_dim=args.hidden_dim,
        recurrent=args.recurrent,
        asymmetric=args.asymmetric,
        norm_obs=not args.no_norm_obs,
        norm_reward=not args.no_norm_reward,
        center_neg_reward=args.center_neg_reward and not args.no_center_neg_reward,
        reward_clip=args.reward_clip,
        seed=args.seed,
    )

    trained_params, policy, history = train_ppo(env, params, cfg, deterministic=not args.eval_stochastic)

    if args.eval_steps > 0:
        eval_seed = args.seed + 99_999 if args.eval_seed is None else args.eval_seed
        eval_stats = evaluate_policy(
            env,
            params,
            policy,
            trained_params,
            jax.random.PRNGKey(eval_seed),
            num_steps=args.eval_steps,
            num_envs=min(16, cfg.num_envs) if args.eval_num_envs is None else args.eval_num_envs,
            auto_reset=not args.eval_fixed_cohort,
        )
        eval_stats["eval_seed"] = eval_seed
        eval_stats["eval_deterministic"] = not args.eval_stochastic
        history["eval"] = eval_stats

    s = history["summary"]
    c = history["config"]
    print(
        f"[PPO] env={c['env_name']} obs={c['obs_level']} "
        f"recurrent={c['recurrent']} asymmetric={c['asymmetric']} "
        f"device={c['device_platform']} "
        f"steps={c['actual_timesteps']} ({c['num_updates']} updates) "
        f"time={s['wall_time_s']:.2f}s ({s['steps_per_sec']:.0f} step/s)"
    )
    print(
        f"      episodes={s['total_episodes']} "
        f"return while training, with exploration noise: init={s['initial_return']} -> final={s['final_return']} (best={s['best_return']}) "
        f"step_reward: {s['initial_step_reward']:.4f} -> {s['final_step_reward']:.4f}"
    )

    if args.out_dir is not None:
        out_path = Path(args.out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        metrics_file = out_path / "metrics.json"
        metrics_file.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(f"      saved metrics -> {metrics_file}")

    return history


if __name__ == "__main__":
    main()

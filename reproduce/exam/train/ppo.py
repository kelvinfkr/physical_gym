# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""PureJaxRL-style end-to-end ``jax.jit`` + ``jax.lax.scan`` PPO trainer.

Works unchanged across all ``physical_gym`` environments via the generic pytree observation flattener and hybrid action adapter.
Supports MLP & Recurrent GRU policies, Asymmetric Critic (``WithPrivileged`` inside ``AutoReset``),
and exact time-limit truncation bootstrapping in GAE.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from physical_gym.core.env import Env
from physical_gym.core.wrappers import AutoReset, EpisodeStats, VecEnv, WithPrivileged, costly_reset

from physical_gym.train.networks import (
    ActorCritic,
    AdamState,
    AgentParams,
    adam_init,
    adam_update,
    rms_update,
)
from physical_gym.train.spaces_util import ActionAdapter, ObsFlattener, sanitize_array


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

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Pure-JAX MLP & Recurrent GRU Actor-Critic networks, Asymmetric Critic, and Adam optimizer.

Zero external ML library dependencies (only ``jax`` and ``numpy``). Trained policies implement
``physical_gym.core.Policy(apply, init_carry)`` so they plug directly into ``rollout()`` and
``export_rollout()``.
"""
from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from physical_gym.core.rollout import Policy

from .spaces_util import ActionAdapter, DistParams, ObsFlattener, sanitize_array


# ---------------------------------------------------------------------------
# Running mean / variance normalizer (Welford parallel update)
# ---------------------------------------------------------------------------

class RunningNormState(NamedTuple):
    """Running mean, variance and number of samples."""
    mean: jax.Array
    var: jax.Array
    count: jax.Array
    rest: jax.Array | None = None    # what float32 has cut off the mean so far (None: a state from before this field)


def rms_init(dim: int) -> RunningNormState:
    """Statistics before the first sample."""
    return RunningNormState(
        mean=jnp.zeros((dim,), jnp.float32),
        var=jnp.ones((dim,), jnp.float32),
        count=jnp.float32(1e-4),
        rest=jnp.zeros((dim,), jnp.float32),
    )


def rms_update(state: RunningNormState, x: jax.Array) -> RunningNormState:
    """Update running statistics with a batch ``x`` of shape ``[..., dim]``. The mean is a compensated sum: after many updates one
    step is smaller than the last digit of the mean, and without ``rest`` the mean would stop moving."""
    dim = state.mean.shape[0]
    if dim == 0:
        return state
    flat = x.reshape((-1, dim)).astype(jnp.float32)
    b_mean = jnp.mean(flat, axis=0)
    b_var = jnp.var(flat, axis=0)
    b_cnt = jnp.float32(flat.shape[0])
    delta = b_mean - state.mean
    tot = state.count + b_cnt
    step = delta * (b_cnt / tot) + (0.0 if state.rest is None else state.rest)
    new_mean = state.mean + step
    rest = None if state.rest is None else step - (new_mean - state.mean)
    m2 = (
        state.var * state.count
        + b_var * b_cnt
        + jnp.square(delta) * (state.count * b_cnt / tot)
    )
    new_var = jnp.maximum(m2 / tot, 1e-8)
    return RunningNormState(new_mean, new_var, tot, rest)


def rms_normalize(state: RunningNormState, x: jax.Array, clip: float = 10.0) -> jax.Array:
    """Standardise `x` and clip it to +-`clip`."""
    if state.mean.shape[0] == 0:
        return x
    return jnp.clip((x - state.mean) / jnp.sqrt(state.var + 1e-8), -clip, clip)


# ---------------------------------------------------------------------------
# Pure-JAX linear layer & GRU cell
# ---------------------------------------------------------------------------

class DenseParams(NamedTuple):
    """Weight and bias of a linear layer."""
    w: jax.Array
    b: jax.Array


class GRUParams(NamedTuple):
    """Weights of a gated recurrent unit, its three gates side by side."""
    w_x: jax.Array  # [in_dim, 3 * hidden_dim]
    b_x: jax.Array  # [3 * hidden_dim]
    w_h: jax.Array  # [hidden_dim, 3 * hidden_dim]
    b_h: jax.Array  # [3 * hidden_dim]


def _orthogonal_init(key: jax.Array, shape: tuple[int, int], scale: float) -> jax.Array:
    rows, cols = shape
    n_max = max(rows, cols)
    n_min = min(rows, cols)
    a = jax.random.normal(key, (n_max, n_min), jnp.float32)
    q, r = jnp.linalg.qr(a, mode="reduced")
    d = jnp.diag(r)
    q = q * jnp.where(d >= 0.0, 1.0, -1.0)[None, :]
    w = q if rows >= cols else q.T
    return (w * jnp.float32(scale)).astype(jnp.float32)


def dense_init(key: jax.Array, in_dim: int, out_dim: int, scale: float = math.sqrt(2.0)) -> DenseParams:
    """Linear layer with orthogonal weights and zero bias."""
    w = _orthogonal_init(key, (in_dim, out_dim), scale)
    b = jnp.zeros((out_dim,), jnp.float32)
    return DenseParams(w, b)


def dense_apply(p: DenseParams, x: jax.Array) -> jax.Array:
    """x W + b."""
    return x @ p.w + p.b


def gru_init(key: jax.Array, in_dim: int, hidden_dim: int) -> GRUParams:
    """Gated recurrent unit with orthogonal weights and zero bias."""
    ks = jax.random.split(key, 6)
    w_x = jnp.concatenate([_orthogonal_init(ks[i], (in_dim, hidden_dim), 1.0) for i in range(3)], axis=-1)
    w_h = jnp.concatenate([_orthogonal_init(ks[3 + i], (hidden_dim, hidden_dim), 1.0) for i in range(3)], axis=-1)
    b_x = jnp.zeros((3 * hidden_dim,), jnp.float32)
    b_h = jnp.zeros((3 * hidden_dim,), jnp.float32)
    return GRUParams(w_x, b_x, w_h, b_h)


def gru_step(p: GRUParams, h: jax.Array, x: jax.Array, done: jax.Array) -> jax.Array:
    """Single-step GRU update with episode-boundary carry reset where ``done`` is True."""
    h = jnp.where(jnp.asarray(done, jnp.bool_)[..., None], jnp.zeros_like(h), h)
    x_gates = x @ p.w_x + p.b_x
    h_gates = h @ p.w_h + p.b_h
    xz, xr, xn = jnp.split(x_gates, 3, axis=-1)
    hz, hr, hn = jnp.split(h_gates, 3, axis=-1)
    z = jax.nn.sigmoid(xz + hz)
    r = jax.nn.sigmoid(xr + hr)
    n = jnp.tanh(xn + r * hn)
    return (1.0 - z) * n + z * h


# ---------------------------------------------------------------------------
# Actor-Critic parameter containers & forward passes
# ---------------------------------------------------------------------------

class TrunkParams(NamedTuple):
    """Hidden layers of a network."""
    fc1: DenseParams
    gru: Any  # GRUParams if recurrent else ()
    fc2: DenseParams


class ActorParams(NamedTuple):
    """Hidden layers, output layer and log standard deviation of the actor."""
    trunk: TrunkParams
    head: DenseParams
    log_std: jax.Array  # [cont_dim]


class CriticParams(NamedTuple):
    """Hidden layers and output layer of the critic."""
    trunk: TrunkParams
    head: DenseParams


class AgentParams(NamedTuple):
    """Actor, critic and the statistics of their inputs."""
    actor: ActorParams
    critic: CriticParams
    obs_rms: RunningNormState
    priv_rms: RunningNormState


def _trunk_init(key: jax.Array, in_dim: int, hidden_dim: int, recurrent: bool) -> TrunkParams:
    k1, k2, k3 = jax.random.split(key, 3)
    fc1 = dense_init(k1, in_dim, hidden_dim, scale=math.sqrt(2.0))
    gru = gru_init(k2, hidden_dim, hidden_dim) if recurrent else ()
    fc2 = dense_init(k3, hidden_dim, hidden_dim, scale=math.sqrt(2.0))
    return TrunkParams(fc1, gru, fc2)


def _trunk_step(p: TrunkParams, carry: Any, x: jax.Array, done: jax.Array, recurrent: bool) -> tuple[jax.Array, Any]:
    h = jnp.tanh(dense_apply(p.fc1, x))
    if recurrent:
        carry = gru_step(p.gru, carry, h, done)
        h = carry
    h = jnp.tanh(dense_apply(p.fc2, h))
    return h, carry


def _trunk_scan(
    p: TrunkParams, init_carry: Any, x_seq: jax.Array, first_seq: jax.Array, recurrent: bool
) -> tuple[jax.Array, Any]:
    """Forward a sequence ``x_seq`` of shape ``[T, B, in_dim]``."""
    if not recurrent:
        h = jnp.tanh(dense_apply(p.fc1, x_seq))
        h = jnp.tanh(dense_apply(p.fc2, h))
        return h, init_carry

    # Project inputs in parallel before scanning the GRU
    x_proj = jnp.tanh(dense_apply(p.fc1, x_seq))

    def body(carry, inp):
        xp, first = inp
        carry = gru_step(p.gru, carry, xp, first)
        return carry, carry

    last_carry, h_seq = jax.lax.scan(body, init_carry, (x_proj, first_seq))
    out_seq = jnp.tanh(dense_apply(p.fc2, h_seq))
    return out_seq, last_carry


class ActorCritic:
    """Stateless specification binding spaces, MLP/GRU trunks, and asymmetric critic wiring.

    The actor strictly sees ONLY ``obs`` (and its own ``actor`` parameters + ``obs_rms``).
    When ``asymmetric=True``, the critic receives ``concat([obs_norm, priv_norm])`` using
    separate ``critic`` parameters so privileged information never leaks into the policy.
    """

    def __init__(
        self,
        obs_flattener: ObsFlattener,
        action_adapter: ActionAdapter,
        *,
        priv_dim: int = 0,
        hidden_dim: int = 64,
        recurrent: bool = False,
        asymmetric: bool = False,
        norm_obs: bool = True,
        init_log_std: float = -0.5,
    ):
        self.obs_flattener = obs_flattener
        self.action_adapter = action_adapter
        self.obs_dim = obs_flattener.dim
        self.priv_dim = int(priv_dim) if asymmetric else 0
        self.hidden_dim = int(hidden_dim)
        self.recurrent = bool(recurrent)
        self.asymmetric = bool(asymmetric)
        self.norm_obs = bool(norm_obs)
        self.init_log_std = float(init_log_std)
        self.critic_in_dim = self.obs_dim + self.priv_dim

    def init(self, key: jax.Array) -> AgentParams:
        k_at, k_ah, k_ct, k_ch = jax.random.split(key, 4)
        a_trunk = _trunk_init(k_at, self.obs_dim, self.hidden_dim, self.recurrent)
        a_head = dense_init(k_ah, self.hidden_dim, self.action_adapter.head_dim, scale=0.01)
        log_std = jnp.full((self.action_adapter.cont_dim,), self.init_log_std, jnp.float32)
        actor = ActorParams(a_trunk, a_head, log_std)

        c_trunk = _trunk_init(k_ct, self.critic_in_dim, self.hidden_dim, self.recurrent)
        c_head = dense_init(k_ch, self.hidden_dim, 1, scale=1.0)
        critic = CriticParams(c_trunk, c_head)

        return AgentParams(
            actor=actor,
            critic=critic,
            obs_rms=rms_init(self.obs_dim),
            priv_rms=rms_init(self.priv_dim),
        )

    def init_actor_carry(self, batch_size: int) -> Any:
        if not self.recurrent:
            return ()
        return jnp.zeros((int(batch_size), self.hidden_dim), jnp.float32)

    def init_critic_carry(self, batch_size: int) -> Any:
        if not self.recurrent:
            return ()
        return jnp.zeros((int(batch_size), self.hidden_dim), jnp.float32)

    def _norm_obs(self, obs_rms: RunningNormState, obs_flat: jax.Array) -> jax.Array:
        return rms_normalize(obs_rms, obs_flat) if self.norm_obs else obs_flat

    def _critic_input(
        self, obs_rms: RunningNormState, priv_rms: RunningNormState, obs_flat: jax.Array, priv_flat: jax.Array
    ) -> jax.Array:
        o = self._norm_obs(obs_rms, obs_flat)
        if not self.asymmetric:
            return o
        p = sanitize_array(priv_flat)
        p = rms_normalize(priv_rms, p) if self.norm_obs else p
        return jnp.concatenate([o, p], axis=-1)

    # ---- single-step forward passes (used during rollout & inference) ----

    def actor_step(
        self, actor_params: ActorParams, obs_rms: RunningNormState, carry: Any, obs_flat: jax.Array, done: jax.Array
    ) -> tuple[DistParams, Any]:
        o = self._norm_obs(obs_rms, obs_flat)
        h, new_carry = _trunk_step(actor_params.trunk, carry, o, done, self.recurrent)
        head = dense_apply(actor_params.head, h)
        return DistParams(head=head, log_std=actor_params.log_std), new_carry

    def critic_step(
        self,
        critic_params: CriticParams,
        obs_rms: RunningNormState,
        priv_rms: RunningNormState,
        carry: Any,
        obs_flat: jax.Array,
        priv_flat: jax.Array,
        done: jax.Array,
    ) -> tuple[jax.Array, Any]:
        c_in = self._critic_input(obs_rms, priv_rms, obs_flat, priv_flat)
        h, new_carry = _trunk_step(critic_params.trunk, carry, c_in, done, self.recurrent)
        val = dense_apply(critic_params.head, h)[..., 0]
        return val, new_carry

    # ---- sequence forward passes (used during PPO update) ----

    def actor_scan(
        self,
        actor_params: ActorParams,
        obs_rms: RunningNormState,
        init_carry: Any,
        obs_flat_seq: jax.Array,
        first_seq: jax.Array,
    ) -> tuple[DistParams, Any]:
        o = self._norm_obs(obs_rms, obs_flat_seq)
        h_seq, last_carry = _trunk_scan(actor_params.trunk, init_carry, o, first_seq, self.recurrent)
        head = dense_apply(actor_params.head, h_seq)
        return DistParams(head=head, log_std=actor_params.log_std), last_carry

    def critic_scan(
        self,
        critic_params: CriticParams,
        obs_rms: RunningNormState,
        priv_rms: RunningNormState,
        init_carry: Any,
        obs_flat_seq: jax.Array,
        priv_flat_seq: jax.Array,
        first_seq: jax.Array,
    ) -> tuple[jax.Array, Any]:
        c_in = self._critic_input(obs_rms, priv_rms, obs_flat_seq, priv_flat_seq)
        h_seq, last_carry = _trunk_scan(critic_params.trunk, init_carry, c_in, first_seq, self.recurrent)
        val_seq = dense_apply(critic_params.head, h_seq)[..., 0]
        return val_seq, last_carry

    # ---- physical_gym.core.Policy adapter ----

    def make_policy(self, default_params: AgentParams | None = None, *, deterministic: bool = True) -> Policy:
        """Build a ``physical_gym.core.Policy(apply, init_carry)`` compatible with ``rollout``
        and ``export_rollout``.

        Strictly uses only ``params.actor`` and ``params.obs_rms`` (never accesses ``critic``
        or privileged inputs).
        """
        obs_flattener = self.obs_flattener
        action_adapter = self.action_adapter

        def apply(policy_params, carry, obs, done, key):
            p = default_params if policy_params is None else policy_params
            if p is None:
                raise ValueError("Policy requires policy_params (or default_params passed to make_policy)")
            obs_flat = obs_flattener(obs)
            dp, new_carry = self.actor_step(p.actor, p.obs_rms, carry, obs_flat, done)
            act = action_adapter.mode(dp) if deterministic else action_adapter.sample(dp, key)
            return act, new_carry

        return Policy(apply=apply, init_carry=self.init_actor_carry)


# ---------------------------------------------------------------------------
# Pure-JAX Adam optimizer + global-norm gradient clipping
# ---------------------------------------------------------------------------

class AdamState(NamedTuple):
    """Step count and moments of Adam."""
    step: jax.Array
    m: Any
    v: Any


def adam_init(params: Any) -> AdamState:
    """Adam state before the first update."""
    zeros = jax.tree.map(jnp.zeros_like, params)
    return AdamState(step=jnp.int32(0), m=zeros, v=zeros)


def clip_by_global_norm(grads: Any, max_norm: float) -> tuple[Any, jax.Array]:
    """Clip a gradient pytree by its global L2 norm."""
    leaves = jax.tree.leaves(grads)
    sq_sum = sum((jnp.sum(jnp.square(g.astype(jnp.float32))) for g in leaves), jnp.float32(0.0))
    global_norm = jnp.sqrt(sq_sum)
    if max_norm is None or max_norm <= 0:
        return grads, global_norm
    scale = jnp.minimum(jnp.float32(1.0), jnp.float32(max_norm) / (global_norm + jnp.float32(1e-8)))
    clipped = jax.tree.map(lambda g: g * scale, grads)
    return clipped, global_norm


def adam_update(
    params: Any,
    grads: Any,
    opt_state: AdamState,
    lr: jax.Array | float,
    *,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-5,
    max_grad_norm: float = 0.5,
) -> tuple[Any, AdamState, jax.Array]:
    """Perform one Adam step with global-norm gradient clipping."""
    grads, grad_norm = clip_by_global_norm(grads, max_grad_norm)
    step = opt_state.step + jnp.int32(1)
    step_f = step.astype(jnp.float32)
    m = jax.tree.map(lambda mi, gi: b1 * mi + (1.0 - b1) * gi, opt_state.m, grads)
    v = jax.tree.map(lambda vi, gi: b2 * vi + (1.0 - b2) * jnp.square(gi), opt_state.v, grads)
    m_hat_scale = 1.0 / (1.0 - jnp.power(jnp.float32(b1), step_f))
    v_hat_scale = 1.0 / (1.0 - jnp.power(jnp.float32(b2), step_f))
    lr_f = jnp.asarray(lr, jnp.float32)
    new_params = jax.tree.map(
        lambda pi, mi, vi: pi - lr_f * (mi * m_hat_scale) / (jnp.sqrt(vi * v_hat_scale) + eps),
        params,
        m,
        v,
    )
    return new_params, AdamState(step=step, m=m, v=v), grad_norm

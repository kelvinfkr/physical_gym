# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-FileCopyrightText: 2024 Danijar Hafner
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0 AND MIT
"""A small DreamerV3 for vector observations (tier T1: the model is learned from plant data).

Reference (equation, table and page numbers of arXiv:2301.04104v2):

* D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap, "Mastering Diverse Domains through World Models".
  Eq. 1 recurrent state-space model; Eq. 2-3 prediction, dynamics and representation losses (KL
  balance, free bits of 1 nat, categoricals mixed with 1% uniform); Eq. 4-5 critic and lambda-returns;
  Eq. 6 Reinforce actor loss with a fixed entropy scale; Eq. 7 return normalisation by the 5th-95th
  percentile range; Eq. 8-9 symlog; Eq. 10-11 symexp two-hot regression; Table 3 model sizes;
  Table 4 hyperparameters.

Where the paper leaves a detail open, this file follows the authors' implementation
(https://github.com/danijar/dreamerv3): block GRU layout, RMSNorm + SiLU, action distribution
(Normal with tanh mean, standard deviation in [0.1, 1]), LaProp with adaptive gradient clipping,
two-hot read-out by a symmetric sum, squared error without the factor 1/2 of Eq. 8, latent states kept
in the replay buffer and refreshed after every update. The code is written for this package (functional
JAX, no external network library) but is adapted from that implementation, whose notice is reproduced
at the end of this docstring.

Differences from the paper, all of them visible in ``DreamerConfig``:

* the model is the "1M" size of the authors' configuration file, below the smallest size of Table 3;
* the learning rate is 3e-4 instead of 4e-5, and its warm-up is shortened for small budgets;
* a batch holds 32 windows of 32 rows instead of 16 of 64, and behaviour is learned in imagination from the
  last 8 rows of each window instead of all of them (``batch_size=16, batch_length=64, imag_last=0`` is the
  paper's setting; on Pendulum without the speed reading it was no better and 30% slower on one L40S);
* the observation vector is standardised with the mean and deviation of the warm-up data, frozen
  afterwards, before the symlog (``obs_norm=False`` gives the paper's plain symlog). Plant sensors
  come in SI units and symlog alone cannot resolve a signal that varies by 1e-3 around 1. Model states
  stored during the warm-up were filtered in the raw units, by the untrained network; like every stored
  state they are written again when a window that covers them is replayed;
* ``action_repeat`` > 1 holds a decision for several plant steps, as the paper does through its environment wrappers; every plant
  step is counted, and a hold ends with its episode: the first step of the next one gets a new decision, in training as in scoring;
* the learning rate falls linearly to zero over the run (``lr_end=1``: constant, as in the paper). LaProp steps have the size of
  the learning rate however small the gradient is, so a policy that has solved the task keeps drifting: on Pendulum without the
  speed reading 17% of the checkpoints in the second half of 8 runs had lost the swing-up again, with the decay 2%;
* ``known_clock=True`` (off by default) gives the number of steps left, which is public and needs no model, to the prior, the
  posterior and all heads; in imagination it is counted down exactly. The paper has no such input. Without it a long episode that
  ends with a large cost at a deadline is not foreseen: the latent clock is too blurred to tell the last step from those before;
* ``std_scale`` < 1 (default 1, the paper) shrinks the range of the action's standard deviation. The paper's floor of 0.1 can be too much for a
  task that needs fine control. Noise that costs one controller much can cost a more robust one nothing,
  so test it before lowering the floor;
* replay is uniform over stored sequences (no online queue);
* the discount is that of the task (``pair.gamma``) unless ``gamma`` is set (the paper uses 0.997).

When to use it: few plant steps, a hidden state that has to be remembered, no useful simulator. On Pendulum, with or without the speed
reading, 20,000 steps are enough; recurrent PPO is worse after 200,000. When not to: plant steps are cheap (about 1,300 plant steps/s and
300 updates/s over five seeds on one L40S), or a simple rule is already near the optimum. A large cost that comes only at the end of a long
episode is learned poorly at small budgets; a potential-based reward or held actions helped there, ``known_clock`` only
without them. Do not hold actions that are increments of a command: the increment is applied again at every step.

Everything (plants, replay, updates, imagination) lives on the device; a run is one jit-compiled
program and ``train_seeds`` runs several training seeds in one ``vmap``.

    policy, snaps, metrics, usage = train(pair, Config(), key, budget=50_000)
    act_fn, init_carry = make_act(pair, Config())
    action, carry = act_fn(policy, init_carry(policy), obs, first, key)      # one environment

---------------------------------------------------------------------------------------------------
Copyright (c) 2024 Danijar Hafner

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
---------------------------------------------------------------------------------------------------
"""
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from .common import ObsFlattener, scan_with_checkpoints
from .plant import VecPlant
from ..core.spaces import Discrete
from ..device import full_precision

__all__ = ["Config", "DreamerConfig", "DreamerPolicy", "Replay", "act_fn", "init_carry", "make_act",
           "make_program", "plan", "train", "train_seeds"]

sg = jax.lax.stop_gradient
UNIMIX = 0.01                   # Table 4: latent unimix
CLOCK = 2                       # inputs that describe the time left
STD_MIN, STD_MAX = 0.1, 1.0     # action standard deviation


@dataclass
class DreamerConfig:
    """Settings; the differences from the paper are listed in the module docstring."""
    # model size
    deter: int = 512              # recurrent units
    blocks: int = 8               # blocks of the GRU
    hidden: int = 64              # width inside the state-space model
    stoch: int = 32               # number of categorical latents
    classes: int = 4              # codes per latent
    units: int = 64               # width of encoder, decoder and heads
    enc_layers: int = 3
    dec_layers: int = 3
    rew_layers: int = 1
    con_layers: int = 1
    ac_layers: int = 3            # actor and critic
    bins: int = 255               # two-hot bins
    # data
    num_envs: int = 8             # plants stepped in parallel (halved for small budgets, see ``plan``)
    batch_size: int = 32          # B
    batch_length: int = 32        # T
    action_repeat: int = 1        # plant steps for which a decision is held (all of them are counted)
    train_ratio: float = 256.0    # replayed rows per decision; updates per decision = ratio / (B T), see ``plan``
    warmup_steps: int = 0         # plant steps before the first update; 0: see ``plan``
    capacity: int = 1_000_000     # replay rows over all plants
    known_clock: bool = False     # tell the model how much of the episode is left instead of letting it learn the clock
    obs_norm: bool = True         # standardise by the warm-up data before the symlog
    # world model, Eq. 2-3
    beta_pred: float = 1.0
    beta_dyn: float = 1.0
    beta_rep: float = 0.1
    free_nats: float = 1.0
    # actor and critic, Eq. 4-7
    imag_length: int = 15         # H
    imag_last: int = 8            # imagine from the last K rows of every window only (0: from all, as in the paper)
    gamma: float | None = None    # None: pair.gamma
    lam: float = 0.95
    beta_repval: float = 0.3
    slow_reg: float = 1.0
    slow_rate: float = 0.02       # 1 - critic EMA decay
    entropy: float = 3e-4
    std_scale: float = 1.0        # factor on the range [0.1, 1] of the action standard deviation
    ret_rate: float = 0.01        # 1 - return-range EMA decay
    ret_limit: float = 1.0
    # optimiser
    lr: float = 3e-4
    lr_warmup: int = 1000         # updates; at most a tenth of the run
    lr_end: float = 0.0           # the learning rate falls linearly to this fraction over the run (1: constant, as in the paper)
    ac_lr: float = 1.0            # learning rate of actor and critic relative to that of the world model
    agc: float = 0.3
    num_checkpoints: int = 10


Config = DreamerConfig
TRACEABLE = ("beta_pred", "beta_dyn", "beta_rep", "free_nats", "gamma", "lam", "beta_repval", "slow_reg", "slow_rate",
             "entropy", "std_scale", "ret_rate", "ret_limit", "lr", "lr_end", "ac_lr", "agc")


class DreamerPolicy(NamedTuple):
    """What is needed to act. Every size can be read off the arrays."""
    enc: Any
    dyn: Any
    pol: Any
    obs_mean: jax.Array
    obs_std: jax.Array
    fixed: jax.Array    # [episode length, plant steps per decision, std_scale]


class Replay(NamedTuple):
    """One ring per plant, rows in time order. A row is an observation with what led to it (reward,
    flags) and what was done there (action); an episode's last observation has its own row."""
    obs: jax.Array      # [N, C, O]
    act: jax.Array      # [N, C, A]  action taken at this row
    rew: jax.Array      # [N, C]     reward received on arrival
    first: jax.Array    # [N, C]     first row of an episode
    last: jax.Array     # [N, C]     last row of an episode
    term: jax.Array     # [N, C]     the episode ended here by termination, not by the time limit
    deter: jax.Array    # [N, C, D]  float16, model state after this row (start of replayed sequences)
    stoch: jax.Array    # [N, C, S]  uint8, index of the drawn code
    age: jax.Array      # [N, C]     plant steps since the start of the episode
    ptr: jax.Array      # [N]
    size: jax.Array     # [N]


class TrainState(NamedTuple):
    """Everything a training run carries from one iteration to the next."""
    params: Any
    slow: Any           # moving average of the critic
    opt: Any
    ret_lo: jax.Array
    ret_hi: jax.Array
    obs_mean: jax.Array
    obs_std: jax.Array
    buf: Replay
    plant: Any
    obs: jax.Array      # [N, O]
    rew: jax.Array      # [N] reward that led to ``obs`` (0 after a reset)
    first: jax.Array    # [N]
    carry: Any          # acting state (deter, stoch, previous action, age)
    age: jax.Array      # [N] plant steps since the start of the episode
    key: jax.Array


# ---- Eq. 8-11 ----------------------------------------------------------------------------------
def symlog(x):
    """sign(x) log(1 + |x|)."""
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


def symexp(x):
    """Inverse of `symlog`."""
    return jnp.sign(x) * jnp.expm1(jnp.abs(x))


def twohot_bins(n: int):
    """Eq. 10: symexp of [-20, 20] in n equal steps; n odd, exactly antisymmetric."""
    if n % 2 == 0:
        raise ValueError("bins must be odd")
    half = symexp(jnp.linspace(-20.0, 0.0, (n - 1) // 2 + 1, dtype=jnp.float32))
    return jnp.concatenate([half, -half[:-1][::-1]])


def _bracket(y, bins):
    """Neighbouring bins of ``y`` and the weight of the upper one; values outside go to the end bins. The
    bins are equally spaced in symlog, so the index is computed and then corrected for rounding."""
    n = bins.shape[0]
    y = jnp.clip(y, bins[0], bins[-1])
    lo = jnp.clip(jnp.floor((symlog(y) + 20.0) * ((n - 1) / 40.0)).astype(jnp.int32), 0, n - 2)
    lo = jnp.clip(lo + (y >= bins[lo + 1]).astype(jnp.int32) - (y < bins[lo]).astype(jnp.int32), 0, n - 2)
    return lo, (y - bins[lo]) / (bins[lo + 1] - bins[lo])


def twohot(y, bins):
    """Two-hot encoding of ``y`` [...] -> [..., n]."""
    n = bins.shape[0]
    lo, w = _bracket(y, bins)
    return jax.nn.one_hot(lo, n) * (1.0 - w)[..., None] + jax.nn.one_hot(lo + 1, n) * w[..., None]


def twohot_mean(logits, bins):
    """Expected value. Symmetric bins are summed in pairs, so uniform probabilities give exactly 0."""
    p = jax.nn.softmax(logits, -1)
    m = (bins.shape[0] - 1) // 2
    return p[..., m] * bins[m] + jnp.sum((p[..., :m] * bins[:m])[..., ::-1] + p[..., m + 1:] * bins[m + 1:], -1)


def twohot_loss(logits, bins, *targets):
    """Eq. 11 for one or several (target, scale) pairs: scale times the cross entropy with the two-hot code
    of the target, summed. Only the two non-zero entries are read, the code itself is never formed."""
    logp = jax.nn.log_softmax(logits, -1)
    out = 0.0
    for y, scale in targets:
        lo, w = _bracket(sg(y), bins)
        pair = jnp.take_along_axis(logp, jnp.stack([lo, lo + 1], -1), -1)
        out = out - scale * ((1.0 - w) * pair[..., 0] + w * pair[..., 1])
    return out


# ---- layers ------------------------------------------------------------------------------------
def _trunc(key, shape, fan_in, scale=1.0):
    return scale * 1.1368 * math.sqrt(1.0 / fan_in) * jax.random.truncated_normal(key, -2.0, 2.0, shape)


def _linear_init(key, i, o, scale=1.0):
    return {"w": _trunc(key, (i, o), i, scale), "b": jnp.zeros((o,))}


def _linear(p, x):
    return x @ p["w"] + p["b"]


def _block_init(key, i, o, g):
    return {"w": _trunc(key, (g, i // g, o // g), i // g), "b": jnp.zeros((o,))}


def _block(p, x):
    g, i, o = p["w"].shape[-3:]
    y = jnp.einsum("...gi,gio->...go", x.reshape(x.shape[:-1] + (g, i)), p["w"])
    return y.reshape(x.shape[:-1] + (g * o,)) + p["b"]


def _norm_act(scale, x):
    """RMSNorm + SiLU."""
    return jax.nn.silu(x * jax.lax.rsqrt(jnp.mean(jnp.square(x), -1, keepdims=True) + 1e-4) * scale)


def _layer_init(key, i, o):
    return {**_linear_init(key, i, o), "s": jnp.ones((o,))}


def _layer(p, x):
    return _norm_act(p["s"], _linear(p, x))


def _mlp_init(key, i, units, layers, out=None, scale=1.0):
    ks = jax.random.split(key, layers + 1)
    p = {"h": [_layer_init(ks[j], i if j == 0 else units, units) for j in range(layers)]}
    if out is not None:
        p["out"] = _linear_init(ks[-1], units, out, scale)
    return p


def _mlp(p, x):
    for q in p["h"]:
        x = _layer(q, x)
    return _linear(p["out"], x) if "out" in p else x


# ---- Eq. 1: recurrent state-space model ----------------------------------------------------------
def dyn_init(key, act_dim, cfg: DreamerConfig):
    """Weights of the recurrent state-space model."""
    d, h, g = cfg.deter, cfg.hidden, cfg.blocks
    if d % g:
        raise ValueError("deter must be a multiple of blocks")
    ks = jax.random.split(key, 9)
    z, c = cfg.stoch * cfg.classes, CLOCK * cfg.known_clock

    def logit(k):
        return {"w": _trunc(k, (h, z), h), "b": jnp.zeros((cfg.stoch, cfg.classes))}

    return {
        "in_deter": _layer_init(ks[0], d, h), "in_stoch": _layer_init(ks[1], z, h),
        "in_act": _layer_init(ks[2], act_dim, h),
        "hid": {**_block_init(ks[3], d + 3 * h * g, d, g), "s": jnp.ones((d,))},
        "gru": _block_init(ks[4], d, 3 * d, g),
        "prior": [_layer_init(ks[5], d + c, h), _layer_init(ks[6], h, h)], "prior_logit": logit(ks[7]),
        "post": [_layer_init(jax.random.fold_in(ks[8], 0), d + c + cfg.units, h)],
        "post_logit": logit(jax.random.fold_in(ks[8], 1)),
    }


def _logits(p, x):
    """Log-probabilities [..., S, C] of the categoricals mixed with 1% uniform."""
    y = (x @ p["w"]).reshape(x.shape[:-1] + p["b"].shape[-2:]) + p["b"]
    c = y.shape[-1]
    return jnp.log((1.0 - UNIMIX) * jax.nn.softmax(y, -1) + UNIMIX / c)


def _draw(logp, key):
    """One-hot sample with straight-through gradient."""
    x = jax.nn.one_hot(jax.random.categorical(key, logp, -1), logp.shape[-1])
    p = jnp.exp(logp)
    return x + (p - sg(p))


def dyn_core(p, deter, stoch, act):
    """h_t = f(h_{t-1}, z_{t-1}, a_{t-1}) with a block-diagonal GRU."""
    act = act / sg(jnp.maximum(1.0, jnp.abs(act)))
    g = p["gru"]["w"].shape[-3]
    lead, d = deter.shape[:-1], deter.shape[-1]
    x = jnp.concatenate([_layer(p["in_deter"], deter), _layer(p["in_stoch"], stoch.reshape(lead + (-1,))),
                         _layer(p["in_act"], act)], -1)
    x = jnp.broadcast_to(x[..., None, :], lead + (g, x.shape[-1]))
    x = jnp.concatenate([deter.reshape(lead + (g, d // g)), x], -1).reshape(lead + (-1,))
    x = _norm_act(p["hid"]["s"], _block(p["hid"], x))
    y = _block(p["gru"], x).reshape(lead + (g, 3, d // g))
    reset, cand, update = (y[..., i, :].reshape(lead + (d,)) for i in range(3))
    cand = jnp.tanh(jax.nn.sigmoid(reset) * cand)
    update = jax.nn.sigmoid(update - 1.0)
    return update * cand + (1.0 - update) * deter


def clock(age, episode_steps):
    """What is left of the episode, on a linear and on a logarithmic scale; the second separates the last steps."""
    left = jnp.maximum(episode_steps - age, 0.0)
    return jnp.stack([2.0 * left / episode_steps - 1.0, 2.0 * jnp.log1p(left) / jnp.log1p(episode_steps) - 1.0], -1)


def dyn_prior(p, deter, clk=None):
    """Logits of the stochastic state predicted from the recurrent state."""
    x = deter if clk is None else jnp.concatenate([deter, clk], -1)
    for q in p["prior"]:
        x = _layer(q, x)
    return _logits(p["prior_logit"], x)


def dyn_post(p, deter, token, clk=None):
    """Logits of the stochastic state given the encoded observation."""
    x = jnp.concatenate([deter, token] if clk is None else [deter, clk, token], -1)
    for q in p["post"]:
        x = _layer(q, x)
    return _logits(p["post_logit"], x)


def dyn_observe(p, deter, stoch, act, token, first, key, clk=None):
    """One filtering step. ``first`` clears the state and the previous action."""
    keep = 1.0 - first.astype(jnp.float32)[..., None]
    deter = dyn_core(p, deter * keep, stoch * keep[..., None], act * keep)
    logp = dyn_post(p, deter, token, clk)
    return deter, _draw(logp, key), logp


def kl(logp, logq):
    """Sum over the latents of KL(p || q)."""
    return jnp.sum(jnp.exp(logp) * (logp - logq), (-2, -1))


def feat(deter, stoch, clk=None):
    """Input of the heads: recurrent and stochastic state, and the known clock if it is used."""
    x = [deter, stoch.reshape(stoch.shape[:-2] + (-1,))]
    return jnp.concatenate(x if clk is None else x + [clk], -1)


# ---- actor -------------------------------------------------------------------------------------
def actor_dist(p, x, scale=1.0):
    """Mean and standard deviation of the action."""
    mean, std = jnp.split(_mlp(p, x), 2, -1)
    return jnp.tanh(mean), scale * ((STD_MAX - STD_MIN) * jax.nn.sigmoid(std + 2.0) + STD_MIN)


def _log_prob(mean, std, a):
    return jnp.sum(-0.5 * jnp.square((a - mean) / std) - jnp.log(std) - 0.5 * math.log(2 * math.pi), -1)


def _entropy(std):
    return jnp.sum(jnp.log(std) + 0.5 * math.log(2 * math.pi * math.e), -1)


def init_carry(policy: DreamerPolicy):
    """Memory of the policy for one environment: (recurrent state, latent sample, last action,
    plant steps since the start of the episode)."""
    d = policy.dyn["in_deter"]["w"].shape[-2]
    s, c = policy.dyn["prior_logit"]["b"].shape[-2:]
    a = policy.dyn["in_act"]["w"].shape[-2]
    return jnp.zeros((d,)), jnp.zeros((s, c)), jnp.zeros((a,)), jnp.int32(0)


def act_fn(policy: DreamerPolicy, carry, obs, first, key, deterministic: bool = True, age=None):
    """``obs``: flat observation [O] (or [N, O] with batched carry and ``first``). ``first`` is True on
    the first step of an episode. Returns (action, carry). The action is meant for [-1, 1]^d; a sampled
    one can lie outside and is clipped before the plant and by the model alike. ``age`` replaces the
    policy's own count of plant steps."""
    k_z, k_a = jax.random.split(key)
    deter, stoch, prev, count = carry
    age = jnp.where(first, 0, count) if age is None else age
    told = policy.dyn["prior"][0]["w"].shape[-2] > deter.shape[-1]
    clk = clock(age, policy.fixed[..., 0]) if told else None
    token = _mlp(policy.enc, symlog((obs - policy.obs_mean) / policy.obs_std))
    deter, stoch, _ = dyn_observe(policy.dyn, deter, stoch, prev, token, jnp.asarray(first), k_z, clk)
    mean, std = actor_dist(policy.pol, feat(deter, stoch, clk), policy.fixed[..., 2])
    a = mean if deterministic else mean + std * jax.random.normal(k_a, mean.shape)
    return a, (deter, stoch, a, age + policy.fixed[..., 1].astype(jnp.int32))


def make_act(pair=None, cfg: DreamerConfig | None = None):
    """-> (act_fn, init_carry) for the referee; one call per plant step, also if decisions are held."""
    rep = 1 if cfg is None else cfg.action_repeat
    if rep == 1:
        return act_fn, init_carry

    def held(policy, carry, obs, first, key):
        """For one environment. The memory also counts how often the last action is still to be used."""
        inner, left = carry

        def decide():
            a, c = act_fn(policy, inner, obs, first, key)
            return a, (c, jnp.int32(rep - 1))

        return jax.lax.cond((left > 0) & ~jnp.asarray(first, bool), lambda: (inner[2], (inner, left - 1)), decide)

    return held, lambda policy: (init_carry(policy), jnp.int32(0))


# ---- replay ------------------------------------------------------------------------------------
def replay_init(n, cap, obs_dim, act_dim, cfg: DreamerConfig) -> Replay:
    """Empty replay with `cap` rows for each of `n` plants."""
    def z(dtype, *s):
        return jnp.zeros((n, cap) + s, dtype)

    return Replay(z(jnp.float32, obs_dim), z(jnp.float32, act_dim), z(jnp.float32), z(bool), z(bool), z(bool),
                  z(jnp.float16, cfg.deter), z(jnp.uint8, cfg.stoch), z(jnp.int32), jnp.zeros((n,), jnp.int32),
                  jnp.zeros((n,), jnp.int32))


def replay_add(buf: Replay, row: dict, mask=None) -> Replay:
    """Append one row per plant where ``mask`` is True; fields missing in ``row`` are zeroed."""
    n, cap = buf.rew.shape
    mask = jnp.ones((n,), bool) if mask is None else mask
    at = (jnp.arange(n), jnp.where(mask, buf.ptr, cap))      # cap is out of range: dropped
    new = {}
    for name in Replay._fields[:9]:
        x = getattr(buf, name)
        v = row.get(name)
        v = jnp.zeros((n,) + x.shape[2:], x.dtype) if v is None else v.astype(x.dtype)
        new[name] = x.at[at].set(v, mode="drop")
    m = mask.astype(jnp.int32)
    return Replay(**new, ptr=(buf.ptr + m) % cap, size=jnp.minimum(buf.size + m, cap))


def replay_indices(buf: Replay, key, batch: int, length: int):
    """Rows of ``batch`` uniformly drawn windows of ``length`` consecutive rows: (plant [B], row [B, L])."""
    n, cap = buf.rew.shape
    k1, k2 = jax.random.split(key)
    e = jax.random.randint(k1, (batch,), 0, n)
    free = buf.size[e] - length + 1
    off = jnp.floor(jax.random.uniform(k2, (batch,)) * free).astype(jnp.int32)
    off = jnp.clip(off, 0, jnp.maximum(free - 1, 0))
    start = buf.ptr[e] - buf.size[e] + off
    return e, (start[:, None] + jnp.arange(length)) % cap


def replay_write_latents(buf: Replay, e, rows, deter, stoch, ok) -> Replay:
    """Put the latent states of the sampled windows (plant [B], rows [B, L] of consecutive rows) back into the replay, if ``ok``. Windows overlap;
    the last one that holds a row writes it. Without this rule a GPU writes the elements of one state from different windows."""
    b, cap = len(e), buf.rew.shape[1]
    ahead = (rows[:, None, :] - rows[None, :, :1]) % cap                   # place of row [i, t] inside window j, if below L
    later = (e[:, None] == e[None]) & (jnp.arange(b)[:, None] < jnp.arange(b))
    taken = jnp.any(later[..., None] & (ahead < rows.shape[1]), 1)
    at = (e[:, None], jnp.where(ok & ~taken, rows, cap))
    return buf._replace(deter=buf.deter.at[at].set(deter.astype(jnp.float16), mode="drop"),
                        stoch=buf.stoch.at[at].set(stoch.astype(jnp.uint8), mode="drop"))


# ---- returns -----------------------------------------------------------------------------------
def held_discount(gamma, age, repeat: int):
    """Discount between successive rows [B, T - 1] from their plant steps ``age`` [B, T]; ``gamma`` is that of a full hold. A hold is
    shorter where the episode ends inside it, by an early end or at a horizon that ``repeat`` does not divide.
    Across the start of an episode the value means nothing (the trace is cut there and the row is masked)."""
    steps = jnp.clip(jnp.diff(age, axis=1), 1, repeat)
    return jnp.where(steps == repeat, gamma, gamma ** (steps / repeat))          # a full hold keeps the number itself, bit for bit


def lambda_return(last, term, rew, val, gamma, lam, boot=None):
    """Eq. 5 on time axis 1. Row t + 1 holds the reward and flags received on arrival there; ``term`` may
    be a probability; the trace is cut at rows marked ``last``. ``gamma``: one number or one per step [B, T - 1]. ``boot`` (default: ``val``) replaces the
    value estimate inside the recursion. Returns [B, T - 1]."""
    boot = val if boot is None else boot
    live = (1.0 - term[:, 1:]) * gamma
    cont = (1.0 - last[:, 1:]) * lam
    inter = rew[:, 1:] + (1.0 - cont) * live * boot[:, 1:]

    def back(r, x):
        i, l, c = x
        r = i + l * c * r
        return r, r

    _, out = jax.lax.scan(back, boot[:, -1], jax.tree.map(lambda x: x.swapaxes(0, 1), (inter, live, cont)),
                          reverse=True)
    return out.swapaxes(0, 1)


# ---- optimiser: adaptive gradient clipping + LaProp ----------------------------------------------
class OptState(NamedTuple):
    """State of the optimiser: step, second and first moments."""
    step: jax.Array
    nu: Any
    mu: Any


def opt_init(params) -> OptState:
    """Optimiser state before the first update."""
    z = jax.tree.map(jnp.zeros_like, params)
    return OptState(jnp.int32(0), z, z)


def opt_update(params, grads, st: OptState, lr, agc, b1=0.9, b2=0.999, eps=1e-20):
    """LaProp (RMSProp, then momentum) after clipping each tensor's gradient norm at ``agc`` times the
    tensor's own norm. ``lr``: a number, or one per top-level entry of ``params``. A non-finite gradient leaves everything unchanged;
    ``train`` counts such updates and warns."""
    gnorm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in jax.tree.leaves(grads)))
    ok = jnp.isfinite(gnorm)
    step = st.step + 1
    t = step.astype(jnp.float32)
    c1, c2 = 1.0 - b1**t, 1.0 - b2**t

    def norm(x):
        return jnp.sqrt(jnp.sum(jnp.square(x)))

    def one(p, g, v, m, lr):
        g = g / jnp.maximum(1.0, norm(g) / (agc * jnp.maximum(1e-3, norm(p))))
        v1 = b2 * v + (1.0 - b2) * g * g
        m1 = b1 * m + (1.0 - b1) * g / (jnp.sqrt(v1 / c2) + eps)
        return jnp.where(ok, p - lr * m1 / c1, p), jnp.where(ok, v1, v), jnp.where(ok, m1, m)

    flat, tree = jax.tree.flatten(params)
    lrs = {k: jax.tree.map(lambda _: lr[k], v) for k, v in params.items()} if isinstance(lr, dict) else jax.tree.map(lambda _: lr, params)
    out = [one(*x) for x in zip(flat, *(tree.flatten_up_to(y) for y in (grads, st.nu, st.mu, lrs)))]
    p, v, m = (tree.unflatten([o[i] for o in out]) for i in range(3))
    return p, OptState(jnp.where(ok, step, st.step), v, m), gnorm


# ---- losses ------------------------------------------------------------------------------------
def params_init(key, obs_dim, act_dim, cfg: DreamerConfig):
    """Weights of the world model, the actor and the critic."""
    ks = jax.random.split(key, 7)
    f, u = cfg.deter + cfg.stoch * cfg.classes + CLOCK * cfg.known_clock, cfg.units
    return {
        "enc": _mlp_init(ks[0], obs_dim, u, cfg.enc_layers),
        "dyn": dyn_init(ks[1], act_dim, cfg),
        "dec": _mlp_init(ks[2], f, u, cfg.dec_layers, obs_dim),
        "rew": _mlp_init(ks[3], f, u, cfg.rew_layers, cfg.bins, 0.0),
        "con": _mlp_init(ks[4], f, u, cfg.con_layers, 1),
        "pol": _mlp_init(ks[5], f, u, cfg.ac_layers, 2 * act_dim, 0.01),
        "val": _mlp_init(ks[6], f, u, cfg.ac_layers, cfg.bins, 0.0),
    }


def imag_starts(cfg: DreamerConfig) -> int:
    """Rows of a replayed window from which behaviour is imagined."""
    return min(cfg.imag_last or cfg.batch_length, cfg.batch_length)


def imagined_weight(i_con, gamma):
    """Weights [N, H + 1] of the imagined states: the product of ``gamma * i_con`` so far, without the first ``gamma``."""
    if isinstance(gamma, jax.core.Tracer):
        one = jnp.where(gamma > 0, gamma, 1.0)
        return jnp.where(gamma > 0, jnp.cumprod(gamma * i_con, 1) / one, i_con.at[:, 1:].set(0.0))
    return jnp.cumprod(gamma * i_con, 1) / gamma if gamma > 0 else i_con.at[:, 1:].set(0.0)


def dreamer_loss(params, slow, batch, ret_range, key, gamma, cfg: DreamerConfig, episode_steps: int = 0):
    """All losses in one backward pass. ``batch``: windows of T + 1 rows with standardised ``obs``; row 0
    supplies only the stored model state (``deter0``, ``stoch0``) and action. Returns (loss, aux)."""
    bins = twohot_bins(cfg.bins)
    k_obs, k_img = jax.random.split(key)
    b, t = batch["rew"].shape[0], batch["rew"].shape[1] - 1
    prev = batch["act"][:, :-1]
    obs, rew, first, last, term = (batch[k][:, 1:] for k in ("obs", "rew", "first", "last", "term"))
    last, term = last.astype(jnp.float32), term.astype(jnp.float32)
    told = cfg.known_clock
    clk = clock(batch["age"][:, 1:], episode_steps) if told else None

    def tm(x):
        return x.swapaxes(0, 1)

    # world model, Eq. 1-3
    target = symlog(obs)
    token = _mlp(params["enc"], target)

    def filt(c, x):
        a, tok, fi, k, ck = x
        d, z, logp = dyn_observe(params["dyn"], *c, a, tok, fi, k, ck)
        return (d, z), (d, z, logp)

    z0 = jax.nn.one_hot(batch["stoch0"], cfg.classes)
    _, (deter, stoch, post) = jax.lax.scan(filt, (batch["deter0"], z0),
                                           (tm(prev), tm(token), tm(first), jax.random.split(k_obs, t), tm(clk) if told else None))
    deter, stoch, post = tm(deter), tm(stoch), tm(post)
    prior = dyn_prior(params["dyn"], deter, clk)
    kl_dyn, kl_rep = kl(sg(post), prior), kl(post, sg(prior))
    x = feat(deter, stoch, clk)
    l_obs = jnp.sum(jnp.square(_mlp(params["dec"], x) - target), -1)
    l_rew = twohot_loss(_mlp(params["rew"], x), bins, (rew, 1.0))
    con = _mlp(params["con"], x)[..., 0]
    l_con = jax.nn.softplus(con) - (1.0 - term) * con
    l_model = (cfg.beta_pred * (l_obs + l_rew + l_con) + cfg.beta_dyn * jnp.maximum(cfg.free_nats, kl_dyn)
               + cfg.beta_rep * jnp.maximum(cfg.free_nats, kl_rep))

    # imagination from every replayed state; no gradient passes through it (Eq. 6 is Reinforce)
    fz = sg(params)
    k = min(cfg.imag_last or t, t)
    n = b * k
    s0 = (sg(deter[:, -k:]).reshape(n, -1), sg(stoch[:, -k:]).reshape(n, cfg.stoch, cfg.classes))

    age0 = batch["age"][:, -k:].reshape(n) if told else None

    def ahead(i):
        return clock(age0 + i * cfg.action_repeat, episode_steps) if told else None

    def imagine(s, x):
        key, i = x
        ka, kz = jax.random.split(key)
        f = feat(*s, ahead(i))
        mean, std = actor_dist(fz["pol"], f, cfg.std_scale)
        a = mean + std * jax.random.normal(ka, mean.shape)
        d = dyn_core(fz["dyn"], *s, a)
        return (d, _draw(dyn_prior(fz["dyn"], d, ahead(i + 1)), kz)), (f, a)

    s_end, (xs, acts) = jax.lax.scan(imagine, s0, (jax.random.split(k_img, cfg.imag_length), jnp.arange(cfg.imag_length)))
    xs = sg(tm(jnp.concatenate([xs, feat(*s_end, ahead(cfg.imag_length))[None]], 0)))       # [n, H + 1, F]
    acts = sg(tm(acts))                                             # [n, H, A]
    i_rew = twohot_mean(_mlp(fz["rew"], xs), bins)
    i_con = jax.nn.sigmoid(_mlp(fz["con"], xs)[..., 0])
    v_logits = _mlp(params["val"], xs)
    v = sg(twohot_mean(v_logits, bins))
    ret = lambda_return(jnp.zeros_like(i_con), 1.0 - i_con, i_rew, v, gamma, cfg.lam)
    weight = imagined_weight(i_con, gamma)[:, :-1]

    # Eq. 7, then Eq. 6
    q = jnp.percentile(ret, jnp.array([5.0, 95.0]))
    lo = (1.0 - cfg.ret_rate) * ret_range[0] + cfg.ret_rate * q[0]
    hi = (1.0 - cfg.ret_rate) * ret_range[1] + cfg.ret_rate * q[1]
    scale = jnp.maximum(cfg.ret_limit, hi - lo)
    mean, std = actor_dist(params["pol"], xs[:, :-1], cfg.std_scale)
    ent = _entropy(std)
    l_pol = -weight * (_log_prob(mean, std, acts) * (ret - v[:, :-1]) / scale + cfg.entropy * ent)

    # Eq. 5 plus the regulariser towards the slow critic, on imagined and on replayed states
    def critic(logits, f, y):
        sv = twohot_mean(_mlp(slow, sg(f)), bins)
        return twohot_loss(logits, bins, (y, 1.0), (sv, cfg.slow_reg))

    l_val = weight * critic(v_logits[:, :-1], xs[:, :-1], ret)
    xk, lk, tk, rk = (y[:, -k:] for y in (x, last, term, rew))
    r_logits = _mlp(params["val"], xk)
    r_gamma = gamma if cfg.action_repeat == 1 else held_discount(gamma, batch["age"][:, -k:], cfg.action_repeat)
    r_ret = lambda_return(lk, tk, rk, sg(twohot_mean(r_logits, bins)), r_gamma, cfg.lam, boot=ret[:, 0].reshape(b, k))
    l_rep = (1.0 - lk[:, :-1]) * critic(r_logits[:, :-1], xk[:, :-1], r_ret) if k > 1 else jnp.zeros(())        # one row has no successor

    loss = jnp.mean(l_model) + jnp.mean(l_pol) + jnp.mean(l_val) + cfg.beta_repval * jnp.mean(l_rep)
    aux = {"obs_loss": jnp.mean(l_obs), "rew_loss": jnp.mean(l_rew), "con_loss": jnp.mean(l_con),
           "kl": jnp.mean(kl_dyn), "critic_loss": jnp.mean(l_val), "entropy": jnp.mean(ent),
           "imag_return": jnp.mean(ret), "value": jnp.mean(v), "return_range": scale}
    return loss, (aux, (lo, hi), deter, stoch)


# ---- training ----------------------------------------------------------------------------------
def plan(cfg: DreamerConfig, budget: int, episode_steps: int = 0) -> dict:
    """Static schedule. A cycle is ``collect`` steps of every plant followed by ``updates`` gradient
    steps. The warm-up with the untrained policy is one window per plant, or one episode (whose data fix
    the observation scale) if that takes at most a tenth of the budget; ``num_envs`` is halved until one
    window per plant does, or one plant is left. Where one round of collection does not give a whole number of
    updates, a cycle takes up to 16 rounds, as many as come closest to ``train_ratio``. ``train_ratio`` in the result is the realised one."""
    n, rep = cfg.num_envs, cfg.action_repeat
    asked, budget, episode_steps = budget, budget // rep, episode_steps // rep       # counted in decisions from here on
    need = cfg.batch_length + 1
    while n > 1 and n * need > budget // 10:
        n //= 2
    warm = max(need, cfg.warmup_steps // (n * rep) if cfg.warmup_steps else min(episode_steps + 1, budget // 10 // n))
    per_update = cfg.batch_size * cfg.batch_length / cfg.train_ratio      # plant steps per update
    collect = max(1, math.ceil(per_update / n - 1e-9))
    rounds = range(1, 1 + max(1, min(16, (budget // n - warm) // collect)))
    off = lambda m: round(abs(max(1, round(m * collect * n / per_update)) / (m * collect * n / per_update) - 1.0), 9)
    collect *= min(rounds, key=off)                                       # the first of equals: one round if that is exact
    updates = max(1, int(round(collect * n / per_update)))
    cycles = (budget // n - warm) // collect
    if cycles < 1:
        raise ValueError(f"budget {asked} is too small: warm-up alone takes {warm * n * rep} plant steps")
    ckpt = max(1, min(cfg.num_checkpoints, cycles))
    iters = warm + cycles * collect
    rows = min(iters + iters // 8 + 2, max(cfg.capacity // n, 2 * need))
    return {"num_envs": n, "warmup_iters": warm, "collect": collect, "updates": updates, "cycles": cycles,
            "num_checkpoints": ckpt, "replay_rows": rows, "real_steps": iters * n * rep, "action_repeat": rep,
            "gradient_steps": cycles * updates,
            "train_ratio": updates * cfg.batch_size * cfg.batch_length / (collect * n)}


def make_program(pair, cfg: DreamerConfig, budget: int, real: Any = None, snapshot: Any = None):
    """-> (plan, program) with ``program(key) -> (policy, snapshots, metrics, plant state)`` a pure function
    that can be jit-compiled and vmapped. The scalar settings of ``cfg`` that do not shape the program
    (``TRACEABLE``) may be tracers, so several settings can share one compilation.
    ``snapshot(train_state)`` replaces the policy as the content of the snapshots (for diagnosis)."""
    if isinstance(pair.plant.action_space(), Discrete):
        raise ValueError(f"{pair.name}: DreamerV3 here acts in a box; use a version of the task with continuous actions")
    pl = plan(cfg, budget, int(pair.episode_steps))
    n = pl["num_envs"]
    real = VecPlant(pair.plant, n) if real is None else real
    if real.num_envs != n:
        raise ValueError(f"plant handle has {real.num_envs} environments, the plan needs {n}")
    with jax.ensure_compile_time_eval():          # concrete bounds, also when the program is built inside vmap
        flatten = ObsFlattener(real.observation_space())
    obs_dim, act_dim = flatten.dim, pair.plant.act_dim
    step_gamma, rep = pair.gamma if cfg.gamma is None else cfg.gamma, cfg.action_repeat
    gamma = step_gamma**rep                                          # per decision
    r_scale = pair.reward_scale
    fixed = jnp.array([pair.episode_steps, rep, cfg.std_scale], jnp.float32)
    lr_warm = max(1, min(cfg.lr_warmup, pl["gradient_steps"] // 10))
    length = cfg.batch_length + 1

    def policy_of(st: TrainState) -> DreamerPolicy:
        p = st.params
        return DreamerPolicy(p["enc"], p["dyn"], p["pol"], st.obs_mean, st.obs_std, fixed)

    def init(key):
        k1, k2, k3 = jax.random.split(key, 3)
        params = params_init(k1, obs_dim, act_dim, cfg)
        ps, obs = real.reset(k2)
        pol = DreamerPolicy(params["enc"], params["dyn"], params["pol"], jnp.zeros(obs_dim), jnp.ones(obs_dim), fixed)
        carry = jax.tree.map(lambda x: jnp.zeros((n,) + x.shape, x.dtype), init_carry(pol))
        z = jnp.float32(0.0)
        return TrainState(params, params["val"], opt_init(params), z, z, pol.obs_mean, pol.obs_std,
                          replay_init(n, pl["replay_rows"], obs_dim, act_dim, cfg), ps, flatten(obs),
                          jnp.zeros((n,)), jnp.ones((n,), bool), carry, jnp.zeros((n,), jnp.int32), k3)

    def row(st, act, carry):
        return {"obs": st.obs, "act": act, "rew": st.rew, "first": st.first, "deter": carry[0], "stoch": jnp.argmax(carry[1], -1), "age": st.age}

    def env_step(st: TrainState, _):
        """One plant step of every plant. A decision is one row, the end of an episode another. A held action ends with its episode: the first
        step of the next one gets a new decision, as when the policy is scored. The plant gets the action that the model sees, inside [-1, 1]."""
        key, k_act, k_env = jax.random.split(st.key, 3)
        act, carry = act_fn(policy_of(st), st.carry, st.obs, st.first, k_act, deterministic=False, age=st.age)
        if rep == 1:
            buf, before, held = replay_add(st.buf, row(st, act, carry)), 0.0, 1.0
        else:                                        # carry: model state, the action in use, the age at which the next decision is due
            due = st.first | (st.age >= st.carry[3])
            carry = jax.tree.map(lambda x, y: jnp.where(due.reshape((n,) + (1,) * (x.ndim - 1)), x, y), carry, st.carry)
            act = carry[2]
            buf = replay_add(st.buf, row(st, act, carry), due)
            before, held = jnp.where(due, 0.0, st.rew), step_gamma ** (st.age - carry[3] + rep)
        ps, obs, r, d, info = real.step(st.plant, jnp.clip(act, -1.0, 1.0), k_env)
        rew = before + held * r.astype(jnp.float32) * r_scale
        trunc = jnp.asarray(info["truncated"], bool) & d
        buf = replay_add(buf, {"obs": flatten(info["terminal_obs"]), "rew": rew, "last": d, "term": d & ~trunc, "age": st.age + 1}, d)
        st = st._replace(buf=buf, plant=ps, obs=flatten(obs), rew=jnp.where(d, 0.0, rew), first=d,
                         carry=carry, age=jnp.where(d, 0, st.age + 1), key=key)
        done = d.astype(jnp.float32)
        return st, (jnp.mean(r), jnp.sum(done * info["episode_return"]), jnp.sum(done))

    def update(st: TrainState, _):
        key, k_idx, k_loss = jax.random.split(st.key, 3)
        e, idx = replay_indices(st.buf, k_idx, cfg.batch_size, length)
        b = {k: getattr(st.buf, k)[e[:, None], idx] for k in ("obs", "act", "rew", "first", "last", "term", "age")}
        b["obs"] = (b["obs"] - st.obs_mean) / st.obs_std
        b["deter0"] = st.buf.deter[e, idx[:, 0]].astype(jnp.float32)
        b["stoch0"] = st.buf.stoch[e, idx[:, 0]]
        (_, (aux, rng, deter, stoch)), g = jax.value_and_grad(dreamer_loss, has_aux=True)(
            st.params, st.slow, b, (st.ret_lo, st.ret_hi), k_loss, gamma, cfg, pair.episode_steps)
        lr = cfg.lr * jnp.minimum(1.0, (st.opt.step + 1) / lr_warm) * (1.0 - (1.0 - cfg.lr_end) * st.opt.step / pl["gradient_steps"])
        params, opt, gnorm = opt_update(st.params, g, st.opt, {k: lr * (cfg.ac_lr if k in ("pol", "val") else 1.0) for k in g}, cfg.agc)
        slow = jax.tree.map(lambda s, p: (1.0 - cfg.slow_rate) * s + cfg.slow_rate * p, st.slow, params["val"])
        ok = jnp.isfinite(gnorm)
        buf = replay_write_latents(st.buf, e, idx[:, 1:], deter, jnp.argmax(stoch, -1), ok)
        lo, hi = (jnp.where(ok, a, c) for a, c in zip(rng, (st.ret_lo, st.ret_hi)))
        aux["grad_norm"], aux["skipped"] = gnorm, 1.0 - ok
        return st._replace(params=params, slow=slow, opt=opt, ret_lo=lo, ret_hi=hi, buf=buf, key=key), aux

    def cycle(st: TrainState, _):
        st, (r, ret, cnt) = jax.lax.scan(env_step, st, None, pl["collect"] * rep)
        st, aux = jax.lax.scan(update, st, None, pl["updates"])
        m = {k: jnp.mean(v) for k, v in aux.items()}
        return st, {**m, "step_reward": jnp.mean(r), "episode_return_sum": jnp.sum(ret), "episodes": jnp.sum(cnt)}

    def program(key):
        st, _ = jax.lax.scan(env_step, init(key), None, pl["warmup_iters"] * rep)
        if cfg.obs_norm:
            w = (jnp.arange(pl["replay_rows"]) < st.buf.size[:, None]).astype(jnp.float32)[..., None]
            mean = jnp.sum(st.buf.obs * w, (0, 1)) / jnp.sum(w)
            std = jnp.sqrt(jnp.sum(jnp.square(st.buf.obs - mean) * w, (0, 1)) / jnp.sum(w))
            # a channel that did not move during the warm-up keeps its own magnitude as the unit
            std = jnp.where(std > 1e-4 * jnp.abs(mean) + 1e-8, std, jnp.maximum(jnp.abs(mean), 1.0))
            st = st._replace(obs_mean=mean, obs_std=std)
        lead = pl["cycles"] % pl["num_checkpoints"]              # cycles before the first of the equal parts between checkpoints
        if lead:
            st, before = jax.lax.scan(cycle, st, None, lead)
        st, metrics, snaps = scan_with_checkpoints(cycle, st, pl["cycles"] - lead, pl["num_checkpoints"], snapshot or policy_of)
        if lead:
            metrics = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), before, metrics)
        return policy_of(st), snaps, metrics, st.plant

    return pl, program


def _execute(fn, arg, pl, cfg, seeds: int, pair):
    """Compile, run, time, and check the ledger."""
    t0 = time.perf_counter()
    compiled = jax.jit(fn).lower(arg).compile()
    t1 = time.perf_counter()
    policy, snaps, metrics, plant_state = jax.block_until_ready(compiled(arg))
    t2 = time.perf_counter()
    counted = {int(v) for v in jnp.ravel(plant_state.real_steps)}
    if counted != {pl["real_steps"]}:
        raise RuntimeError(f"plant-step ledger mismatch: counted {sorted(counted)}, planned {pl['real_steps']}")
    skipped = int(jnp.sum(metrics["skipped"]) * pl["updates"] + 0.5)
    if skipped:
        warnings.warn(f"{skipped} of {seeds * pl['gradient_steps']} updates had a non-finite gradient and were skipped",
                      RuntimeWarning, stacklevel=3)
    row = pl["num_envs"] * pl["action_repeat"]
    per = pl["cycles"] // pl["num_checkpoints"] * pl["collect"] * row
    first = (pl["warmup_iters"] + pl["cycles"] % pl["num_checkpoints"] * pl["collect"]) * row
    usage = {"real_steps": pl["real_steps"], "reward_scale": float(pair.reward_scale),
             "model_steps": pl["gradient_steps"] * cfg.batch_size * imag_starts(cfg) * cfg.imag_length,
             "skipped_updates": skipped, "num_checkpoints": pl["num_checkpoints"],
             "checkpoint_real_steps": [first + (c + 1) * per for c in range(pl["num_checkpoints"])],
             "plan": pl, "final_plant_state": plant_state,
             "timing": {"compile_s": t1 - t0, "run_s": t2 - t1, "seeds": seeds,
                        "real_steps_per_s": seeds * pl["real_steps"] / (t2 - t1),
                        "gradient_steps_per_s": seeds * pl["gradient_steps"] / (t2 - t1)}}
    return policy, snaps, metrics, usage


@full_precision
def train(pair, cfg: DreamerConfig, key, budget: int, real: Any = None):
    """One training run within ``budget`` plant steps, one jit-compiled program. ``real`` defaults to
    ``VecPlant(pair.plant, plan(cfg, budget)["num_envs"])``; tests pass a taped or replaying plant.
    Returns (policy, snapshots [C, ...], metrics per cycle, usage)."""
    pl, program = make_program(pair, cfg, budget, real)
    return _execute(program, key, pl, cfg, 1, pair)


@full_precision
def train_seeds(pair, cfg: DreamerConfig, keys, budget: int):
    """``train`` for every key at once; all results get a leading seed axis and every seed has its own
    ledger of ``budget`` plant steps."""
    pl, program = make_program(pair, cfg, budget)
    return _execute(jax.vmap(program), keys, pl, cfg, len(keys), pair)

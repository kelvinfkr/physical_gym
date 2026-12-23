# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-FileCopyrightText: 2023 Nicklas Hansen
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0 AND MIT
"""TD-MPC2: planning in the latent space of a learned, decoder-free world model (tier T1).

References (equation, table and algorithm numbers of the arXiv versions):

* N. Hansen, H. Su, X. Wang, "TD-MPC2: Scalable, Robust World Models for Continuous Control",
  ICLR 2024 (arXiv:2310.16828). Eq. 2 the five components (encoder h, latent dynamics d, reward R,
  value Q, policy prior p); Eq. 3 the model loss (joint-embedding prediction, cross-entropy reward and
  value regression, all rolled out in latent space and weighted by lambda^t); Eq. 4 the maximum-entropy
  policy loss; Eq. 5 SimNorm; Eq. 6 the planning objective (rewards up to H, then the learned value);
  Eq. 7 the discount heuristic; Eq. 8 the number of random seed steps; Appendix H and Table 8 the
  architecture and every default below.
* N. Hansen, X. Wang, H. Su, "Temporal Difference Learning for Model Predictive Control", ICML 2022
  (arXiv:2203.04955). Algorithm 1 the planner (Gaussian and policy-prior candidates, warm start by a
  one-step shift, the first action executed); Eq. 4 the elite weighting; Eq. 5 the lower bound on the
  standard deviation.

Details the papers leave open follow the authors' code (github.com/nicklashansen/tdmpc2, MIT licence,
notice below): loss normalisation and coefficients, two-hot targets, the initialisation, the running
percentile scale of the policy loss, the entropy term (Gaussian before the tanh, times the action
dimension), the average of two random Q-functions as planning value, the termination head, and the action
that is executed: one of the elites of the last iteration, drawn with their weights. Training adds noise of
the planner's standard deviation to it, scoring adds none. Their ``_plan`` draws in evaluation too
(tdmpc2/tdmpc2.py at commit 332f19e4), although its docstring speaks of the mean; ``act_mean=True`` executes
the mean of the final plan in scoring.

    MIT License. Copyright (c) Nicklas Hansen (2023).
    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
    associated documentation files (the "Software"), to deal in the Software without restriction,
    including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
    and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
    subject to the following conditions: The above copyright notice and this permission notice shall be
    included in all copies or substantial portions of the Software.
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
    LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
    NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
    WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
    SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

What differs from the paper:
* the discount is the one the environment declares, not Eq. 7 (kept as ``paper_discount``): a deadline cost
  at the end of a long episode vanishes under a short effective horizon;
* single task only: no task embedding, no action masks;
* observations are standardised with running statistics (``normalize_obs``): instrument readings come in
  physical units that differ by many orders of magnitude;
* rewards are divided by their median size over the random phase (``reward_scale=None``), because the
  planning temperature and the bins are made for rewards of order one. The median, because a single charge
  for an early end can be a thousand times a normal step; scores always use raw rewards. The unit is at least
  1/2000 of the largest reward seen (``typical_reward``), so that this charge stays inside the bins. It is
  computed once, from the plant steps of the random phase, and then fixed;
* the termination head is on by default (``episodic``): plants can fail. It has no equation in the paper;
* ``action_repeat`` > 1 holds a decision for several plant steps, as the paper does through its environment
  wrappers; the rewards inside a held action are discounted per plant step. After an episode end inside a held action
  the plant waits: the next episode begins with a decision of its own, as in the evaluation, and the plant steps saved go
  into further decisions and updates at the end of the budget. Up to 0.2.x the old action ran on into the new episode;
* ``history`` > 1 feeds the last observations and actions to the encoder, for partially observed plants;
  The random phase counts decisions, as in the authors' code, and an episode end inside a held action discounts what
  follows by the plant steps that were taken;
* training windows are drawn uniformly from all windows of the replay buffer, those of the running episode included. The
  authors draw a finished episode first and then a start inside it, all episodes with the same weight. Here an episode
  weighs in proportion to its length, so where episodes end early the long ones, which are the successful ones on most
  plants, are seen more often than in the authors' code. With episodes of equal length the two agree;
* small budgets shorten the random phase to a quarter of the budget (see ``plan``);
* a candidate with a non-finite value is ranked last (the authors' code gives it the value zero, which
  is the best possible value of a task whose rewards are costs);
* ``shaping="potential"`` adds gamma Phi(s') - Phi(s) to the training reward, with Phi = 0 at a true end of an
  episode. This leaves the optimal policy unchanged (Ng, Harada, Russell, "Policy invariance under reward
  transformations", ICML 1999). It helps where costs come first and the penalty for not finishing comes at the
  deadline. Phi is ``training_potential_obs(obs)`` of the environment and reads observations only; gamma is that
  of the learner. Scores and reported returns never contain the shaping term;
* ``clock`` gives the learner functions of the decisions left until the time limit. The limit is part of the task and
  the learner counts the steps itself. ``"encoder"``: as part of the observation. ``"known"``: also as a part of the
  latent state that every network reads and that the program, not a network, advances. For tasks where running out of
  time is a real end with a cost;
* ``end_fraction`` > 0 draws that share of every batch from windows whose last step finishes an episode. Such
  steps are rare and may carry most of the reward. It changes which states are learned best, not the targets;
* with ``max_std`` < 1, for plants that a noisy action breaks, the random phase draws from N(0, max_std^2) and not uniformly;
* the replay buffer holds the whole run and is never overwritten.

The policy prior alone (``prior_act_fn``) is not a safe substitute for the planner: in 3 of 15 Pendulum runs it scored
between -350 and -570 where planning with the same networks scored about -140. It is not always worse either: on
the partially observed tank it beat the planner in all 9 runs. The leaderboard scores the planner.

Everything (plant, replay, planning, updates) runs inside one compiled program, and ``vmap`` over keys
trains several seeds at once. The plant is touched only through ``VecPlant.reset`` / ``VecPlant.step``.

    policy, snaps, metrics, usage = train(pair, Config(), key, budget)
    act_fn, init_carry = make_act(pair, Config())
    action, carry = act_fn(policy, carry, obs, first, key)    # carry = init_carry(policy)
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .buffer import Buffer, buffer_add, buffer_init
from .common import ObsFlattener, adam_init, adam_update, rms_init, rms_normalize, rms_update
from .plant import VecPlant
from ..device import full_precision

__all__ = ["Config", "TDMPCPolicy", "plan", "train", "train_seeds", "make_act", "act_fn",
           "init_carry", "paper_discount", "simnorm", "two_hot", "two_hot_inv", "symlog", "symexp"]


@dataclass(frozen=True)
class Config:
    """Defaults: Table 8 (5M-parameter model). ``Config(**SMALL)`` is the 1M model of Table 9."""
    num_envs: int = 1                 # plants stepped in parallel
    utd: float = 1.0                  # gradient updates per decision
    action_repeat: int = 1            # plant steps for which a decision is held (or until the episode ends)
    seed_steps: int | None = None     # random phase in plant steps; None: Eq. 8, max(5 T, 1000) decisions, T per episode
    # planning
    horizon: int = 3
    iterations: int = 6               # + 2 when the action has 20 or more dimensions
    samples: int = 512
    pi_samples: int = 24
    elites: int = 64
    min_std: float = 0.05
    max_std: float = 2.0
    temperature: float = 0.5
    act_mean: bool = False            # scored actions: the mean of the final plan instead of a draw from its elites
    # policy prior
    log_std_min: float = -10.0
    log_std_max: float = 2.0
    entropy_coef: float = 1e-4
    # architecture
    enc_dim: int = 256
    mlp_dim: int = 512
    latent_dim: int = 512
    simnorm_dim: int = 8
    num_q: int = 5
    dropout: float = 0.01
    num_bins: int = 101
    vmin: float = -10.0               # range of the bins in symlog units: 10 stands for 22025 times the typical reward.
    vmax: float = 10.0                # Larger costs look alike (metric clipped_targets); 161 bins to 16 keep the spacing
    # optimisation
    batch: int = 256
    lr: float = 3e-4
    enc_lr_scale: float = 0.3         # the paper prints 1e-4 for the encoder, the code uses 0.3 * lr
    grad_clip: float = 20.0
    rho: float = 0.5                  # lambda of Eqs. 3 and 4
    tau: float = 0.01                 # 1 - 0.99, for the target Q-functions and the policy loss scale
    consistency_coef: float = 20.0
    reward_coef: float = 0.1
    value_coef: float = 0.1
    termination_coef: float = 1.0
    discount: float | None = None     # per plant step. None: as the environment declares; Eq. 7: ``paper_discount``
    # benchmark specific
    episodic: bool = True
    normalize_obs: bool = True
    history: int = 1
    reward_scale: float | None = None  # None: 1 / median |nonzero reward| of the random phase, then frozen
    shaping: str | None = None         # "potential": see the module docstring
    clock: str = "off"                 # "encoder" or "known": use the number of steps left; see the module docstring
    end_fraction: float = 0.0          # share of the batch from windows that finish an episode; see the module docstring
    num_checkpoints: int = 10


SMALL = {"mlp_dim": 384, "latent_dim": 128, "num_q": 2}


# ---- building blocks -----------------------------------------------------------------------------
def symlog(x):
    """sign(x) log(1 + |x|)."""
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


def symexp(x):
    """Inverse of `symlog`."""
    return jnp.sign(x) * jnp.expm1(jnp.abs(x))


def simnorm(z, dim: int = 8):
    """Eq. 5 with temperature 1: softmax over consecutive groups of ``dim`` entries."""
    return jax.nn.softmax(z.reshape(z.shape[:-1] + (-1, dim)), axis=-1).reshape(z.shape)


def two_hot(x, cfg: Config):
    """Scalar -> probabilities over ``num_bins`` bins in symlog space, split between the two nearest."""
    pos = (jnp.clip(symlog(x), cfg.vmin, cfg.vmax) - cfg.vmin) / (cfg.vmax - cfg.vmin) * (cfg.num_bins - 1)
    lo = jnp.clip(jnp.floor(pos), 0, cfg.num_bins - 2)
    w = (pos - lo)[..., None]
    lo = lo.astype(jnp.int32)
    return jax.nn.one_hot(lo, cfg.num_bins) * (1.0 - w) + jax.nn.one_hot(lo + 1, cfg.num_bins) * w


def two_hot_inv(logits, cfg: Config):
    """Expected bin position under ``softmax(logits)``, mapped back by symexp."""
    bins = jnp.linspace(cfg.vmin, cfg.vmax, cfg.num_bins)
    return symexp(jnp.sum(jax.nn.softmax(logits, axis=-1) * bins, axis=-1))


def _soft_ce(logits, target, cfg):
    return -jnp.sum(two_hot(target, cfg) * jax.nn.log_softmax(logits, axis=-1), axis=-1)


def _mish(x):
    return x * jnp.tanh(jax.nn.softplus(x))


def _net_init(key, sizes, norm_last: bool, zero_last: bool = False):
    """Linear layers, all but (optionally) the last followed by LayerNorm. Weights N(0, 0.02^2)."""
    layers = []
    n = len(sizes) - 1
    for i, k in enumerate(jax.random.split(key, n)):
        last = i == n - 1
        w = 0.02 * jax.random.normal(k, (sizes[i], sizes[i + 1]))
        layer = {"w": jnp.zeros_like(w) if (last and zero_last) else w, "b": jnp.zeros(sizes[i + 1])}
        if not last or norm_last:
            layer.update(scale=jnp.ones(sizes[i + 1]), offset=jnp.zeros(sizes[i + 1]))
        layers.append(layer)
    return layers


def _net_apply(layers, x, final=None, drop_key=None, drop: float = 0.0):
    """``final`` is the activation after the LayerNorm of the last layer (None: plain linear output).
    Dropout acts on the first linear layer, before its LayerNorm."""
    for i, p in enumerate(layers):
        x = x @ p["w"] + p["b"]
        if i == 0 and drop_key is not None and drop > 0.0:
            x = jnp.where(jax.random.bernoulli(drop_key, 1.0 - drop, x.shape), x / (1.0 - drop), 0.0)
        if "scale" in p:
            m = jnp.mean(x, -1, keepdims=True)
            v = jnp.mean((x - m) ** 2, -1, keepdims=True)
            x = (x - m) * jax.lax.rsqrt(v + 1e-5) * p["scale"] + p["offset"]
            x = _mish(x) if i < len(layers) - 1 else final(x)
    return x


class Nets(NamedTuple):
    """Weights of the networks of the world model and its heads."""
    enc: Any
    dyn: Any
    rew: Any
    term: Any
    q: Any          # leading axis num_q


class Meta(NamedTuple):
    """Static part of a policy."""
    cfg: Config
    obs_dim: int      # one flat observation
    act_dim: int
    discount: float   # per plant step, unless ``Hyper`` says otherwise
    limit: int = 0    # plant steps of a full episode, for the clock


class Hyper(NamedTuple):
    """Settings that are data, not part of the program: runs that differ only in these share one ``vmap``."""
    lr: jax.Array
    entropy_coef: jax.Array
    temperature: jax.Array
    discount: jax.Array      # per plant step
    min_std: jax.Array       # of the planner
    max_std: jax.Array       # of the planner; if below 1 also of the random phase


@jax.tree_util.register_pytree_node_class
class TDMPCPolicy:
    """Everything needed to act: networks, policy prior, observation statistics, ``hyper``; plus static ``meta``."""

    def __init__(self, nets: Nets, pi: Any, rms: Any, hyper: Hyper, meta: Meta):
        self.nets, self.pi, self.rms, self.hyper, self.meta = nets, pi, rms, hyper, meta

    @property
    def gamma(self):
        """Discount per decision."""
        return self.hyper.discount ** self.meta.cfg.action_repeat

    def tree_flatten(self):
        return (self.nets, self.pi, self.rms, self.hyper), self.meta

    @classmethod
    def tree_unflatten(cls, meta, children):
        return cls(*children, meta)


def _hyper(c: Config, discount: float) -> Hyper:
    return Hyper(*(jnp.float32(v) for v in (c.lr, c.entropy_coef, c.temperature, discount, c.min_std, c.max_std)))


def _policy_init(key, meta: Meta, hyper: Hyper | None = None) -> TDMPCPolicy:
    c, a = meta.cfg, meta.act_dim
    hyper = _hyper(c, meta.discount) if hyper is None else hyper
    if c.latent_dim % c.simnorm_dim:
        raise ValueError("latent_dim must be a multiple of simnorm_dim")
    if c.clock not in ("off", "encoder", "known"):
        raise ValueError(f"clock={c.clock!r}")
    k = jax.random.split(key, 6)
    y, h = c.latent_dim, c.mlp_dim                   # ``y`` is learned; ``z`` adds the known clock
    z = y + CLOCK * int(c.clock == "known")
    x_dim = _stack_dim(meta)
    nets = Nets(enc=_net_init(k[0], (x_dim, c.enc_dim, y), True),
                dyn=_net_init(k[1], (z + a, h, h, y), True),
                rew=_net_init(k[2], (z + a, h, h, c.num_bins), False, zero_last=True),
                term=_net_init(k[3], (z, h, h, 1), False),
                q=jax.vmap(lambda kk: _net_init(kk, (z + a, h, h, c.num_bins), False, zero_last=True))(
                    jax.random.split(k[4], c.num_q)))
    return TDMPCPolicy(nets, _net_init(k[5], (z, h, h, 2 * a), False), rms_init(x_dim), hyper, meta)


def _encode(nets: Nets, rms, x, c: Config):
    y = _net_apply(nets.enc, rms_normalize(rms, x) if c.normalize_obs else x, lambda y: simnorm(y, c.simnorm_dim))
    return jnp.concatenate([y, x[..., :CLOCK]], -1) if c.clock == "known" else y     # the newest clock leads ``x``


def _next(nets: Nets, z, a, c: Config):
    y = _net_apply(nets.dyn, jnp.concatenate([z, a], -1), lambda y: simnorm(y, c.simnorm_dim))
    return jnp.concatenate([y, _clock_next(z[..., c.latent_dim:])], -1) if c.clock == "known" else y


def _reward(nets: Nets, z, a, c: Config):
    return two_hot_inv(_net_apply(nets.rew, jnp.concatenate([z, a], -1)), c)


def _pi(pi, z, key, c: Config):
    """Tanh-Gaussian policy prior -> (action, scaled entropy sample)."""
    mean, s = jnp.split(_net_apply(pi, z), 2, axis=-1)
    log_std = c.log_std_min + 0.5 * (c.log_std_max - c.log_std_min) * (jnp.tanh(s) + 1.0)
    eps = jax.random.normal(key, mean.shape)
    logp = jnp.sum(-0.5 * eps**2 - log_std - 0.9189385332, axis=-1)
    return jnp.tanh(mean + jnp.exp(log_std) * eps), -logp * mean.shape[-1]


def _q_logits(q, z, a, drop_key=None, drop: float = 0.0):
    x = jnp.concatenate([z, a], -1)
    if drop_key is None:
        return jax.vmap(lambda p: _net_apply(p, x))(q)
    ks = jax.random.split(drop_key, q[0]["w"].shape[0])
    return jax.vmap(lambda p, k: _net_apply(p, x, drop_key=k, drop=drop))(q, ks)


def _q_two(q, z, a, key, c: Config, reduce, drop: float = 0.0):
    """``reduce`` over two randomly chosen members; only those two are evaluated."""
    k1, k2 = jax.random.split(key)
    pick = jax.random.permutation(k1, c.num_q)[:2]
    sub = jax.tree.map(lambda x: x[pick], q)
    return reduce(two_hot_inv(_q_logits(sub, z, a, k2 if drop > 0.0 else None, drop), c), axis=0)


# ---- observation history ---------------------------------------------------------------------------
CLOCK_SCALES = (1.0, 4.0, 16.0, 64.0)      # decisions
CLOCK = 1 + len(CLOCK_SCALES)


def _clock(left):
    """Functions of the number of decisions left [...] -> [..., CLOCK]; the first one can be inverted."""
    left = jnp.maximum(left, 0.0)[..., None]
    return jnp.concatenate([jnp.log1p(left) / 7.0, jnp.exp(-left / jnp.asarray(CLOCK_SCALES))], -1)


def _clock_next(k):
    """The clock one decision later."""
    return _clock(jnp.expm1(7.0 * k[..., 0]) - 1.0)


def _with_clock(o, age, meta: Meta):
    """Put the clock in front of the observation; ``age`` [...] plant steps of the episode have passed."""
    if meta.cfg.clock == "off":
        return o
    return jnp.concatenate([_clock((meta.limit - age.astype(jnp.float32)) / meta.cfg.action_repeat), o], -1)


def _reading_dim(meta: Meta) -> int:
    return meta.obs_dim + CLOCK * int(meta.cfg.clock != "off")


def _stack_dim(meta: Meta) -> int:
    h = meta.cfg.history
    return h * _reading_dim(meta) + (h - 1) * meta.act_dim


def _stack_init(o, meta: Meta):
    """[..., obs_dim] -> encoder input at the start of an episode: the first observation repeated."""
    h = meta.cfg.history
    return jnp.concatenate([o] * h + [jnp.zeros(o.shape[:-1] + ((h - 1) * meta.act_dim,))], -1)


def _stack_push(x, a, o, meta: Meta):
    h, d, m = meta.cfg.history, _reading_dim(meta), meta.act_dim
    if h == 1:
        return o
    return jnp.concatenate([o, x[..., :(h - 1) * d], a, x[..., h * d:h * d + (h - 2) * m]], -1)


# ---- planning ----------------------------------------------------------------------------------------
def _iterations(c: Config, act_dim: int) -> int:
    return c.iterations + 2 * int(act_dim >= 20)


def _latent_plan(pol: TDMPCPolicy, x, mean0, key, explore: bool):
    """Plan for one plant from encoder input ``x``. ``mean0`` [H, A] is the shifted previous solution.
    Returns (action, final mean)."""
    c, act_dim, gamma = pol.meta.cfg, pol.meta.act_dim, pol.gamma
    H, n_pi, n = c.horizon, c.pi_samples, c.samples
    iters = _iterations(c, act_dim)
    k_pi, k_it, k_pick, k_noise = jax.random.split(key, 4)
    z0 = _encode(pol.nets, pol.rms, x, c)

    def value(acts, k):                                        # Eq. 6; acts [H, n, A]
        def step(carry, a):
            z, g, disc, alive = carry
            g = g + jnp.where(alive > 0.0, disc * _reward(pol.nets, z, a, c), 0.0)
            z = _next(pol.nets, z, a, c)
            if c.episodic:
                alive = alive * (_net_apply(pol.nets.term, z)[..., 0] <= 0.0)
            return (z, g, disc * gamma, alive), None

        z = jnp.broadcast_to(z0, (acts.shape[1],) + z0.shape)
        one = jnp.ones(acts.shape[1])
        (z, g, disc, alive), _ = jax.lax.scan(step, (z, 0.0 * one, jnp.float32(1.0), one), acts, unroll=H)
        k1, k2 = jax.random.split(k)
        a, _ = _pi(pol.pi, z, k1, c)
        return g + jnp.where(alive > 0.0, disc * _q_two(pol.nets.q, z, a, k2, c, jnp.mean), 0.0)

    pi_acts = jnp.zeros((H, 0, act_dim))
    if n_pi:
        def prior(z, k):
            a, _ = _pi(pol.pi, z, k, c)
            return _next(pol.nets, z, a, c), a
        _, pi_acts = jax.lax.scan(prior, jnp.broadcast_to(z0, (n_pi,) + z0.shape), jax.random.split(k_pi, H), unroll=H)

    def iteration(carry, k):
        mean, std = carry
        ks, kv = jax.random.split(k)
        smp = mean[:, None] + std[:, None] * jax.random.normal(ks, (H, n - n_pi, act_dim))
        acts = jnp.concatenate([pi_acts, jnp.clip(smp, -1.0, 1.0)], axis=1)
        v = value(acts, kv)
        top, idx = jax.lax.top_k(jnp.where(jnp.isfinite(v), v, -1e30), c.elites)
        el = acts[:, idx]
        w = jax.nn.softmax(pol.hyper.temperature * (top - top[0]))     # TD-MPC Eq. 4
        mean = jnp.einsum("k,hka->ha", w, el)
        std = jnp.sqrt(jnp.einsum("k,hka->ha", w, (el - mean[:, None]) ** 2))
        return (mean, jnp.clip(std, pol.hyper.min_std, pol.hyper.max_std)), (el[0], w)

    (mean, std), (el0, w) = jax.lax.scan(iteration, (mean0, jnp.full((H, act_dim), pol.hyper.max_std)),
                                         jax.random.split(k_it, iters))
    a = el0[-1][jax.random.categorical(k_pick, jnp.log(w[-1] + 1e-30))]
    if explore:                        # training always draws
        a = a + std[0] * jax.random.normal(k_noise, a.shape)
    elif c.act_mean:
        a = mean[0]
    return jnp.clip(a, -1.0, 1.0), mean


def _shift(mean):
    return jnp.concatenate([mean[1:], jnp.zeros_like(mean[:1])], 0)


class Carry(NamedTuple):
    """Memory of the controller between two decisions."""
    mean: jax.Array      # [H, A] shifted solution of the previous step
    x: jax.Array         # encoder input of the previous step
    act: jax.Array       # previous action
    left: jax.Array      # plant steps for which that action is still held
    age: jax.Array       # plant steps of the episode that have passed


def init_carry(policy: TDMPCPolicy) -> Carry:
    """Memory for one plant. Uses only the static part of ``policy``."""
    m = policy.meta
    return Carry(jnp.zeros((m.cfg.horizon, m.act_dim)), jnp.zeros(_stack_dim(m)), jnp.zeros(m.act_dim), jnp.int32(0), jnp.int32(0))


def _encoder_input(carry: Carry, obs, first, meta: Meta):
    o = _with_clock(obs, carry.age, meta)
    return jnp.where(first, _stack_init(o, meta), _stack_push(carry.x, carry.act, o, meta))


def _decide(policy: TDMPCPolicy, carry: Carry, obs, first, key, explore: bool):
    x = _encoder_input(carry, obs, first, policy.meta)
    a, mean = _latent_plan(policy, x, jnp.where(first, 0.0, carry.mean), key, explore)
    return a, Carry(_shift(mean), x, a, jnp.int32(policy.meta.cfg.action_repeat - 1), carry.age + 1)


def _decide_prior(policy: TDMPCPolicy, carry: Carry, obs, first, key, explore: bool):
    m = policy.meta
    x = _encoder_input(carry, obs, first, m)
    mean, _ = jnp.split(_net_apply(policy.pi, _encode(policy.nets, policy.rms, x, m.cfg)), 2, axis=-1)
    a = jnp.tanh(mean)
    return a, Carry(carry.mean, x, a, jnp.int32(m.cfg.action_repeat - 1), carry.age + 1)


def _held(decide):
    def act(policy: TDMPCPolicy, carry: Carry, obs, first, key):
        carry = carry._replace(age=jnp.where(first, 0, carry.age))
        if policy.meta.cfg.action_repeat == 1:
            return decide(policy, carry, obs, first, key, False)
        return jax.lax.cond((carry.left > 0) & ~jnp.asarray(first),
                            lambda: (carry.act, carry._replace(left=carry.left - 1, age=carry.age + 1)),
                            lambda: decide(policy, carry, obs, first, key, False))
    return act


act_fn = _held(_decide)
act_fn.__doc__ = """One plant step: (policy, carry, flat observation, first, key) -> (action in [-1, 1]^A, carry).
``first`` marks the first step of an episode, where the memory is ignored."""
prior_act_fn = _held(_decide_prior)
prior_act_fn.__doc__ = """The policy prior alone (its mode), without planning; same signature as ``act_fn``."""


def make_act(pair, cfg: Config):
    """-> (act_fn, init_carry) for the referee."""
    return act_fn, init_carry


# ---- learning ----------------------------------------------------------------------------------------
class Batch(NamedTuple):
    """Windows of consecutive transitions drawn from the replay."""
    x0: jax.Array      # [B, X]
    act: jax.Array     # [H, B, A]
    rew: jax.Array     # [H, B]
    x1: jax.Array      # [H, B, X]   encoder input after each action (the terminal one at an episode end)
    term: jax.Array    # [H, B]      1.0 at a true termination, 0.0 at a time limit
    discount: Any = None    # [H, B] of what follows each transition; None: that of a full decision


class Learner(NamedTuple):
    """Networks, target networks and optimiser states."""
    policy: TDMPCPolicy
    q_target: Any
    opt_enc: Any
    opt_model: Any
    opt_pi: Any
    scale: jax.Array


def learner_init(key, meta: Meta, hyper: Hyper | None = None) -> Learner:
    """New learner."""
    p = _policy_init(key, meta, hyper)
    return Learner(p, p.nets.q, adam_init(p.nets.enc), adam_init(p.nets._replace(enc=())), adam_init(p.pi),
                   jnp.float32(1.0))


def model_loss(nets: Nets, pol: TDMPCPolicy, q_target, b: Batch, key):
    """Eq. 3. Returns (loss, (latents [H+1, B, Z], parts))."""
    c, gamma = pol.meta.cfg, pol.gamma if b.discount is None else b.discount
    k_a, k_q, k_drop = jax.random.split(key, 3)
    H = b.act.shape[0]
    z1 = jax.lax.stop_gradient(_encode(pol.nets, pol.rms, b.x1, c))
    a1, _ = _pi(pol.pi, z1, k_a, c)
    y = jax.lax.stop_gradient(b.rew + gamma * (1.0 - b.term) * _q_two(q_target, z1, a1, k_q, c, jnp.min))

    def roll(z, a):
        z = _next(nets, z, a, c)
        return z, z

    z0 = _encode(nets, pol.rms, b.x0, c)
    _, zs = jax.lax.scan(roll, z0, b.act, unroll=H)
    zs = jnp.concatenate([z0[None], zs], 0)
    lam = c.rho ** jnp.arange(H, dtype=jnp.float32)
    za = jnp.concatenate([zs[:-1], b.act], -1)
    consistency = jnp.mean(lam * jnp.mean((zs[1:] - z1)[..., :c.latent_dim] ** 2, (1, 2)))
    reward = jnp.mean(lam * jnp.mean(_soft_ce(_net_apply(nets.rew, za), b.rew, c), 1))
    value = jnp.mean(lam * jnp.mean(_soft_ce(_q_logits(nets.q, zs[:-1], b.act, k_drop, c.dropout), y, c), 2))
    term = jnp.float32(0.0)
    if c.episodic:
        tl = _net_apply(nets.term, zs[1:])[..., 0]
        term = jnp.mean(jax.nn.softplus(tl) - b.term * tl)
    beyond = lambda v: jnp.mean(((symlog(v) < c.vmin) | (symlog(v) > c.vmax)).astype(jnp.float32))
    loss = (c.consistency_coef * consistency + c.reward_coef * reward + c.value_coef * value
            + c.termination_coef * term)
    return loss, (zs, {"consistency_loss": consistency, "reward_loss": reward, "value_loss": value,
                       "termination_loss": term, "model_loss": loss, "clipped_rewards": beyond(b.rew), "clipped_targets": beyond(y)})


def update(ln: Learner, b: Batch, key):
    """One gradient step on the model (Eq. 3), then one on the policy prior (Eq. 4)."""
    pol, c, hyper = ln.policy, ln.policy.meta.cfg, ln.policy.hyper
    k_m, k_a, k_q = jax.random.split(key, 3)
    (_, (zs, parts)), g = jax.value_and_grad(model_loss, has_aux=True)(pol.nets, pol, ln.q_target, b, k_m)
    norm = jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(g)))
    g = jax.tree.map(lambda x: x * jnp.minimum(1.0, c.grad_clip / (norm + 1e-6)), g)
    kw = dict(eps=1e-8, max_grad_norm=0.0)
    enc, opt_enc, _ = adam_update(pol.nets.enc, g.enc, ln.opt_enc, hyper.lr * c.enc_lr_scale, **kw)
    rest, opt_model, _ = adam_update(pol.nets._replace(enc=()), g._replace(enc=()), ln.opt_model, hyper.lr, **kw)
    nets = rest._replace(enc=enc)
    zs = jax.lax.stop_gradient(zs)
    lam = c.rho ** jnp.arange(zs.shape[0], dtype=jnp.float32)

    # The sign of the entropy term is that of maximum-entropy RL, which the text around Eq. 4 describes.
    def pi_loss(pi):
        a, ent = _pi(pi, zs, k_a, c)
        q = _q_two(nets.q, zs, a, k_q, c, jnp.mean, c.dropout)
        lo, hi = jnp.percentile(jax.lax.stop_gradient(q[0]), jnp.asarray([5.0, 95.0]))
        scale = ln.scale + c.tau * (jnp.maximum(hi - lo, 1.0) - ln.scale)
        return -jnp.mean(lam * jnp.mean(hyper.entropy_coef * ent + q / scale, 1)), (scale, jnp.mean(ent), jnp.mean(q[0]))

    (pl, (scale, ent, q0)), gp = jax.value_and_grad(pi_loss, has_aux=True)(pol.pi)
    pi, opt_pi, _ = adam_update(pol.pi, gp, ln.opt_pi, hyper.lr, eps=1e-5, max_grad_norm=c.grad_clip)
    q_target = jax.tree.map(lambda t, s: t + c.tau * (s - t), ln.q_target, nets.q)
    parts = {**parts, "pi_loss": pl, "pi_entropy": ent, "q_scale": scale, "q_mean": q0, "grad_norm": norm}
    return Learner(TDMPCPolicy(nets, pi, pol.rms, hyper, pol.meta), q_target, opt_enc, opt_model, opt_pi, scale), parts


# ---- replay ------------------------------------------------------------------------------------------
class Replay(NamedTuple):
    """Transitions of N plants in time order, and the list of rows where a window of H consecutive
    steps of one episode starts (windows never cross an episode end)."""
    x: jax.Array         # [T * N, X]; row t * N + e
    act: jax.Array
    rew: jax.Array
    x1: jax.Array
    term: jax.Array
    discount: jax.Array  # of what follows: a hold cut short by the time limit has fewer plant steps
    starts: Buffer       # int32 rows
    ends: Buffer         # those of them whose window finishes an episode
    run: jax.Array       # [N] steps of the current episode already stored


def replay_init(steps: int, n: int, x_dim: int, act_dim: int) -> Replay:
    """Empty replay for `steps` decisions of `n` plants."""
    m = steps * n
    return Replay(jnp.zeros((m, x_dim)), jnp.zeros((m, act_dim)), jnp.zeros(m), jnp.zeros((m, x_dim)),
                  jnp.zeros(m), jnp.zeros(m), buffer_init(jnp.int32(0), m), buffer_init(jnp.int32(0), m), jnp.zeros(n, jnp.int32))


def replay_add(rp: Replay, t, x, act, rew, x1, term, discount, done, horizon: int) -> Replay:
    """Store step ``t`` of all plants. ``t`` must count up from 0."""
    n = rew.shape[0]
    put = lambda buf, v: jax.lax.dynamic_update_slice_in_dim(buf, v.astype(buf.dtype), t * n, axis=0)
    run = rp.run + 1
    row = (t - horizon + 1) * n + jnp.arange(n, dtype=jnp.int32)
    starts = buffer_add(rp.starts, row, run >= horizon)
    ends = buffer_add(rp.ends, row, (run >= horizon) & done)
    return Replay(put(rp.x, x), put(rp.act, act), put(rp.rew, rew), put(rp.x1, x1), put(rp.term, term),
                  put(rp.discount, discount), starts, ends, jnp.where(done, 0, run))


def replay_sample(rp: Replay, key, batch: int, horizon: int, end_fraction: float = 0.0) -> Batch:
    """`batch` windows of `horizon` transitions; the share `end_fraction` of them ends with an episode."""
    n = rp.run.shape[0]
    pick = jax.random.randint(key, (batch,), 0, jnp.maximum(rp.starts.size, 1))
    row = rp.starts.data[pick]
    m = int(round(end_fraction * batch))
    if m:
        last = jax.random.randint(jax.random.fold_in(key, 1), (m,), 0, jnp.maximum(rp.ends.size, 1))
        row = row.at[:m].set(jnp.where(rp.ends.size > 0, rp.ends.data[last], row[:m]))
    rows = row[None] + n * jnp.arange(horizon, dtype=jnp.int32)[:, None]
    return Batch(rp.x[row], rp.act[rows], rp.rew[rows], rp.x1[rows], rp.term[rows], rp.discount[rows])


LARGEST = 2000.0
"""Largest reward of the random phase in units of the typical one. The bins end at 22025; this leaves a factor of 11
for returns and for costs that the random phase has not shown. Chosen from the bins, not from scores."""


def typical_reward(rew):
    """Median size of the nonzero rewards, but at least 1/2000 of the largest: on a plant that mostly coasts the
    median can be a rounding residue, and every real cost would lie beyond the bins."""
    size = jnp.abs(rew)
    median = jnp.nan_to_num(jnp.nanmedian(jnp.where(size > 0.0, size, jnp.nan)), nan=1.0)
    return jnp.maximum(jnp.maximum(median, jnp.max(size) / LARGEST), 1e-6)


CLIPPED = ("clipped_rewards", "clipped_targets")
SUMS = ("skipped_updates", "done_updates", *CLIPPED)      # over updates; ``CLIPPED`` become shares at every checkpoint


def loss_burst(loss):
    """Largest over median model loss after the first quarter of the iterations, both of means over up to 100 iterations. With
    learning rates of 3e-3 and more the loss of a fixed batch returns now and then almost to its start; this records it."""
    tail = loss[loss.shape[0] // 4:]
    size = max(1, min(100, tail.shape[0] // 30))
    blocks = jnp.nanmean(tail[:tail.shape[0] // size * size].reshape(-1, size), 1)
    return jnp.nanmax(blocks) / jnp.nanmedian(blocks)


def learn_step(ln: Learner, rp: Replay, key, cfg: Config):
    """One update from the replay buffer. Without a complete window (every episode so far was shorter than the
    horizon) nothing is learned and the update is counted in ``skipped_updates``."""
    k1, k2 = jax.random.split(key)
    new, m = update(ln, replay_sample(rp, k1, cfg.batch, cfg.horizon, cfg.end_fraction), k2)
    ok = rp.starts.size > 0
    keep = lambda a, b: jax.tree.map(lambda x, y: jnp.where(ok, x, y), a, b)
    return keep(new, ln), {**keep(m, jax.tree.map(lambda v: jnp.full_like(v, jnp.nan), m)),
                           "skipped_updates": 1.0 - ok.astype(jnp.float32)}


# ---- training loop -------------------------------------------------------------------------------------
def paper_discount(episode_steps: int) -> float:
    """Eq. 7: clip((T/5 - 1) / (T/5), [0.95, 0.995])."""
    t = episode_steps / 5.0
    return float(min(max((t - 1.0) / t, 0.95), 0.995))


def _step_discount(cfg: Config, pair) -> float:
    return float(pair.gamma if cfg.discount is None else cfg.discount)


def plan(cfg: Config, budget: int, episode_steps: int, act_dim: int = 1) -> dict:
    """Static schedule for a plant-step budget: a random phase, then planning with updates."""
    n = cfg.num_envs * cfg.action_repeat     # plant steps per iteration
    iters = budget // n
    decisions = -(-episode_steps // cfg.action_repeat)                                      # T of the learner, per episode
    want = cfg.seed_steps if cfg.seed_steps is not None else max(5 * decisions, 1000) * cfg.action_repeat      # Eq. 8
    warm = min(want, budget // 4) // n
    if warm < cfg.horizon:
        raise ValueError(f"budget {budget} is too small: {n} plant steps per iteration, horizon {cfg.horizon}")
    main = iters - warm
    # at most ``num_checkpoints``, evenly spaced: the training does not depend on how often it is saved
    ckpt = max(c for c in range(1, max(1, min(cfg.num_checkpoints, main)) + 1) if main % c == 0)
    ratio = Fraction(cfg.utd * cfg.num_envs).limit_denominator(100)     # updates per iteration
    if ratio <= 0 or abs(float(ratio) - cfg.utd * cfg.num_envs) > 1e-9:
        raise ValueError(f"utd * num_envs = {cfg.utd * cfg.num_envs}: not a positive fraction with a denominator up to 100")
    first, later = max(1, int(round(cfg.utd * warm * cfg.num_envs))), main * ratio.numerator // ratio.denominator
    return {"warmup_iters": warm, "main_iters": main, "iters_per_checkpoint": main // ckpt, "num_checkpoints": ckpt,
            "updates_per_iter": int(ratio) if ratio.denominator == 1 else float(ratio), "warmup_updates": first,
            "updates": first + later, "iters": iters, "real_steps": iters * n, "planner_iterations": _iterations(cfg, act_dim)}


class TrainState(NamedTuple):
    """Everything a training run carries from one iteration to the next."""
    ln: Learner
    replay: Replay
    plant: Any
    obs: jax.Array       # [N, obs_dim]
    first: jax.Array     # [N] the next action is the first of an episode
    carry: Carry         # leading axis N
    key: jax.Array
    r_scale: jax.Array   # factor on the rewards the learner sees
    phi: jax.Array       # [N] potential of the current observation (0 without shaping)


def _potential(pair, cfg: Config):
    """Batched potential of an observation, or zero."""
    if cfg.shaping is None:
        return lambda obs, n: jnp.zeros(n)
    if cfg.shaping != "potential":
        raise ValueError(f"unknown shaping {cfg.shaping!r}")
    fn = getattr(pair.twin, "training_potential_obs", None)
    if fn is None:
        raise ValueError(f"{pair.name}: the environment defines no training_potential_obs(obs)")
    return lambda obs, n: jnp.reshape(jax.vmap(fn)(obs), (n,)).astype(jnp.float32)


def make_train(pair, cfg: Config, budget: int, real: Any = None):
    """-> (run, plan). ``run(key, hyper=None) -> (policy, snaps, metrics, plant_state)`` is pure and can be vmapped
    over keys and over ``Hyper``, which replaces the values of ``cfg`` and of the pair."""
    real = VecPlant(pair.plant, cfg.num_envs) if real is None else real
    flatten = ObsFlattener(real.observation_space())
    meta = Meta(cfg, flatten.dim, pair.plant.act_dim, _step_discount(cfg, pair), int(pair.episode_steps))
    n, H = cfg.num_envs, cfg.horizon
    pl = plan(cfg, budget, pair.episode_steps, meta.act_dim)
    potential = _potential(pair, cfg)

    rows = pl["iters"] if cfg.action_repeat == 1 else pl["real_steps"] // n      # every decision takes one step of every plant at least

    def interact(st: TrainState, t, random: bool) -> tuple[TrainState, dict]:
        k_act, k_env, key = jax.random.split(st.key, 3)
        pol = st.ln.policy
        if random:
            x = jax.vmap(lambda c, o, f: _encoder_input(c, o, f, meta))(st.carry, st.obs, st.first)
            act, top = jax.random.uniform(k_act, (n, meta.act_dim), minval=-1.0, maxval=1.0), pol.hyper.max_std
            act = jnp.where(top < 1.0, jnp.clip(top * jax.random.normal(k_act, act.shape), -1.0, 1.0), act)
            carry = Carry(st.carry.mean, x, act, st.carry.left, st.carry.age)
        else:
            act, carry = jax.vmap(lambda c, o, f, k: _decide(pol, c, o, f, k, True))(
                st.carry, st.obs, st.first, jax.random.split(k_act, n))
        x = carry.x
        last = lambda info: (flatten(info["terminal_obs"]), info["episode_return"], potential(info["terminal_obs"], n))
        cut = lambda info, d: jnp.asarray(info["truncated"], bool) & d
        # a held action derives every key: a parent key must not be used next to its children
        k_first = jax.random.fold_in(k_env, 0) if cfg.action_repeat > 1 else k_env
        ps, obs2, r, d, info = real.step(st.plant, act, k_first)
        age = st.carry.age + 1                       # of the episode that this transition belongs to
        now = (ps, obs2, r, d, cut(info, d), last(info), age, jnp.where(d, 0, age))

        def hold(c, i):
            """The same action again. An episode end closes the transition, and the plant waits for the next decision: an
            episode begins with a decision of its own, as in the evaluation. So does the end of the budget."""
            ps, *before = c
            _, r, d, trunc, _, age, new = before
            wait = d | (ps.real_steps + jnp.sum(~d) > pl["real_steps"])
            ps, obs2, r2, d2, info = real.step(ps, act, jax.random.fold_in(k_env, i), wait)
            after = [obs2, r + pol.hyper.discount**i * r2, d2, cut(info, d2), last(info), age + 1, jnp.where(d2, 0, new + 1)]
            return (ps, *jax.tree.map(lambda a, b: jnp.where(wait.reshape((n,) + (1,) * (jnp.ndim(b) - 1)), a, b), before, after)), None

        if cfg.action_repeat > 1:                    # one compiled copy of the plant, however long the hold
            now, _ = jax.lax.scan(hold, now, jnp.arange(1, cfg.action_repeat))
        ps, obs2, r, d, trunc, end, age, new = now
        x1 = _stack_push(x, act, _with_clock(end[0], age, meta), meta)
        carry = carry._replace(age=new)
        term = (d & ~trunc).astype(jnp.float32)
        steps = age - st.carry.age                   # plant steps that this decision was held
        disc = jnp.where(steps == cfg.action_repeat, pol.gamma, pol.hyper.discount**steps)
        shaped = r + disc * (1.0 - term) * end[2] - st.phi
        rp = replay_add(st.replay, t, x, act, shaped * st.r_scale, x1, term, disc, d, H)
        ln = st.ln._replace(policy=TDMPCPolicy(pol.nets, pol.pi, rms_update(pol.rms, x), pol.hyper, meta))
        m = {"step_reward": jnp.mean(r), "episodes": jnp.sum(d).astype(jnp.float32),
             "return_sum": jnp.sum(jnp.where(d, end[1], 0.0)),
             "terminations": jnp.sum(term)}
        return TrainState(ln, rp, ps, flatten(obs2), d, carry, key, st.r_scale, potential(obs2, n)), m

    def learn(st: TrainState, count: int):
        k_upd, key = jax.random.split(st.key)
        ln, m = jax.lax.scan(lambda ln, k: learn_step(ln, st.replay, k, cfg), st.ln, jax.random.split(k_upd, count))
        skipped = jnp.sum(m["skipped_updates"])
        return st._replace(ln=ln, key=key), {**jax.tree.map(lambda v: v[-1], m), "skipped_updates": skipped,
                                             "done_updates": count - skipped, **{k: jnp.nansum(m[k]) for k in CLIPPED}}

    ratio = Fraction(pl["updates_per_iter"]).limit_denominator(100)
    whole, part = int(ratio), ratio - int(ratio)      # updates of every iteration, and the share of iterations with one more

    def learn_some(st: TrainState, i):
        """The updates of iteration ``i`` after the random phase; a ratio of 0.5 makes one update every second time."""
        if not part:
            return learn(st, whole)
        due = lambda i: i * part.numerator // part.denominator

        def rest(s):
            if whole:
                return learn(s, whole)
            m = jax.eval_shape(lambda s: learn(s, 1)[1], s)
            return s, {k: jnp.full(v.shape, 0.0 if k in SUMS else jnp.nan, v.dtype) for k, v in m.items()}
        return jax.lax.cond(due(i + 1) > due(i), lambda s: learn(s, whole + 1), rest, st)

    def random_phase(key, hyper: Hyper | None = None) -> tuple[TrainState, dict]:
        k_net, k_plant, k_loop = jax.random.split(key, 3)
        ln = learner_init(k_net, meta, hyper)
        ps, obs = real.reset(k_plant)
        phi = potential(obs, n)
        st = TrainState(ln, replay_init(rows, n, _stack_dim(meta), meta.act_dim), ps, flatten(obs),
                        jnp.ones(n, bool), jax.vmap(lambda _: init_carry(ln.policy))(jnp.arange(n)), k_loop,
                        jnp.float32(1.0 if cfg.reward_scale is None else cfg.reward_scale), phi)
        return jax.lax.scan(lambda s, t: interact(s, t, True), st, jnp.arange(pl["warmup_iters"]))

    def run(key, hyper: Hyper | None = None):
        st, warm = random_phase(key, hyper)
        if cfg.reward_scale is None:
            seen = pl["warmup_iters"] * n
            scale = 1.0 / typical_reward(st.replay.rew[:seen])
            st = st._replace(r_scale=scale, replay=st.replay._replace(rew=st.replay.rew * scale))
        st, before = learn(st, pl["warmup_updates"])

        def body(s, t):
            s, m1 = interact(s, t, False)
            s, m2 = learn_some(s, t - pl["warmup_iters"])
            return s, {**m1, **m2}

        def chunk(s, j):
            t = pl["warmup_iters"] + j * pl["iters_per_checkpoint"] + jnp.arange(pl["iters_per_checkpoint"])
            s, m = jax.lax.scan(body, s, t)
            out = {k: jnp.nanmean(v) if part else jnp.mean(v)
                   for k, v in m.items() if k not in ("episodes", "return_sum", "terminations", *SUMS)}
            out.update(episodes=jnp.sum(m["episodes"]), terminations=jnp.sum(m["terminations"]), **{k: jnp.sum(m[k]) for k in SUMS}, loss_burst=loss_burst(m["model_loss"]), plant_steps=s.plant.real_steps,
                       return_sum=jnp.sum(m["return_sum"]))
            return s, (out, s.ln.policy)

        st, (metrics, snaps) = jax.lax.scan(chunk, st, jnp.arange(pl["num_checkpoints"]))
        counts = (*SUMS, "episodes", "terminations", "return_sum")
        t, extra = jnp.int32(pl["iters"]), {k: jnp.float32(0.0) for k in counts}
        if cfg.action_repeat > 1:                     # the plant steps not taken while waiting: further decisions, with updates at the same ratio
            def more(c):
                s, m = body(c[0], c[1])
                return s, c[1] + 1, {k: c[2][k] + m[k] for k in counts}
            st, t, extra = jax.lax.while_loop(lambda c: c[0].plant.real_steps + n <= pl["real_steps"], more, (st, t, extra))
            snaps = jax.tree.map(lambda a, b: a.at[-1].set(b), snaps, st.ln.policy)
            metrics["plant_steps"] = metrics["plant_steps"].at[-1].set(st.plant.real_steps)
        metrics.update({k: metrics[k].at[-1].add(extra[k]) for k in counts})
        eps = metrics["episodes"]
        metrics["train_return"] = jnp.where(eps > 0, metrics.pop("return_sum") / jnp.maximum(eps, 1.0), jnp.nan)
        metrics["decisions"] = t * n
        metrics["updates"] = jnp.sum(metrics["done_updates"] + metrics["skipped_updates"]) + before["done_updates"] + before["skipped_updates"]
        eps = jnp.sum(warm["episodes"])
        metrics["reward_scale"] = st.r_scale
        for m, name in ((metrics, ""), (before, "warmup_")):
            metrics.update({name + k: m[k] / jnp.maximum(m["done_updates"], 1.0) for k in CLIPPED} | {name + k: m[k] for k in SUMS[:2]})
        metrics["random_return"] = jnp.where(eps > 0, jnp.sum(warm["return_sum"]) / jnp.maximum(eps, 1.0), jnp.nan)
        return st.ln.policy, snaps, metrics, st.plant

    run.random_phase = random_phase      # for tests: the replay buffer before any learning
    return run, pl


def report(metrics) -> dict:
    """Shares of the training targets beyond the bins, updates without data and the largest burst of the loss, over the
    whole training, one number per seed. Warns where a share exceeds 1 % or an update was skipped."""
    first = lambda k: np.atleast_1d(np.asarray(metrics["warmup_" + k], np.float64))
    later = lambda k: np.atleast_2d(np.asarray(metrics[k], np.float64))
    done = lambda k: first(k) * first("done_updates") + (later(k) * later("done_updates")).sum(-1)
    out = {k: done(k) / np.maximum(first("done_updates") + later("done_updates").sum(-1), 1) for k in CLIPPED}
    out["skipped_updates"] = np.atleast_2d(np.asarray(metrics["skipped_updates"])).sum(-1) + np.asarray(metrics["warmup_skipped_updates"])
    out["loss_burst"] = np.nanmax(np.atleast_2d(np.asarray(metrics["loss_burst"])), axis=-1)
    for k in CLIPPED:
        if (out[k] > 0.01).any():
            warnings.warn(f"TD-MPC2: {k} {np.round(out[k], 4).tolist()} of the training targets lie beyond the bins")
    if (out["skipped_updates"] > 0).any():
        warnings.warn(f"TD-MPC2: updates without a complete window of the horizon: {out['skipped_updates'].tolist()}")
    out["decisions"], out["updates"] = (np.atleast_1d(np.asarray(metrics[k], np.float64)) for k in ("decisions", "updates"))
    return out


def _usage(cfg, pl, plant_state, metrics) -> dict:
    """What a training used; of several seeds, the largest number."""
    n, most = cfg.num_envs, lambda v: int(np.max(np.asarray(v)))
    counted = sorted({int(v) for v in np.ravel(plant_state.real_steps)})
    left = n if cfg.action_repeat > 1 else 1          # with held actions fewer steps than plants can remain
    if not all(pl["real_steps"] - left < v <= pl["real_steps"] for v in counted):
        raise RuntimeError(f"plant-step ledger mismatch: counted {counted}, planned {pl['real_steps']}")
    decisions, updates = most(metrics["decisions"]), most(metrics["updates"])
    searched = decisions - pl["warmup_iters"] * n
    return {"real_steps": counted[-1], "num_checkpoints": pl["num_checkpoints"],
            "checkpoint_real_steps": np.atleast_2d(np.asarray(metrics["plant_steps"])).max(0).tolist(),
            # latent steps imagined: by the planner and in the training windows
            "model_steps": searched * (cfg.samples * pl["planner_iterations"] + cfg.pi_samples) * cfg.horizon + cfg.batch * cfg.horizon * updates,
            "updates": updates, "decisions": decisions,
            "plan": pl, "final_plant_state": plant_state}


@full_precision
def train(pair, cfg: Config, key, budget: int, real: Any = None):
    """One jit-compiled run under a plant-step budget. ``real`` defaults to ``VecPlant(pair.plant,
    cfg.num_envs)``; tests pass a taped or replaying plant. Returns (policy, checkpoints[C], metrics[C],
    usage)."""
    run, pl = make_train(pair, cfg, budget, real)
    policy, snaps, metrics, ps = jax.jit(run)(key)
    report(metrics)
    return policy, snaps, metrics, _usage(cfg, pl, ps, metrics)


@full_precision
def train_seeds(pair, cfg: Config, keys, budget: int):
    """``train`` for several keys in one program. Every output gains a leading seed axis; the budget
    and the ledger are per seed."""
    run, pl = make_train(pair, cfg, budget)
    policy, snaps, metrics, ps = jax.jit(jax.vmap(run))(keys)
    report(metrics)
    return policy, snaps, metrics, _usage(cfg, pl, ps, metrics)

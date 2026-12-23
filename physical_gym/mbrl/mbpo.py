# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Model-based policy optimisation with a learned ensemble (tier T1).

References (equation, algorithm and table numbers of the arXiv versions):

* M. Janner, J. Fu, M. Zhang, S. Levine, "When to Trust Your Model: Model-Based Policy
  Optimization", NeurIPS 2019 (arXiv:1906.08253). Algorithm 2: per epoch, fit the model on the
  environment data; per environment step, add the real transition, branch M short model rollouts of
  length k from states sampled from the environment data, and take G policy updates on model data.
  Theorem 4.3 motivates short branched rollouts. Appendix C, Table 1: ensemble of B = 7
  probabilistic networks, a member drawn uniformly at random for every predicted step, E = 1000
  environment steps per epoch, M = 400 rollouts per step, G = 20-40 updates per step.
* K. Chua, R. Calandra, R. McAllister, S. Levine, "Deep Reinforcement Learning in a Handful of
  Trials using Probabilistic Dynamics Models", NeurIPS 2018 (arXiv:1805.12114): each member
  outputs a diagonal Gaussian, is trained by negative log-likelihood and has learned soft bounds on the log-variance.
* T. Haarnoja et al., "Soft Actor-Critic Algorithms and Applications" (arXiv:1812.05905): the
  policy optimiser (twin Q-functions, tanh-Gaussian actor, automatic temperature with target
  entropy -dim(A)).

What differs from the papers (all of it is reported with the results):
* no bootstrap data sets: every member draws its own independent minibatches from all plant data. In Chua et al. each member has a fixed
  data set, resampled with replacement; here the members differ by initial weights and by the order of the minibatches only;
* the model is trained for a fixed number of gradient steps per epoch (no hold-out early stopping),
  so that the whole run is one jit-compiled program;
* episode termination is not known to the learner: the model has a termination head (logistic)
  and a rollout stops when it predicts termination with probability > 0.5;
* a fraction ``real_ratio`` of every policy batch comes from the environment data;
* with small plant budgets the epoch length and the random warm-up are shortened (see ``plan``);
  the rollout length k follows ``rollout_schedule``.
The plant is touched only through ``VecPlant.reset`` / ``VecPlant.step``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import numpy as np
import jax.numpy as jnp

from .buffer import Buffer, buffer_add, buffer_init, buffer_sample, buffer_valid
from .common import (ObsFlattener, all_finite, check_nonfinite, keep_if, adam_init, adam_update, mlp_apply, mlp_init, rms_init, rms_normalize,
                     rms_update, scan_with_checkpoints)
from .plant import VecPlant
from ..train.sac import squashed_sample
from ..device import full_precision


@dataclass
class MBPOConfig:
    """Settings; symbols as in Janner et al. 2019."""
    num_envs: int = 1                 # plants stepped in parallel
    epoch_steps: int = 1000           # E: plant steps between model fits
    init_random_steps: int = 5000     # uniform-random warm-up (shortened for small budgets)
    rollouts_per_step: int = 400      # M, per plant step: ``num_envs`` times as many per vector step
    updates_per_step: int = 20        # G, per plant step: ``num_envs`` times as many per vector step
    rollout_schedule: tuple = (1, 1, 0, 1)   # (k_min, k_max, epoch_a, epoch_b), linear in between
    real_ratio: float = 0.05
    ensemble: int = 7                 # B
    model_hidden: tuple = (200, 200, 200, 200)
    model_lr: float = 1e-3
    model_batch: int = 256
    model_train_steps: int = 500      # gradient steps per epoch
    model_retain_epochs: int = 1
    hidden: tuple = (256, 256)
    lr: float = 3e-4
    batch: int = 256
    tau: float = 0.005
    init_alpha: float = 1.0
    init_log_std: float = 0.0         # log standard deviation of the untrained policy, before tanh
    max_nonfinite_fraction: float = 0.01   # more skipped (non-finite) updates than this stops the run
    model_free: bool = False          # True: no model, one update per plant step on plant data
    num_checkpoints: int = 10


class ActorParams(NamedTuple):
    """Actor network and the statistics that standardise its input."""
    net: Any
    obs_rms: Any


class SACParams(NamedTuple):
    """Actor, critics, target critics and log temperature."""
    actor: ActorParams
    q: Any            # (q1, q2)
    q_target: Any
    log_alpha: jax.Array


class Model(NamedTuple):
    """Ensemble of networks, limits of the log-variance and the scales of inputs and targets."""
    nets: Any         # MLP params with a leading ensemble axis
    max_logvar: jax.Array
    min_logvar: jax.Array
    in_mean: jax.Array
    in_std: jax.Array
    out_mean: jax.Array
    out_std: jax.Array


class Transition(NamedTuple):
    """One transition as the policy optimiser sees it."""
    obs: jax.Array
    act: jax.Array
    rew: jax.Array
    next_obs: jax.Array
    term: jax.Array   # 1.0 at a true termination (not at a time limit)


class MBPOState(NamedTuple):
    """Everything a training run carries from one epoch to the next."""
    sac: SACParams
    opt: Any          # (actor, q, alpha) Adam states
    model: Model
    opt_model: Any
    d_env: Buffer
    d_model: Buffer
    plant: Any
    obs: jax.Array
    model_steps: jax.Array
    key: jax.Array


# ---- policy optimiser (soft actor-critic) --------------------------------------------------------
def actor_sample(actor: ActorParams, obs, key):
    """Sampled action in [-1, 1] and its log probability."""
    out = mlp_apply(actor.net, rms_normalize(actor.obs_rms, obs), jax.nn.relu)
    mean, log_std = jnp.split(out, 2, axis=-1)
    log_std = jnp.clip(log_std, -5.0, 2.0)
    return squashed_sample(mean, log_std, jax.random.normal(key, mean.shape))


def actor_act(actor: ActorParams, obs, key, deterministic: bool = False):
    """Action in [-1, 1]: a sample, or the squashed mean if `deterministic`."""
    if deterministic:
        out = mlp_apply(actor.net, rms_normalize(actor.obs_rms, obs), jax.nn.relu)
        return jnp.tanh(jnp.split(out, 2, axis=-1)[0])
    return actor_sample(actor, obs, key)[0]


def _q(qp, rms, obs, act):
    x = jnp.concatenate([rms_normalize(rms, obs), act], -1)
    return mlp_apply(qp, x, jax.nn.relu)[..., 0]


def sac_update(sac: SACParams, opt, batch: Transition, key, gamma, cfg: MBPOConfig, act_dim: int):
    """One update of critics, actor and temperature on a batch."""
    k1, k2 = jax.random.split(key)
    rms = sac.actor.obs_rms
    alpha = jnp.exp(sac.log_alpha)
    a2, logp2 = actor_sample(sac.actor, batch.next_obs, k1)
    q_next = jnp.minimum(_q(sac.q_target[0], rms, batch.next_obs, a2), _q(sac.q_target[1], rms, batch.next_obs, a2))
    y = jax.lax.stop_gradient(batch.rew + gamma * (1.0 - batch.term) * (q_next - alpha * logp2))

    def q_loss(q):
        return jnp.mean((_q(q[0], rms, batch.obs, batch.act) - y) ** 2 + (_q(q[1], rms, batch.obs, batch.act) - y) ** 2)

    def pi_loss(net):
        a, logp = actor_sample(ActorParams(net, rms), batch.obs, k2)
        qv = jnp.minimum(_q(sac.q[0], rms, batch.obs, a), _q(sac.q[1], rms, batch.obs, a))
        return jnp.mean(alpha * logp - qv), logp

    ql, qg = jax.value_and_grad(q_loss)(sac.q)
    (pl, logp), pg = jax.value_and_grad(pi_loss, has_aux=True)(sac.actor.net)
    ag = -jnp.mean(jax.lax.stop_gradient(logp) - act_dim)   # gradient of -log_alpha * (logp + target entropy)
    o_a, o_q, o_al = opt
    net, o_a, _ = adam_update(sac.actor.net, pg, o_a, cfg.lr, eps=1e-8, max_grad_norm=0.0)
    q, o_q, _ = adam_update(sac.q, qg, o_q, cfg.lr, eps=1e-8, max_grad_norm=0.0)
    log_alpha, o_al, _ = adam_update(sac.log_alpha, ag, o_al, cfg.lr, eps=1e-8, max_grad_norm=0.0)
    q_t = jax.tree.map(lambda t, s: (1.0 - cfg.tau) * t + cfg.tau * s, sac.q_target, q)
    ok = all_finite((qg, pg, ag))       # a non-finite gradient skips the whole update and is counted
    new = keep_if(ok, (SACParams(ActorParams(net, rms), q, q_t, log_alpha), (o_a, o_q, o_al)), (sac, opt))
    return new[0], new[1], {"q_loss": ql, "pi_loss": pl, "finite": ok}


# ---- ensemble model ----------------------------------------------------------------------------
def model_init(key, obs_dim, act_dim, cfg: MBPOConfig) -> Model:
    """New ensemble."""
    out = 2 * (obs_dim + 1) + 1          # mean and log-variance of (delta obs, reward), termination logit
    nets = jax.vmap(lambda k: mlp_init(k, (obs_dim + act_dim, *cfg.model_hidden, out)))(
        jax.random.split(key, cfg.ensemble))
    d = obs_dim + 1
    return Model(nets, jnp.full((d,), 0.5), jnp.full((d,), -10.0), jnp.zeros(obs_dim + act_dim),
                 jnp.ones(obs_dim + act_dim), jnp.zeros(d), jnp.ones(d))


def _model_forward(net, model: Model, obs, act):
    x = (jnp.concatenate([obs, act], -1) - model.in_mean) / model.in_std
    out = mlp_apply(net, x, jax.nn.swish)
    d = model.out_mean.shape[0]
    mean, logvar, term_logit = out[..., :d], out[..., d:2 * d], out[..., -1]
    logvar = model.max_logvar - jax.nn.softplus(model.max_logvar - logvar)
    logvar = model.min_logvar + jax.nn.softplus(logvar - model.min_logvar)
    return mean, logvar, term_logit


def model_predict(model: Model, obs, act, key):
    """One imagined step for a batch: a uniformly drawn member per row, a sample from its Gaussian.
    Returns (next_obs, reward, terminated)."""
    k1, k2 = jax.random.split(key)
    n = obs.shape[0]
    member = jax.random.randint(k1, (n,), 0, jax.tree.leaves(model.nets)[0].shape[0])

    def one(m, o, a, k):
        net = jax.tree.map(lambda x: x[m], model.nets)
        mean, logvar, tl = _model_forward(net, model, o, a)
        y = (mean + jnp.exp(0.5 * logvar) * jax.random.normal(k, mean.shape)) * model.out_std + model.out_mean
        return o + y[:-1], y[-1], tl > 0.0

    return jax.vmap(one)(member, obs, act, jax.random.split(k2, n))


def model_fit(model: Model, opt, d_env: Buffer, key, cfg: MBPOConfig):
    """Refresh the normalisers from the data, then ``model_train_steps`` likelihood steps; every
    member draws its own minibatches from all the data (no bootstrap data sets)."""
    w = buffer_valid(d_env).astype(jnp.float32)[:, None]
    nv = jnp.maximum(jnp.sum(w), 1.0)
    data = d_env.data
    x = jnp.concatenate([data.obs, data.act], -1)
    y = jnp.concatenate([data.next_obs - data.obs, data.rew[:, None]], -1)

    def stat(v):
        mean = jnp.sum(v * w, 0) / nv
        return mean, jnp.sqrt(jnp.sum(w * (v - mean) ** 2, 0) / nv) + 1e-6

    (im, isd), (om, osd) = stat(x), stat(y)
    model = model._replace(in_mean=im, in_std=isd, out_mean=om, out_std=osd)

    def loss_fn(train, keys):
        nets, max_lv, min_lv = train
        mdl = model._replace(nets=nets, max_logvar=max_lv, min_logvar=min_lv)

        def member_loss(net, k):
            b = buffer_sample(d_env, k, cfg.model_batch)
            mean, logvar, tl = _model_forward(net, mdl, b.obs, b.act)
            tgt = (jnp.concatenate([b.next_obs - b.obs, b.rew[:, None]], -1) - om) / osd
            nll = jnp.mean(jnp.sum((mean - tgt) ** 2 * jnp.exp(-logvar) + logvar, -1))
            bce = jnp.mean(jax.nn.softplus(tl) - b.term * tl)
            return nll + bce, jnp.mean((mean - tgt) ** 2)

        losses, mse = jax.vmap(member_loss)(nets, keys)
        return jnp.sum(losses) + 0.01 * (jnp.sum(max_lv) - jnp.sum(min_lv)), jnp.mean(mse)

    def step(c, k):
        train, opt = c
        (_, mse), g = jax.value_and_grad(loss_fn, has_aux=True)(train, jax.random.split(k, cfg.ensemble))
        new = adam_update(train, g, opt, cfg.model_lr, eps=1e-8, max_grad_norm=0.0)[:2]
        ok = all_finite(g)
        return keep_if(ok, new, (train, opt)), (mse, ok)

    (train, opt), (mse, ok) = jax.lax.scan(step, ((model.nets, model.max_logvar, model.min_logvar), opt),
                                     jax.random.split(key, cfg.model_train_steps))
    return model._replace(nets=train[0], max_logvar=train[1], min_logvar=train[2]), opt, (mse[-1], jnp.sum(~ok))


# ---- training loop -----------------------------------------------------------------------------
def plan(cfg: MBPOConfig, budget: int) -> dict:
    """Static schedule for a plant-step budget. Small budgets shorten the epoch (at least 8 model
    fits per run) and the random warm-up (at most a tenth of the budget). With a model the warm-up lasts at least
    one epoch: the model is first fitted at the start of the second epoch, and before that there is no model data
    for the policy to learn from."""
    n = cfg.num_envs
    iters = budget // n
    epoch_iters = max(1, min(cfg.epoch_steps, max(budget // 8, n)) // n)
    epochs = max(1, iters // epoch_iters)
    ckpt = max(1, min(cfg.num_checkpoints, epochs))
    ckpt = max(c for c in range(1, ckpt + 1) if epochs % c == 0)       # equal blocks, without giving up an epoch
    warm = min(cfg.init_random_steps, budget // 10) // n
    if not cfg.model_free:
        if epochs < 2:
            raise ValueError("budget too small: the model is fitted for the first time after one epoch")
        warm = max(warm, epoch_iters)
    return {"iters": epochs * epoch_iters, "epoch_iters": epoch_iters, "epochs": epochs,
            "num_checkpoints": ckpt, "warmup_iters": warm, "real_steps": epochs * epoch_iters * n}


def make_train(pair, cfg: MBPOConfig, budget: int, real: Any = None):
    """Returns (run, schedule); ``run(key)`` is a pure function of the key (jit it, vmap it over seeds)."""
    real = VecPlant(pair.plant, cfg.num_envs) if real is None else real
    flatten = ObsFlattener(real.observation_space())
    obs_dim, act_dim = flatten.dim, pair.plant.act_dim
    gamma, scale, n = pair.gamma, pair.reward_scale, cfg.num_envs
    pl = plan(cfg, budget)
    k_min, k_max, ep_a, ep_b = cfg.rollout_schedule
    use_model = not cfg.model_free
    g_updates = n * (1 if cfg.model_free else cfg.updates_per_step)
    n_real = cfg.batch if cfg.model_free else max(1, int(round(cfg.batch * cfg.real_ratio)))
    m_roll = n * cfg.rollouts_per_step

    def init(key):
        ks = jax.random.split(key, 6)
        net = mlp_init(ks[0], (obs_dim, *cfg.hidden, 2 * act_dim), out_scale=0.01)
        net[-1] = net[-1]._replace(b=net[-1].b.at[act_dim:].add(cfg.init_log_std))
        actor = ActorParams(net, rms_init(obs_dim))
        q = (mlp_init(ks[1], (obs_dim + act_dim, *cfg.hidden, 1)), mlp_init(ks[2], (obs_dim + act_dim, *cfg.hidden, 1)))
        sac = SACParams(actor, q, q, jnp.log(jnp.float32(cfg.init_alpha)))
        opt = (adam_init(actor.net), adam_init(q), adam_init(sac.log_alpha))
        model = model_init(ks[3], obs_dim, act_dim, cfg)
        ex = Transition(jnp.zeros(obs_dim), jnp.zeros(act_dim), jnp.float32(0), jnp.zeros(obs_dim), jnp.float32(0))
        d_env = buffer_init(ex, pl["real_steps"] + n)
        cap_model = (cfg.model_retain_epochs * pl["epoch_iters"] * m_roll * k_max) if use_model else 1
        d_model = buffer_init(ex, cap_model)
        ps, obs = real.reset(ks[4])
        return MBPOState(sac, opt, model, adam_init((model.nets, model.max_logvar, model.min_logvar)),
                         d_env, d_model, ps, flatten(obs), jnp.int32(0), ks[5])

    def env_iter(st: MBPOState, x):
        it, k_now = x
        k_act, k_env, k_roll, k_upd, k_next = jax.random.split(st.key, 5)
        # 1. one plant step per parallel plant
        a_pol = actor_act(st.sac.actor, st.obs, k_act)
        a_rand = jax.random.uniform(k_act, a_pol.shape, minval=-1.0, maxval=1.0)
        act = jnp.where(it < pl["warmup_iters"], a_rand, a_pol)
        ps, obs2, r, d, info = real.step(st.plant, act, k_env)
        obs2 = flatten(obs2)
        term_obs = flatten(info["terminal_obs"])
        trunc = jnp.asarray(info["truncated"], bool) & d
        tr = Transition(st.obs, act, r * scale, jnp.where(d[:, None], term_obs, obs2),
                        (d & ~trunc).astype(jnp.float32))
        d_env = buffer_add(st.d_env, tr)
        sac = st.sac._replace(actor=st.sac.actor._replace(obs_rms=rms_update(st.sac.actor.obs_rms, st.obs)))
        d_model, model_steps = st.d_model, st.model_steps
        # 2. branched model rollouts (Algorithm 2), from the first fit on
        fitted = it >= pl["epoch_iters"]
        if use_model:
            start = buffer_sample(d_env, k_roll, m_roll).obs

            def roll(c, kj):
                o, alive, dm, cnt = c
                k, j = kj
                ka, kp = jax.random.split(k)
                a = actor_act(sac.actor, o, ka)
                o2, rew, term = model_predict(st.model, o, a, kp)
                ok = alive & fitted & (j < k_now) & jnp.all(jnp.isfinite(o2), -1) & jnp.isfinite(rew)
                dm = buffer_add(dm, Transition(o, a, rew, o2, term.astype(jnp.float32)), ok)
                return (o2, ok & ~term, dm, cnt + jnp.sum(ok, dtype=jnp.int32)), None

            (_, _, d_model, model_steps), _ = jax.lax.scan(
                roll, (start, jnp.ones((m_roll,), bool), d_model, model_steps),
                (jax.random.split(jax.random.fold_in(k_roll, 1), k_max), jnp.arange(k_max)))

        # 3. policy updates
        def upd(c, k):
            sac, opt = c
            kr, km, ku = jax.random.split(k, 3)
            b = buffer_sample(d_env, kr, n_real)
            if use_model:
                bm = buffer_sample(d_model, km, cfg.batch - n_real)
                b = jax.tree.map(lambda x, y: jnp.concatenate([x, y], 0), b, bm)
            sac, opt, m = sac_update(sac, opt, b, ku, gamma, cfg, act_dim)
            return (sac, opt), m

        (sac_new, opt_new), m = jax.lax.scan(upd, (sac, st.opt), jax.random.split(k_upd, g_updates))
        learn = it >= pl["warmup_iters"]
        if use_model and n_real < cfg.batch:
            learn = learn & (d_model.size > 0)      # every rollout so far may have been non-finite
        sac, opt = jax.tree.map(lambda a, b: jnp.where(learn, a, b), (sac_new, opt_new), (sac, st.opt))
        metrics = {"q_loss": m["q_loss"][-1], "step_reward": jnp.mean(r), "alpha": jnp.exp(sac.log_alpha),
                   "policy_updates_skipped": jnp.where(learn, jnp.sum(~m["finite"]), 0),
                   "policy_updates": jnp.where(learn, g_updates, 0)}
        return MBPOState(sac, opt, st.model, st.opt_model, d_env, d_model, ps, obs2, model_steps, k_next), metrics

    def epoch(st: MBPOState, e):
        k_fit, k_next = jax.random.split(st.key)
        st = st._replace(key=k_next)
        mse, fit_bad = jnp.float32(0.0), jnp.int32(0)
        if use_model:
            model, opt_model, (mse, fit_bad) = model_fit(st.model, st.opt_model, st.d_env, k_fit, cfg)
            has = st.d_env.size > 0      # before the first plant data exists there is nothing to fit
            fit_bad = jnp.where(has, fit_bad, 0)
            model, opt_model = jax.tree.map(lambda a, b: jnp.where(has, a, b), (model, opt_model),
                                            (st.model, st.opt_model))
            st = st._replace(model=model, opt_model=opt_model)
        frac = jnp.clip((e - ep_a) / max(ep_b - ep_a, 1), 0.0, 1.0)
        k_now = jnp.round(k_min + frac * (k_max - k_min)).astype(jnp.int32)
        its = e * pl["epoch_iters"] + jnp.arange(pl["epoch_iters"])
        st, m = jax.lax.scan(env_iter, st, (its, jnp.full_like(its, k_now)))
        return st, {"q_loss": jnp.mean(m["q_loss"]), "step_reward": jnp.mean(m["step_reward"]),
                    "alpha": m["alpha"][-1], "model_mse": mse, "rollout_k": k_now.astype(jnp.float32),
                    "policy_updates_skipped": jnp.sum(m["policy_updates_skipped"]),
                    "policy_updates": jnp.sum(m["policy_updates"]), "model_updates_skipped": fit_bad}

    def run(key):
        st = init(key)
        st, metrics, snaps = scan_with_checkpoints(epoch, st, pl["epochs"], pl["num_checkpoints"],
                                                   lambda s: s.sac.actor)
        return st.sac.actor, snaps, metrics, st.plant, st.model_steps

    return run, pl


def check_model_fit(cfg: MBPOConfig, pl: dict, skipped) -> dict:
    """``skipped``: [epoch] model updates dropped because of a non-finite gradient. The fit of the first epoch has no data, is discarded
    and does not count. Raises above ``max_nonfinite_fraction``."""
    return check_nonfinite("MBPO model fit", np.sum(np.asarray(skipped)), (pl["epochs"] - 1) * cfg.model_train_steps, cfg.max_nonfinite_fraction)


@full_precision
def train_mbpo(pair, cfg: MBPOConfig, key, budget: int, real: Any = None):
    """One jit-compiled run. ``real`` defaults to ``VecPlant(pair.plant, cfg.num_envs)``; tests pass a
    taped or replaying plant. Returns (final actor, checkpoints[C], metrics, usage dict); the final
    plant state is in ``usage["final_plant_state"]``."""
    run, pl = make_train(pair, cfg, budget, real)
    n = cfg.num_envs
    actor, snaps, metrics, plant_state, model_steps = jax.jit(run)(key)
    counted = int(plant_state.real_steps)
    if counted != pl["real_steps"]:
        raise RuntimeError(f"plant-step ledger mismatch: counted {counted}, planned {pl['real_steps']}")
    per_ckpt = pl["epochs"] // pl["num_checkpoints"] * pl["epoch_iters"] * n
    usage = {"real_steps": counted, "model_steps": int(model_steps), "num_checkpoints": pl["num_checkpoints"],
             "checkpoint_real_steps": [(c + 1) * per_ckpt for c in range(pl["num_checkpoints"])],
             "plan": pl, "final_plant_state": plant_state, "reward_scale": float(pair.reward_scale)}
    usage["nonfinite_updates"] = check_nonfinite("MBPO policy and value gradients",
                                                 np.sum(np.asarray(metrics["policy_updates_skipped"])),
                                                 np.sum(np.asarray(metrics["policy_updates"])), cfg.max_nonfinite_fraction)
    if not cfg.model_free:
        usage["nonfinite_model_updates"] = check_model_fit(cfg, pl, metrics["model_updates_skipped"])
    return actor, snaps, metrics, usage


def make_act(pair, cfg, deterministic: bool = True):
    """Mean action; ``deterministic=False`` samples as in training."""
    return (lambda pp, obs, key: actor_act(pp, obs, key, deterministic)), None

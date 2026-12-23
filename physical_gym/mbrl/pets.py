# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""PETS: probabilistic ensembles with trajectory sampling (tier T1, planning in a learned model).

Reference: K. Chua, R. Calandra, R. McAllister, S. Levine, "Deep Reinforcement Learning in a Handful
of Trials using Probabilistic Dynamics Models", NeurIPS 2018 (arXiv:1805.12114). Numbers below are
those of the arXiv version.

* Algorithm 1: one trial with a random controller, then per trial: fit the ensemble on all data,
  control the next trial by MPC with CEM, append the data;
* Eq. (1): every member outputs a diagonal Gaussian and is fitted by negative log-likelihood on its
  own bootstrap sample (N draws with replacement from the N transitions recorded, Section 4), B = 5;
* Appendix A.1: soft bounds on the log-variance with learned limits and a small penalty on them;
* Appendix A.5: the network predicts the change of the state;
* Section 5.1: P = 20 particles; TS1 changes the member of a particle every step, TS-inf keeps it;
* Appendix A.6: three layers of 500 swish units, weights drawn from a truncated normal with
  variance 1 / fan-in.
Values the paper does not print are those of the authors' cart-pole configuration
(github.com/kchua/handful-of-trials, MIT licence, Copyright (c) 2019 Kurtland Chua): horizon 25, CEM
with 400 samples, 40 elites, 5 iterations, momentum 0.1; 5 epochs of minibatches of 32 per trial,
Adam 1e-3, L2 weights 1e-4, 2.5e-4, 2.5e-4, 5e-4. No code was copied.

What differs from the paper:
* the reward function is not given to the learner. It is one more output of the network, and plans
  are scored with its mean; pass ``reward_fn(obs, action, next_obs)`` to use a known one;
* termination is learned too (one logistic output, ``learn_termination``); a particle that has
  probably terminated (p > 0.5) collects no more reward;
* targets are standardised like the inputs, so the variance limits have the same meaning for
  every unit system;
* TS1 permutes the particles over the members at every step, so each member always propagates P / B
  particles of a candidate (balanced instead of independent draws);
* angles are not re-encoded: the learner takes the instruments as they are;
* ``action_repeat`` > 1 holds a decision for several plant steps and learns the transition over all of
  them (for plants whose control period is much shorter than the task); every plant step is counted. After an episode end
  inside a held action the plant waits for the next decision; these steps are neither taken nor counted;
* ``num_envs`` plants may run in parallel within a trial; every one of their steps is counted;
* ``refit_growth`` > 0 skips fits while the data have hardly grown.
The paper's tasks have trials of 150 to 1000 steps and at most 300 trials. With trials of 100 steps and a budget of 1e5, fitting before
every trial with batches of 32 would take most of the time.
The plant is touched only through ``VecPlant.reset`` / ``VecPlant.step``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.fast import run_if
from ..core.env import tree_where
from .buffer import Buffer, buffer_add, buffer_init
from .common import ObsFlattener, adam_init, adam_update, scan_with_checkpoints
from .planners import CEMConfig, make_mpc, make_planner
from .plant import VecPlant
from ..device import full_precision

__all__ = ["PETSConfig", "Ensemble", "ensemble_init", "ensemble_forward", "ensemble_fit", "learned_objective",
           "make_pets_policy", "make_act", "plan_schedule", "make_train", "train_pets", "Config", "train"]


@dataclass
class PETSConfig:
    """Settings; the differences from the paper are listed in the module docstring."""
    num_envs: int = 1
    trial_steps: int = 0              # plant steps per plant and trial; 0 = one episode
    action_repeat: int = 1            # plant steps one decision is held; the model predicts that many steps at once
    ensemble: int = 5                 # B
    hidden: tuple = (500, 500, 500)
    weight_decay: tuple = (1e-4, 2.5e-4, 2.5e-4, 5e-4)
    lr: float = 1e-3
    batch: int = 32
    epochs: int = 5                   # passes over the data per trial
    refit_growth: float = 0.0         # fit again once the data have grown by this fraction since the last fit; 0 = before every trial (the
                                      # paper). Fitting before each of T trials costs T^2 / 2 passes over a trial, with 0.1 about 11 T
    plan_dtype: str = "float32"       # number format of the hidden layers inside a plan; "bfloat16" halves the memory traffic, which is what
                                      # limits planning on a GPU. States, rewards and the fit stay in float32
    common_noise: bool = False        # True: all candidates of a plan meet the same noise draws (one set per particle and step); the
                                      # differences between candidates get less noisy, and drawing the noise costs nothing
    min_fit_steps: int = 0            # lower bound on the gradient steps per trial (ours, 0 = off)
    particles: int = 20               # P
    propagation: str = "ts1"          # "ts1" or "tsinf"
    learn_termination: bool = True
    plan_gamma: float = 1.0           # the paper sums rewards without discount
    horizon: int = 25
    samples: int = 400
    elites: int = 40
    iterations: int = 5
    momentum: float = 0.1
    planner: Any = None               # a CEMConfig / MPPIConfig replacing the five fields above
    num_checkpoints: int = 10

    def planner_config(self):
        return self.planner or CEMConfig(horizon=self.horizon, samples=self.samples, elites=self.elites,
                                         iterations=self.iterations, momentum=self.momentum, init_std=0.5)


class Ensemble(NamedTuple):
    """Weights of the ensemble, limits of the log-variance and the scales of inputs and targets."""
    w: tuple                 # per layer [B, in, out]
    b: tuple                 # per layer [B, 1, out]
    max_logvar: jax.Array
    min_logvar: jax.Array
    in_mean: jax.Array
    in_std: jax.Array
    out_mean: jax.Array      # of (delta obs, reward)
    out_std: jax.Array


class Row(NamedTuple):
    """One recorded transition."""
    obs: jax.Array
    act: jax.Array
    rew: jax.Array
    next_obs: jax.Array
    term: jax.Array


class PETSState(NamedTuple):
    """Everything a training run carries from one trial to the next."""
    model: Ensemble
    opt: Any
    data: Buffer
    plant: Any
    obs: jax.Array
    first: jax.Array
    plans: Any
    key: jax.Array


# ---- ensemble --------------------------------------------------------------------------------------
def ensemble_init(key, obs_dim: int, act_dim: int, cfg: PETSConfig) -> Ensemble:
    """New ensemble with the initialisation of the paper."""
    d = obs_dim + 1
    sizes = (obs_dim + act_dim, *cfg.hidden, 2 * d + 1)
    keys = jax.random.split(key, len(sizes) - 1)
    w = tuple(jax.random.truncated_normal(k, -2.0, 2.0, (cfg.ensemble, i, o)) / np.sqrt(i)
              for k, i, o in zip(keys, sizes[:-1], sizes[1:]))
    b = tuple(jnp.zeros((cfg.ensemble, 1, o)) for o in sizes[1:])
    return Ensemble(w, b, jnp.full((d,), 0.5), jnp.full((d,), -10.0), jnp.zeros(sizes[0]), jnp.ones(sizes[0]),
                    jnp.zeros(d), jnp.ones(d))


def ensemble_forward(m: Ensemble, obs, act, dtype=None):
    """Inputs ``[B, n, .]``: row (b, i) goes through member b. Returns standardised mean and
    log-variance of (delta obs, reward) and the termination logit."""
    x = ((jnp.concatenate([obs, act], -1) - m.in_mean) / m.in_std).astype(dtype or jnp.float32)
    for i, (w, b) in enumerate(zip(m.w, m.b)):
        x = jnp.matmul(x, w.astype(x.dtype)) + b.astype(x.dtype)
        if i < len(m.w) - 1:
            x = jax.nn.swish(x)
    x, d = x.astype(jnp.float32), m.out_mean.shape[0]
    mean, logvar, term = x[..., :d], x[..., d:2 * d], x[..., -1]
    logvar = m.max_logvar - jax.nn.softplus(m.max_logvar - logvar)
    logvar = m.min_logvar + jax.nn.softplus(logvar - m.min_logvar)
    return mean, logvar, term


def fit_steps(cfg: PETSConfig, size):
    """Gradient steps of one fit: ``epochs`` passes over ``size`` rows."""
    return jnp.maximum(cfg.epochs * jnp.ceil(size / cfg.batch).astype(jnp.int32), cfg.min_fit_steps)


def ensemble_fit(m: Ensemble, opt, data: Buffer, size, key, cfg: PETSConfig):
    """Warm-started maximum-likelihood fit on bootstrap samples of the first ``size`` rows. A pass visits every row of a
    member's sample once, in a new order each time, as in the authors' code. Returns (model, opt, last batch MSE)."""
    k_boot, k_ord = jax.random.split(key)
    rows = data.data
    cap = rows.obs.shape[0]
    ok = (jnp.arange(cap) < size).astype(jnp.float32)[:, None]
    n = jnp.maximum(jnp.sum(ok), 1.0)
    x = jnp.concatenate([rows.obs, rows.act], -1)
    y = jnp.concatenate([rows.next_obs - rows.obs, rows.rew[:, None]], -1)

    def stat(v):
        mean = jnp.sum(v * ok, 0) / n
        std = jnp.sqrt(jnp.sum(ok * (v - mean) ** 2, 0) / n)
        # a constant output keeps its raw units, as every output does in the authors' code; the smallest noise is then exp(-5) of them
        return mean, jnp.where(std < 1e-6, 1.0, std)

    (im, isd), (om, osd) = stat(x), stat(y)
    m = m._replace(in_mean=im, in_std=isd, out_mean=om, out_std=osd)
    boot = jax.random.randint(k_boot, (cfg.ensemble, cap), 0, size)     # member b's data set: boot[b, :size]
    obs_dim = rows.obs.shape[-1]

    batches = jnp.maximum(-(-size // cfg.batch), 1)

    def loss_fn(train, idx, valid):
        w, b, hi, lo = train
        mm = m._replace(w=w, b=b, max_logvar=hi, min_logvar=lo)
        xb, yb, tb = x[idx], (y[idx] - om) / osd, rows.term[idx]
        mean, logvar, tl = ensemble_forward(mm, xb[..., :obs_dim], xb[..., obs_dim:])
        avg = lambda v: jnp.sum(jnp.where(valid, v, 0.0)) / jnp.sum(valid)       # over the rows; sum over the members
        err = (mean - yb) ** 2
        nll = avg(jnp.mean(err * jnp.exp(-logvar) + logvar, -1))
        l2 = sum(0.5 * c * jnp.sum(wi**2) for c, wi in zip(cfg.weight_decay, w))
        bce = avg(jax.nn.softplus(tl) - tb * tl) if cfg.learn_termination else 0.0
        return nll + bce + l2 + 0.01 * (jnp.sum(hi) - jnp.sum(lo)), avg(jnp.mean(err, -1)) / cfg.ensemble

    def step(i, c):
        train, opt, _, order = c

        def shuffled():
            r = jax.random.uniform(jax.random.fold_in(k_ord, i), boot.shape)
            return jnp.argsort(jnp.where(jnp.arange(cap) < size, r, 2.0), axis=1)

        order = jax.lax.cond(i % batches == 0, shuffled, lambda: order)
        pos = (i % batches) * cfg.batch + jnp.arange(cfg.batch)          # the last batch of a pass may be incomplete
        idx = jnp.take_along_axis(boot, order[:, jnp.minimum(pos, size - 1)], 1)
        (_, mse), g = jax.value_and_grad(loss_fn, has_aux=True)(train, idx, pos < size)
        train, opt, _ = adam_update(train, g, opt, cfg.lr, eps=1e-8, max_grad_norm=0.0)
        return train, opt, mse, order

    train0 = (m.w, m.b, m.max_logvar, m.min_logvar)
    train, opt, mse, _ = jax.lax.fori_loop(0, fit_steps(cfg, size), step,
                                           (train0, opt, jnp.float32(0.0), jnp.zeros(boot.shape, jnp.int32)))
    return m._replace(w=train[0], b=train[1], max_logvar=train[2], min_logvar=train[3]), opt, mse


# ---- trajectory sampling -----------------------------------------------------------------------------
def learned_objective(cfg: PETSConfig, reward_fn: Callable | None = None):
    """Score of action sequences under the ensemble: mean over the P particles of the summed reward
    (line 7 of Algorithm 1). ``x0`` is the flat observation."""
    B, P = cfg.ensemble, cfg.particles
    if P % B:
        raise ValueError("particles must be a multiple of the ensemble size")
    if cfg.propagation not in ("ts1", "tsinf"):
        raise ValueError("propagation must be 'ts1' or 'tsinf'")

    def objective(m: Ensemble, x0, actions, key):
        n, h, act_dim = actions.shape
        per = P // B
        s0 = jnp.broadcast_to(x0, (B, per, n, x0.shape[-1]))            # particle (b, q) of every candidate

        def step(c, x):
            s, alive, disc, ret = c
            a, k = x
            k_perm, k_eps = jax.random.split(k)
            if cfg.propagation == "ts1":
                perm = jax.random.permutation(k_perm, P)
                s = s.reshape((P, n, -1))[perm].reshape(s.shape)
                alive = alive.reshape((P, n))[perm].reshape(alive.shape)
                ret = ret.reshape((P, n))[perm].reshape(ret.shape)
            acts = jnp.broadcast_to(a, (B, per, n, act_dim))
            mean, logvar, tl = ensemble_forward(m, s.reshape((B, per * n, -1)), acts.reshape((B, per * n, act_dim)),
                                                cfg.plan_dtype)
            mean = mean.reshape((B, per, n, -1))
            eps = jax.random.normal(k_eps, (B, per, 1, mean.shape[-1]) if cfg.common_noise else mean.shape)
            y = (mean + jnp.exp(0.5 * logvar).reshape(mean.shape) * eps) * m.out_std + m.out_mean
            s2 = s + y[..., :-1]
            if reward_fn is None:
                r = mean[..., -1] * m.out_std[-1] + m.out_mean[-1]
            else:
                r = reward_fn(s, acts, s2)
            ret = ret + disc * alive * r
            if cfg.learn_termination:
                alive = alive * (tl.reshape(alive.shape) <= 0.0)
            return (s2, alive, disc * cfg.plan_gamma, ret), None

        z = jnp.zeros((B, per, n), jnp.float32)
        (_, _, _, ret), _ = jax.lax.scan(step, (s0, z + 1.0, jnp.float32(1.0), z),
                                         (jnp.swapaxes(actions, 0, 1), jax.random.split(key, h)))
        return jnp.mean(ret, (0, 1))

    return objective


def make_pets_policy(cfg: PETSConfig, act_dim: int, reward_fn: Callable | None = None):
    """Batched controller ``(act(model, plans, obs[E], first[E], key), init(E))``."""
    mpc = make_mpc(make_planner(cfg.planner_config(), learned_objective(cfg, reward_fn), act_dim))

    def act(model, plans, obs, first, key):
        a, plans, _ = mpc.act(model, obs, plans, first, key)
        return a, plans

    return act, mpc.init


def make_act(pair, cfg: PETSConfig, reward_fn: Callable | None = None):
    """``(act_fn, init_carry)`` of one environment for the referee; the policy parameters are the
    ``Ensemble``, the memory is the warm start of the planner."""
    pl = make_planner(cfg.planner_config(), learned_objective(cfg, reward_fn), pair.plant.act_dim)

    def act(model, plan, obs, first, key):
        a, plan, _ = pl.plan(model, obs, tree_where(first, pl.init(), plan), key)
        return a, plan

    if cfg.action_repeat == 1:
        return act, pl.init()

    def held(model, c, obs, first, key):
        plan, last, k = c
        k = jnp.where(first, 0, k)
        a, plan = run_if(k % cfg.action_repeat == 0, lambda: act(model, plan, obs, first, key), (last, plan))
        return a, (plan, a, k + 1)

    return held, (pl.init(), jnp.zeros(pair.plant.act_dim), jnp.int32(0))


# ---- training loop --------------------------------------------------------------------------------------
def plan_schedule(cfg: PETSConfig, budget: int, episode_steps: int) -> dict:
    """Static schedule: whole trials that fit into the plant-step budget, the first one random."""
    t = cfg.trial_steps or episode_steps
    t = min(t, budget // (2 * cfg.num_envs))          # the first trial is random, the model is fitted before the second
    t -= t % cfg.action_repeat
    if t < 1:
        raise ValueError("budget too small for a random and a planned trial")
    trials = budget // (t * cfg.num_envs)
    ckpt = max(1, min(cfg.num_checkpoints, trials))
    ckpt = max(c for c in range(1, ckpt + 1) if trials % c == 0)       # equal blocks, without giving up a trial
    return {"trial_steps": t, "trials": trials, "num_checkpoints": ckpt, "real_steps": trials * t * cfg.num_envs}


def fit_before(cfg: PETSConfig, trials: int) -> np.ndarray:
    """[trials] bool: is the ensemble fitted before this trial? Never before the first, which is random."""
    out, last = np.zeros(trials, bool), 0
    for i in range(1, trials):
        if last == 0 or i >= last * (1.0 + cfg.refit_growth):
            out[i], last = True, i
    return out


def make_train(pair, cfg: PETSConfig, budget: int, real: Any = None, reward_fn: Callable | None = None):
    """Returns (run, schedule); ``run(key)`` is a pure function of the key (jit it, vmap it over seeds)."""
    real = VecPlant(pair.plant, cfg.num_envs) if real is None else real
    flatten = ObsFlattener(real.observation_space())
    obs_dim, act_dim, n = flatten.dim, pair.plant.act_dim, cfg.num_envs
    sch = plan_schedule(cfg, budget, pair.episode_steps)
    policy, init_plans = make_pets_policy(cfg, act_dim, reward_fn)
    rep, decisions = cfg.action_repeat, sch["trial_steps"] // cfg.action_repeat
    per_trial = decisions * n                      # rows of data
    pl = make_planner(cfg.planner_config(), None, act_dim)
    sch["model_steps"] = pl.samples_per_call * pl.horizon * cfg.particles * per_trial * (sch["trials"] - 1)

    fits = jnp.asarray(fit_before(cfg, sch["trials"]))

    def init(key):
        k1, k2, k3 = jax.random.split(key, 3)
        model = ensemble_init(k1, obs_dim, act_dim, cfg)
        ex = Row(jnp.zeros(obs_dim), jnp.zeros(act_dim), jnp.float32(0), jnp.zeros(obs_dim), jnp.float32(0))
        ps, obs = real.reset(k2)
        return PETSState(model, adam_init((model.w, model.b, model.max_logvar, model.min_logvar)),
                         buffer_init(ex, sch["real_steps"] // rep), ps, flatten(obs), jnp.ones((n,), bool), init_plans(n),
                         k3)

    def trial(st: PETSState, i):
        k_fit, k_run, k_next = jax.random.split(st.key, 3)
        model, opt, mse = jax.lax.cond(
            fits[i], lambda _: ensemble_fit(st.model, st.opt, st.data, i * per_trial, k_fit, cfg),
            lambda _: (st.model, st.opt, jnp.float32(jnp.nan)), None)

        def control(c, k):
            ps, obs, first, plans = c
            k_a, k_e = jax.random.split(k)
            act, plans = jax.lax.cond(
                i > 0, lambda _: policy(model, plans, obs, first, k_a),
                lambda _: (jax.random.uniform(k_a, (n, act_dim), minval=-1.0, maxval=1.0), plans), None)

            def hold(c, k):
                """One plant step. A row ends with the episode; the plant then waits for the next decision."""
                ps, o0, ret, end, over, term = c
                ps, o, r, d, info = real.step(ps, act, k, over) if rep > 1 else real.step(ps, act, k)
                o, last, r = jnp.where(over[:, None], o0, flatten(o)), flatten(info["terminal_obs"]), jnp.where(over, 0.0, r)
                end = jnp.where(over[:, None], end, jnp.where(d[:, None], last, o))
                term = term | (~over & d & ~jnp.asarray(info["truncated"], bool))
                return (ps, o, ret + r, end, over | d, term), r

            no = jnp.zeros((n,), bool)
            (ps, obs2, ret, end, d, term), r = jax.lax.scan(
                hold, (ps, obs, jnp.zeros(n), obs, no, no), k_e[None] if rep == 1 else jax.random.split(k_e, rep))
            return (ps, obs2, d, plans), (Row(obs, act, ret, end, term.astype(jnp.float32)), jnp.sum(r, 0))

        (ps, obs, first, plans), (rows, paid) = jax.lax.scan(control, (st.plant, st.obs, st.first, st.plans),
                                                             jax.random.split(k_run, decisions))
        # one-step error of the model on the trial it has not seen yet
        tile = lambda v: jnp.broadcast_to(v.reshape((-1, v.shape[-1])), (cfg.ensemble, per_trial, v.shape[-1]))
        mean, _, _ = ensemble_forward(model, tile(rows.obs), tile(rows.act))
        pred = jnp.mean(mean, 0)[:, :-1] * model.out_std[:-1]
        true = (rows.next_obs - rows.obs).reshape((-1, obs_dim)) - model.out_mean[:-1]
        nmse = jnp.mean((pred - true) ** 2) / jnp.maximum(jnp.mean(true**2), 1e-12)
        data = buffer_add(st.data, jax.tree.map(lambda v: v.reshape((-1,) + v.shape[2:]), rows))
        out = {"trial_return": jnp.mean(jnp.sum(paid, 0)), "fit_mse": mse, "heldout_nmse": nmse}
        return PETSState(model, opt, data, ps, obs, first, plans, k_next), out

    def run(key):
        st = init(key)
        st, metrics, (snaps, counts) = scan_with_checkpoints(trial, st, sch["trials"], sch["num_checkpoints"], lambda s: (s.model, s.plant.real_steps))
        metrics["checkpoint_steps"] = counts
        return st.model, snaps, metrics, st.plant

    return run, sch


@full_precision
def train_pets(pair, cfg: PETSConfig, key, budget: int, real: Any = None, reward_fn: Callable | None = None):
    """One jit-compiled run. Returns (final ensemble, checkpoints[C], metrics, usage dict).

    ``key`` may be a batch of keys ``[S, 2]``: the S seeds then train together (vmap) and every
    output gets a leading seed axis; ``usage`` counts the steps of one seed. A checkpoint is the
    model that controlled the last trial of its block, i.e. it was fitted without that trial."""
    run, sch = make_train(pair, cfg, budget, real, reward_fn)
    seeds = key.ndim == 2
    model, snaps, metrics, plant_state = jax.jit(jax.vmap(run) if seeds else run)(key)
    counted = np.unique(np.asarray(plant_state.real_steps))
    if counted[-1] > sch["real_steps"] or cfg.action_repeat == 1 and counted.tolist() != [sch["real_steps"]]:
        raise RuntimeError(f"plant-step ledger mismatch: counted {counted}, planned {sch['real_steps']}")
    counts = np.atleast_2d(np.asarray(metrics.pop("checkpoint_steps"))).max(0)
    usage = {"real_steps": int(counted[-1]), "model_steps": sch["model_steps"],
             "num_checkpoints": sch["num_checkpoints"], "plan": sch, "final_plant_state": plant_state,
             "checkpoint_real_steps": counts.tolist()}
    return model, snaps, metrics, usage


Config, train = PETSConfig, train_pets

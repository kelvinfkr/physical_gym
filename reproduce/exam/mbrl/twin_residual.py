# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""PPO in the twin, after a small network has learned from a few plant episodes what the twin gets wrong.

Use it when a mechanistic twin exists, plant steps are scarce, and the twin is off in a way that its parameters
cannot express. Do not use it when the twin is already good (randomised parameters alone, ``ppo_dr``, cost no plant
step), or when the error sits in something no instrument shows.

1. Data. ``budget`` plant steps are taken with the environment's rule plus slow random perturbations, a different
   amount in every episode. Next to every plant step, ``pairings`` copies of the twin take the same action; each has
   its own parameters from the twin's prior.
2. Correction. e = plant reading - twin reading, for the readings named in ``fix``. An ensemble of small networks
   learns the distribution of the change of e over one step from the twin's readings, the action and e itself:
   Gaussian, with a learned spread, because the hidden parameters of plant and twin differ from episode to
   episode.
3. Outcome. Reward and end of the episode are learned from the plant steps alone, as functions of the readings before and
   after the step and of the action (``outcomes="readings"``). Taken from the twin's own state instead (``"twin"``), they
   contradict the corrected readings: a reading at its limit on the plant would cost nothing in training.
4. Gate. If the correction does not lower the error over whole held-out episodes, it is dropped and the plain twin is used,
   reward and end included (``gate``); the learner is then ``ppo_dr``. ``usage["model_check"]`` tells which (``use``).
5. Policy. PPO is trained in the twin with parameters drawn from the prior; the policy sees twin reading + e, where
   e follows a member of the ensemble that is drawn once per episode. No plant step is taken here. With ``on_rule`` it
   learns a bounded correction of the environment's rule.

Only the public stream of the plant is used (readings, reward, end of episode). One fifth of the data episodes is
held out: ``usage["model_check"]`` compares the plain and the corrected twin on them, one step ahead and
over whole episodes.

"""
from __future__ import annotations

import dataclasses
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core.env import Wrapper
from physical_gym.leaderboard.precision import full_precision
from physical_gym.train.networks import adam_init, adam_update
from ..train.ppo import make_ppo
from physical_gym.train.overrides import stack_overrides
from ..train.sac import _mlp, _mlp_init
from physical_gym.train.spaces_util import ObsFlattener
from . import planners, residual
from .ppo_dr import randomised_twin
from .ppo_plant import _fit
from .ppo_recurrent import TRACED, view
from .ppo_recurrent import make_act as ppo_act
from .ppo_recurrent import Config as PPOBase

__all__ = ["Config", "TRACED", "train_seeds", "make_act", "collect", "fit", "check", "CorrectedTwin"]

FIX = {"battery-fastcharge": ("voltage_V", "surface_temp_C")}
"""Readings to correct, by the start of the pair's name. Other tasks: every reading."""

DEADLINE = ("battery-fastcharge", "rocket-landing")
"""Tasks whose last step is an end of the task and not a cut in time (the plant never reports ``truncated``)."""


@dataclasses.dataclass
class Config(PPOBase):
    recurrent: bool = False
    num_envs: int = 256
    num_steps: int = 64
    num_epochs: int = 4
    num_minibatches: int = 16
    lr: float = 3e-4
    ent_coef: float = 0.0
    twin_steps: int = 2_000_000      # PPO steps in the corrected twin
    fix: Any = None                  # names of the readings to correct; None: ``FIX``
    outcomes: str = "readings"       # "readings": reward and end of the episode are learned on the plant, from the readings; "twin": the twin's own
    fix_reward: bool = False         # with outcomes="twin": correct the mean of the twin's reward
    correction: bool = True          # False: same data, same training, but the twin is left as it is (the matched comparison)
    gate: bool = True                # leave the twin as it is where its correction does not lower the error over held-out episodes
    on_rule: float = 0.0             # > 0: the policy corrects the environment's rule by at most this much (of [-1, 1])
    pairings: int = 8                # twins with different parameters next to every plant episode
    perturb: float = 0.6             # largest standard deviation of the perturbation of the rule's action
    members: int = 5
    model_hidden: int = 128
    model_lr: float = 1e-3
    model_updates: int = 20_000
    model_batch: int = 1_024


# ---- the readings as one vector -------------------------------------------------------------------------
class _Obs(NamedTuple):
    names: tuple            # corrected readings
    get: Any                # obs -> [k]
    put: Any                # (obs, values [k]) -> obs


def _readings(pair, fix) -> _Obs:
    space = pair.twin.observation_space(pair.twin.default_params())
    if not hasattr(space, "spaces"):
        n = int(np.prod(space.shape))
        return _Obs(("all",), lambda o: jnp.asarray(o, jnp.float32).reshape(n), lambda o, v: v.reshape(space.shape).astype(o.dtype))
    if fix is None:
        fix = next((v for k, v in FIX.items() if pair.name.startswith(k)), None)
    names = tuple(k for k, s in space.spaces.items() if np.issubdtype(np.dtype(s.dtype), np.floating)) if fix is None else tuple(fix)
    if set(names) - set(space.spaces):
        raise ValueError(f"{pair.name} has no readings {sorted(set(names) - set(space.spaces))}")
    sizes = [int(np.prod(space.spaces[k].shape)) for k in names]
    cuts = np.cumsum([0, *sizes])

    def put(o, v):
        return {**o, **{k: v[a:b].reshape(space.spaces[k].shape) for k, a, b in zip(names, cuts[:-1], cuts[1:])}}

    return _Obs(names, lambda o: jnp.concatenate([jnp.asarray(o[k], jnp.float32).reshape(-1) for k in names]), put)


def _tree_where(c, a, b):
    return jax.tree.map(lambda x, y: jnp.where(c, x, y), a, b)


# ---- 1. data --------------------------------------------------------------------------------------------
class Data(NamedTuple):
    """[time, plants, pairings, ...]; ``ok``: plant and twin were both inside the episode."""
    x: jax.Array            # twin readings before and after the step, action
    e0: jax.Array           # plant - twin before the step
    e1: jax.Array           # ... after it
    r: jax.Array            # plant reward - twin reward
    first: jax.Array
    ok: jax.Array
    w: jax.Array            # [time, plants, ...] plant readings before and after the step, action
    out: jax.Array          # [time, plants, 2] plant reward; 1 if the episode ended for a reason other than time
    ok_r: jax.Array         # as ``ok``, and the two rewards can be compared: both episodes went on or both ended with this step


def _shape(budget: int):
    n = int(np.clip(budget // 500, 5, 256))
    return n, budget // n


def collect(pair, cfg: Config, key, budget: int) -> Data:
    """``budget`` plant steps with the perturbed rule and, in step with them, ``cfg.pairings`` twins."""
    n, T = _shape(budget)
    rd, flat = _readings(pair, cfg.fix), ObsFlattener(pair.twin.observation_space(pair.twin.default_params()))
    with jax.ensure_compile_time_eval():          # a rule may be computed with numpy from draws of the twin
        mem0, act = residual.base_controller(pair, residual.Config())
    twin, D, d = pair.twin, int(cfg.pairings), pair.plant.act_dim

    def start(k):
        kp, kt, ka, kn = jax.random.split(k, 4)
        s, o = pair.plant.reset(kp)
        pars = jax.vmap(pair.twin_sample)(jax.random.split(kt, D))
        ts, to = jax.vmap(twin.reset)(jax.random.split(ka, D), pars)
        return dict(s=s, o=o, pars=pars, ts=ts, to=to, mem=mem0, z=jnp.zeros(d), first=jnp.bool_(True),
                    alive=jnp.ones(D, bool), amp=cfg.perturb * jax.random.uniform(kn))

    def step(c, k):
        k_a, k_z, k_p, k_t, k_r = jax.random.split(k, 5)
        u, mem = act(c["mem"], c["o"], c["first"], k_a)
        z = 0.95 * c["z"] + jnp.sqrt(1 - 0.95**2) * jax.random.normal(k_z, (d,))
        u = jnp.clip(u + c["amp"] * z, -1.0, 1.0)
        mem = planners.carried_out(twin, mem, u)             # the rule remembers what was carried out, as in ``ResidualEnv``
        s, o, r, done, info = pair.plant.step(c["s"], u, k_p)
        ts, to, tr, td, _ = jax.vmap(twin.step, (0, None, 0, 0))(c["ts"], u, jax.random.split(k_t, D), c["pars"])
        e = lambda real, tw: rd.get(real)[None] - jax.vmap(rd.get)(tw)
        x = jnp.concatenate([jax.vmap(flat)(c["to"]), jax.vmap(flat)(to), jnp.broadcast_to(u, (D, d))], -1)
        ok = c["alive"]
        # the reward of the last step contains one-off costs of the end: compare it only if both end together (``ok_r``)
        rec = Data(x, e(c["o"], c["to"]), e(o, to), jnp.where(td == done, r - tr, 0.0), jnp.broadcast_to(c["first"], (D,)), ok,
                   jnp.concatenate([flat(c["o"]), flat(o), u]), jnp.stack([r, 1.0 * (done & ~info["truncated"])]), ok & (td == done))
        nxt = dict(c, s=s, o=o, ts=ts, to=to, mem=mem, z=z, first=jnp.bool_(False), alive=ok & ~td)
        return _tree_where(done, start(k_r), nxt), rec

    def one(k):
        k0, k1 = jax.random.split(k)
        return jax.lax.scan(step, start(k0), jax.random.split(k1, T))[1]

    out = jax.vmap(one)(jax.random.split(key, n))
    return jax.tree.map(lambda a: jnp.swapaxes(a, 0, 1), out)


# ---- 2. correction --------------------------------------------------------------------------------------
class Model(NamedTuple):
    nets: Any               # leading axis: members
    x_mean: jax.Array
    x_std: jax.Array
    e_std: jax.Array
    de_std: jax.Array
    r_std: jax.Array
    e_max: jax.Array
    e_start: jax.Array      # [m, k] offsets at the start of data episodes
    outcome: Any = None     # ``Outcome``, with outcomes="readings"
    use: Any = 1.0          # 0: the correction made the held-out episodes worse (``Config.gate``)


class Outcome(NamedTuple):
    """Reward and end of the episode as functions of the readings before and after a step and of the action."""
    nets: Any               # leading axis: members
    x_mean: jax.Array
    x_std: jax.Array
    r_mean: jax.Array       # [2]: steps inside the episode, last steps
    r_std: jax.Array
    r_low: jax.Array
    r_high: jax.Array
    odds: jax.Array         # log odds of the end over all data


def _outcome(net, m: Outcome, x):
    """-> (rewards [2] of a step that does not end the episode and of one that does, log odds of the end)"""
    h = _mlp(net, jnp.clip((x - m.x_mean) / m.x_std, -10, 10))
    return h[:2] * m.r_std + m.r_mean, h[2] + m.odds


def fit_outcome(data: Data, cfg: Config, key) -> Outcome:
    T, n = data.out.shape[:2]
    n_tr = n - max(1, n // 5)                                   # as in ``fit``
    rows = lambda a, part: a[:, part].reshape((-1,) + a.shape[2:])
    x, r, end = rows(data.w, slice(n_tr)), rows(data.out, slice(n_tr))[:, 0], rows(data.out, slice(n_tr))[:, 1]
    xt, rt, et = rows(data.w, slice(n_tr, n)), rows(data.out, slice(n_tr, n))[:, 0], rows(data.out, slice(n_tr, n))[:, 1]
    kind = jnp.stack([1 - end, end])
    tot = kind.sum(1)
    some = tot[1] > 0                                           # otherwise no episode of the data ended early
    pick = lambda a: jnp.stack([a[0], jnp.where(some, a[1], a[0])])
    mean = (kind @ r) / jnp.maximum(tot, 1.0)
    std = jnp.sqrt((kind * (r - mean[:, None]) ** 2).sum(1) / jnp.maximum(tot, 1.0) + 1e-12)      # centred: the difference of two large means can be negative
    low = jnp.stack([jnp.min(jnp.where(w > 0, r, jnp.inf)) for w in kind])
    high = jnp.stack([jnp.max(jnp.where(w > 0, r, -jnp.inf)) for w in kind])
    m = Outcome(None, x.mean(0), jnp.maximum(x.std(0), 1e-6), pick(mean), jnp.maximum(pick(std), 1e-3 * r.std() + 1e-6),
                pick(low), pick(high), jnp.log((tot[1] + 0.5) / (tot[0] + 0.5)))
    ends = jnp.argsort(-end)                                    # the last steps come first

    def member(key):
        k_net, k_boot, k_loop = jax.random.split(key, 3)
        net = _mlp_init(k_net, (x.shape[1], cfg.model_hidden, cfg.model_hidden, 3), 0.01)
        own = jax.random.poisson(k_boot, 1.0, (n_tr,)).astype(jnp.float32) + 1e-3          # bootstrap over plants
        ww = jnp.broadcast_to(own, (T, n_tr)).reshape(-1)
        ww = ww / ww.mean()

        def cost(net, x, r, end, w):
            rr, lo = jax.vmap(lambda x: _outcome(net, m, x))(x)
            inside = 0.5 * ((r - rr[:, 0]) / m.r_std[0]) ** 2 * (1 - end)
            return jnp.mean(w * (inside + jax.nn.softplus(lo) - end * lo))

        def loss(net, k):
            k1, k2 = jax.random.split(k)
            i = jax.random.randint(k1, (cfg.model_batch,), 0, r.size)
            j = ends[jax.random.randint(k2, (cfg.model_batch // 8,), 0, 1 << 30) % jnp.maximum(tot[1], 1).astype(jnp.int32)]
            last = 0.5 * ((r[j] - jax.vmap(lambda x: _outcome(net, m, x)[0][1])(x[j])) / m.r_std[1]) ** 2
            return cost(net, x[i], r[i], end[i], ww[i]) + jnp.where(some, 0.1 * jnp.mean(ww[j] * last), 0.0)

        return _descend(net, loss, lambda net: cost(net, xt, rt, et, jnp.ones_like(rt)), cfg, k_loop)

    return m._replace(nets=jax.vmap(member)(jax.random.split(key, cfg.members)))


def check_outcome(data: Data, m: Outcome) -> dict:
    """On the held-out episodes. ``r2``: share of the variance of the reward inside episodes that the readings explain.
    ``ends``: early ends counted, early ends expected by the model, log likelihood gained over a constant rate."""
    n = data.out.shape[1]
    x, out = (a[:, n - max(1, n // 5):] for a in (data.w, data.out))
    r, end = out[..., 0], out[..., 1]
    rr, lo = jax.vmap(jax.vmap(lambda x: jax.tree.map(lambda a: a.mean(0), jax.vmap(lambda net: _outcome(net, m, x))(m.nets))))(x)
    ins = 1 - end
    mu = (ins * r).sum() / ins.sum()
    ll = lambda lo: (end * lo - jax.nn.softplus(lo)).sum()
    return {"r2": 1 - (ins * (r - rr[..., 0]) ** 2).sum() / jnp.maximum((ins * (r - mu) ** 2).sum(), 1e-12),
            "ends": jnp.stack([end.sum(), jax.nn.sigmoid(lo).sum(), ll(lo) - ll(jnp.full_like(lo, m.odds))])}


def _predict(net, m: Model, x, e):
    """-> (mean change of e, its standard deviation, mean reward difference)"""
    k = m.e_std.shape[0]
    h = _mlp(net, jnp.concatenate([jnp.clip((x - m.x_mean) / m.x_std, -10, 10), e / m.e_std]))
    log_sd = -4.0 + 5.0 * jax.nn.sigmoid(h[k:2 * k])          # between exp(-4) and e times the spread in the data
    return h[:k] * m.de_std, jnp.exp(log_sd) * m.de_std, h[2 * k] * m.r_std


def _descend(net, loss, judge, cfg: Config, key, parts: int = 40):
    """Adam on ``loss(net, key)``. Of the networks after each of ``parts`` equal stretches the one with the lowest
    ``judge(net)`` is returned: thousands of passes over a few episodes would otherwise be learned by heart."""
    parts = max(1, min(parts, cfg.model_updates))
    per, rest = divmod(cfg.model_updates, parts)             # the ``rest`` comes first, so that exactly ``model_updates`` steps are taken

    def upd(c, inp):
        net, opt = c
        t, k = inp
        net, opt, _ = adam_update(net, jax.grad(loss)(net, k), opt, cfg.model_lr * (1.0 - t / cfg.model_updates), eps=1e-8, max_grad_norm=1.0)
        return (net, opt), None

    def part(c, inp):
        net, opt, best, low = c
        i, k = inp
        (net, opt), _ = jax.lax.scan(upd, (net, opt), (rest + i * per + jnp.arange(per), jax.random.split(k, per)))
        v = judge(net)
        return (net, opt, _tree_where(v < low, net, best), jnp.fmin(low, v)), v

    first, opt, start = judge(net), adam_init(net), net
    if rest:
        (net, opt), _ = jax.lax.scan(upd, (net, opt), (jnp.arange(rest), jax.random.split(jax.random.fold_in(key, parts), rest)))
    (_, _, best, _), _ = jax.lax.scan(part, (net, opt, start, first), (jnp.arange(parts), jax.random.split(key, parts)))
    return best


def _thin(w, cap: int = 4096):
    """Up to ``cap`` evenly spaced rows for ``judge``."""
    return jnp.linspace(0, w - 1, min(w, cap)).astype(jnp.int32)


def fit(data: Data, cfg: Config, key) -> Model:
    k0, k1 = jax.random.split(key)
    T, n, D, dx = data.x.shape
    n_tr = n - max(1, n // 5)                                    # the last fifth of the plants is held out
    pairs = data._replace(w=None, out=None)
    tr = jax.tree.map(lambda a: a[:, :n_tr].reshape((T * n_tr * D,) + a.shape[3:]), pairs)
    te = jax.tree.map(lambda a: a[:, n_tr:].reshape((T * (n - n_tr) * D,) + a.shape[3:]), pairs)
    te = jax.tree.map(lambda a: a[_thin(te.ok.size)], te)
    w = tr.ok.astype(jnp.float32)
    tot = jnp.maximum(w.sum(), 1.0)
    mean = lambda a: jnp.tensordot(w, a, 1) / tot
    std = lambda a: jnp.sqrt(mean((a - mean(a)) ** 2) + 1e-12)
    rms = lambda a: jnp.sqrt(mean(a**2) + 1e-12)
    wr = tr.ok_r.astype(jnp.float32)
    r_std = jnp.sqrt((wr * tr.r**2).sum() / jnp.maximum(wr.sum(), 1.0) + 1e-12)
    k = tr.e0.shape[-1]
    big = jnp.max(jnp.where(tr.ok[:, None], jnp.maximum(jnp.abs(tr.e0), jnp.abs(tr.e1)), 0.0), 0)
    p_first = w * tr.first
    starts = jax.random.choice(k0, w.size, (512,), p=p_first / p_first.sum())
    m = Model(None, mean(tr.x), jnp.maximum(std(tr.x), 1e-6), rms(tr.e0), rms(tr.e1 - tr.e0), r_std, 1.5 * big, tr.e0[starts])

    def member(key):
        k_net, k_boot, k_loop = jax.random.split(key, 3)
        net = _mlp_init(k_net, (dx + k, cfg.model_hidden, cfg.model_hidden, 2 * k + 1), 0.01)
        own = jax.random.poisson(k_boot, 1.0, (n_tr,)).astype(jnp.float32) + 1e-3          # bootstrap over plants
        ww = w * jnp.broadcast_to(own[None, :, None], (T, n_tr, D)).reshape(-1)
        ww = ww / jnp.mean(ww)

        def cost(net, d, weight):
            def one(x, e0, e1, r, ok_r, weight):
                mu, sd, rr = _predict(net, m, x, e0)
                nll = 0.5 * ((e1 - e0 - mu) / sd) ** 2 + jnp.log(sd / m.de_std)
                return weight * (nll.sum() + 0.5 * ok_r * ((r - rr) / m.r_std) ** 2)
            return jnp.mean(jax.vmap(one)(d.x, d.e0, d.e1, d.r, d.ok_r.astype(jnp.float32), weight))

        def loss(net, k):
            i = jax.random.randint(k, (cfg.model_batch,), 0, ww.size)
            return cost(net, jax.tree.map(lambda a: a[i], tr), ww[i])

        return _descend(net, loss, lambda net: cost(net, te, te.ok.astype(jnp.float32)), cfg, k_loop)

    nets = jax.vmap(member)(jax.random.split(k1, cfg.members))
    return m._replace(nets=nets)


def check(data: Data, m: Model) -> dict:
    """Root mean square errors on the held-out episodes, per reading. ``step``: the reading after the next step,
    given the present one. ``episode``: every reading of the episode from its first one. ``spread_ratio``: spread of the
    simulated offsets divided by that of the measured ones at the same times (1 is right).

    The errors, and with them the gate, are those of the mean prediction of the ensemble from the measured first offset. Training draws a
    start and a member at random instead. Judging that simulator by its error would refuse a right correction: two independent draws
    from the same distribution of offsets differ by sqrt(2) of its spread, the uncorrected twin only by the spread itself. ``spread_ratio``
    is the number that describes it."""
    n = data.x.shape[1]
    te = jax.tree.map(lambda a: a[:, n - max(1, n // 5):], data)
    w = te.ok.astype(jnp.float32)[..., None]
    rmse = lambda err: jnp.sqrt((w * err**2).sum((0, 1, 2)) / jnp.maximum(w.sum(), 1.0))
    avg = lambda x, e: jax.tree.map(lambda a: a.mean(0), jax.vmap(lambda net: _predict(net, m, x, e))(m.nets))
    over = lambda f: jax.vmap(jax.vmap(jax.vmap(f)))
    mu, _, rr = over(avg)(te.x, te.e0)

    def roll(x, e0, first, key, noise):
        def f(c, inp):
            e, j = c
            x, e0, first, k = inp
            k1, k2 = jax.random.split(k)
            e = jnp.where(first, e0, e)                       # an episode starts at its measured offset
            j = jnp.where(first, jax.random.randint(k1, (), 0, jax.tree.leaves(m.nets)[0].shape[0]), j)
            net = jax.tree.map(lambda a: a[j], m.nets)
            mu, sd, _ = _predict(net, m, x, e) if noise else avg(x, e)
            e = jnp.clip(e + mu + (sd * jax.random.normal(k2, mu.shape) if noise else 0.0), -m.e_max, m.e_max)
            return (e, j), e
        return jax.lax.scan(f, (e0[0], jnp.int32(0)), (x, e0, first, jax.random.split(key, x.shape[0])))[1]

    lanes = lambda a: jnp.moveaxis(a, 0, 2)                   # [plants, pairings, time, ...]
    keys = jax.random.split(jax.random.PRNGKey(0), te.x.shape[1] * te.x.shape[2]).reshape(te.x.shape[1:3] + (2,))
    run = lambda noise: jnp.moveaxis(jax.vmap(jax.vmap(lambda x, e, f, k: roll(x, e, f, k, noise)))(lanes(te.x), lanes(te.e0), lanes(te.first), keys), 2, 0)
    e_mean, e_sim = run(False), run(True)
    wr = te.ok_r.astype(jnp.float32)
    r_err = lambda err: jnp.sqrt((wr * err**2).sum() / jnp.maximum(wr.sum(), 1.0))
    return {"step": {"twin": rmse(te.e1 - te.e0), "corrected": rmse(te.e1 - te.e0 - mu)},
            "episode": {"twin": rmse(te.e1), "corrected": rmse(te.e1 - e_mean)},
            "reward_step": {"twin": r_err(te.r), "corrected": r_err(te.r - rr)},
            "spread_ratio": rmse(e_sim) / jnp.maximum(rmse(te.e1), 1e-12),
            "held_out_steps": te.ok[..., 0].sum(), "held_out_episodes": (te.first[..., 0] & te.ok[..., 0]).sum()}


# ---- 3. the corrected twin -------------------------------------------------------------------------------
class CorrectedState(NamedTuple):
    inner: Any
    raw: jax.Array          # flat twin readings
    e: jax.Array
    member: jax.Array
    obs: jax.Array          # flat readings as the policy sees them
    t: jax.Array


class CorrectedTwin(Wrapper):
    """The randomised twin (``ppo_dr.randomised_twin``) whose readings carry a simulated offset."""

    def __init__(self, pair, model: Model, cfg: Config):
        super().__init__(randomised_twin(pair))
        self.m, self.rd, self.fix_reward = model, _readings(pair, cfg.fix), bool(cfg.fix_reward)
        self.flat = ObsFlattener(pair.twin.observation_space(pair.twin.default_params()))
        self.act_dim = pair.plant.act_dim
        self.members, self.outcomes, self.horizon = int(cfg.members), cfg.outcomes, int(pair.episode_steps)
        self.deadline = pair.name.startswith(DEADLINE)
        self.on = (model.use if cfg.gate else 1.0) if cfg.correction else 0.0

    def observation_space(self, params=None):
        return self.env.observation_space(())

    def action_space(self, params=None):
        return self.env.action_space(())

    def reset(self, key, params=None):
        k_env, k_m, k_e = jax.random.split(key, 3)
        s, o = self.env.reset(k_env, params)
        e = self.m.e_start[jax.random.randint(k_e, (), 0, self.m.e_start.shape[0])] * self.on
        seen = self.rd.put(o, self.rd.get(o) + e)
        return CorrectedState(s, self.flat(o), e, jax.random.randint(k_m, (), 0, self.members), self.flat(seen), jnp.int32(0)), seen

    def step(self, state, action, key, params=None):
        k_env, k_e = jax.random.split(key)
        s, o, r, d, info = self.env.step(state.inner, action, k_env, params)
        raw = self.flat(o)
        net = jax.tree.map(lambda a: a[state.member], self.m.nets)
        mu, sd, rr = _predict(net, self.m, jnp.concatenate([state.raw, raw, action]), state.e)
        e = jnp.clip(state.e + mu + sd * jax.random.normal(k_e, mu.shape), -self.m.e_max, self.m.e_max) * self.on
        seen, t = self.rd.put(o, self.rd.get(o) + e), state.t + 1
        if self.outcomes == "readings":
            # reward and end follow from what the policy sees, not from the twin's own state
            q = self.m.outcome
            own = jax.tree.map(lambda a: a[state.member], q.nets)
            rs, lo = _outcome(own, q, jnp.concatenate([state.obs, self.flat(seen), action]))
            end = jax.random.uniform(jax.random.fold_in(k_e, 1)) < jax.nn.sigmoid(lo)
            end = end | (self.deadline & (t >= self.horizon))        # whatever the learned odds say
            rs = jnp.clip(rs, q.r_low, q.r_high)
            d_own, on = end | (t >= self.horizon), self.on > 0
            info = {**info, "truncated": jnp.where(on, d_own & ~end, info["truncated"])}
            r, d = jnp.where(on, jnp.where(end, rs[1], rs[0]), r), jnp.where(on, d_own, d)
        elif self.fix_reward:
            r = r + rr * self.on
        return CorrectedState(s, raw, e, state.member, self.flat(seen), t), seen, r.astype(jnp.float32), d, info


def _arena(pair, model: Model, cfg: Config):
    """What PPO sees: the corrected twin, with the rule inside if the policy only corrects it."""
    env = CorrectedTwin(pair, model, cfg)
    return residual.ResidualEnv(pair._replace(plant=env), residual.Config(scale=cfg.on_rule)) if cfg.on_rule > 0 else view(env, cfg)


def make_act(pair, cfg: Config, deterministic: bool = True):
    """As ``ppo_recurrent.make_act``; with ``on_rule`` the memory of the rule is carried along."""
    if not cfg.on_rule > 0:
        return ppo_act(pair, cfg, deterministic)
    return residual.ppo_on_rule_act(pair, cfg, cfg.on_rule, deterministic)


@full_precision
def train_seeds(pair, cfg: Config, keys, budget: int, overrides=None):
    """One run per key, each with its own data, correction and policy. ``budget``: plant steps, all of them data.
    ``overrides[i]`` may change the ``TRACED`` fields of run i. -> (policies with a leading run axis, usage)"""
    if pair.twin is None:
        raise ValueError(f"{pair.name} has no twin")
    if cfg.outcomes not in ("twin", "readings"):
        raise ValueError(f"outcomes must be 'twin' or 'readings', got {cfg.outcomes!r}")
    cfg = _fit(cfg, pair, cfg.twin_steps)
    ks = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
    n, T = _shape(int(budget))

    def learn_model(k):
        data = collect(pair, cfg, k[0], int(budget))
        m = fit(data, cfg, k[1])
        report = check(data, m)
        ratio = report["episode"]["corrected"] / jnp.maximum(report["episode"]["twin"], 1e-12)
        moving = report["episode"]["twin"] > 1e-9            # readings that differ at all
        report["use"] = 1.0 * (jnp.exp(jnp.sum(moving * jnp.log(ratio + 1e-12)) / jnp.maximum(moving.sum(), 1)) < 1.0)
        m = m._replace(use=report["use"])
        if cfg.outcomes == "readings":
            # not 1: that is the second key of ``split(k[1])`` in ``fit``, and both models would draw the same bootstrap samples
            m = m._replace(outcome=fit_outcome(data, cfg, jax.random.fold_in(k[1], 2)))
            report["outcome"] = check_outcome(data, m.outcome)
        return m, report, data.ok[..., 0].size

    models, checks, _ = jax.block_until_ready(jax.jit(jax.vmap(learn_model))(ks))
    checks = jax.device_get(checks)
    first = jax.tree.map(lambda a: a[0], models)
    prog = make_ppo(_arena(pair, first, cfg), (), cfg)

    def one(key, hyper, model):
        c = dataclasses.replace(cfg, **hyper)
        with jax.ensure_compile_time_eval():
            train = make_ppo(_arena(pair, model, c), (), c).train
        return train((), key)

    params, m = jax.block_until_ready(jax.jit(jax.vmap(one))(ks[:, 2], stack_overrides(cfg, TRACED, overrides, len(keys)), models))
    skipped = np.asarray(m.skipped_fraction).mean(-1)            # refused as in ``ppo_recurrent.ppo_seeds``
    if (skipped > cfg.max_nonfinite_fraction).any():
        raise FloatingPointError(f"PPO: non-finite gradients, share of skipped updates per run {skipped.round(4).tolist()}")
    names = _readings(pair, cfg.fix).names
    report = [{"readings": names, **jax.tree.map(lambda a: np.asarray(a[i]).tolist(), checks)} for i in range(len(keys))]
    twin = prog.num_updates * prog.steps_per_update
    curves = {"train_steps": [n * T] * prog.num_updates, "mean_return": m.mean_return, "entropy": m.entropy, "approx_kl": m.approx_kl}
    return params, {"real_steps": n * T, "twin_steps": twin + n * T * int(cfg.pairings), "num_checkpoints": 1,
                    "checkpoint_real_steps": [n * T], "config": cfg, "curves": curves, "model_check": report}

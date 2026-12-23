# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Learning algorithms known to the leaderboard: defaults, tuning candidates, training entry.

A learner is ``train(pair, configs, steps, seeds) -> [Trained]``, one result per run. ``configs[i]``
are the hyperparameters of run i; each run may take at most ``steps`` plant steps (twin steps, if
``uses_plant`` is False). Runs that share their static settings are trained in one ``vmap``. The
policies act in ``[-1, 1]^d`` on ``pair.plant``.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib
import inspect
from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core.env import tree_where
from physical_gym.core.rollout import Policy
from physical_gym.core.wrappers import History
from physical_gym.mbrl.common import check_nonfinite
from ..mbrl.multi import run_many
from physical_gym.mbrl.scenarios import smooth_costs
from ..mbrl.train import load_algo
from ..train.history import stack_policy
from ..train.ppo import PPOConfig, make_ppo
from ..train.sac import TRACED, SACConfig, train_sac
from physical_gym.train.spaces_util import ObsFlattener
from .episodes import LoggedVecPlant, training_curves, twin_returns
from physical_gym.leaderboard.protocol import PROTOCOL


@dataclass
class Trained:
    policy: Any                  # physical_gym.core.Policy
    policy_params: Any
    plant_steps: int
    curve: dict                  # {"step": [...], "return": [...], "episodes": [...]}, whole episodes only
    twin_steps: int = 0
    model_steps: int = 0         # imagined in a learned model
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Learner:
    name: str
    tier: str                    # T0 no model, T1 learned model, T2 mechanistic twin, T3 twin + residual
    label: str
    reference: str
    defaults: dict               # as run
    deviations: list             # what differs from the reference, in words
    candidates: list             # overrides; candidates[0] == {}
    train: Callable
    uses_plant: bool = True
    plans: bool = False                      # searches at every step: seeds are evaluated one after the other
    twin_steps: int = 0                      # length of a training run of a learner that never sees the plant, set by the protocol
    obs: tuple = ("sensors", "belief")       # planners with an estimator inside read the sensors only
    raw: bool = False                        # reads the environment's own observation and returns its own action, like a baseline
    view: Callable | None = None             # task -> task as this method sees it; for references that need the true state
    refuse: Callable | None = None           # (pair, setting, steps) -> why it cannot be trained, or None; a search records it and goes on

def resolve(config: dict, gamma: dict) -> dict:
    """Replace the words "task" and "alternative" by the discounts of the task."""
    words = {"task": gamma["default"], "alternative": gamma["alternative"]}
    return {k: words.get(v, v) if k == "gamma" else v for k, v in config.items()}


def grouped(configs, traced):
    """Yield ``(static settings, run indices, {name: [run] array of traced settings})``."""
    groups: dict = {}
    for i, c in enumerate(configs):
        key = tuple(sorted((k, v) for k, v in c.items() if k not in traced)), tuple(k for k in traced if k in c)
        groups.setdefault(key, []).append(i)
    for (static, given), idx in groups.items():          # a traced setting that is not given keeps its default
        yield dict(static), idx, {k: jnp.asarray([configs[i][k] for i in idx], jnp.float32) for k in given}


def _keys(seeds, idx):
    return jnp.stack([jax.random.PRNGKey(int(seeds[i])) for i in idx])


def skipped_updates(share: float, allowed: float) -> dict:
    """For ``Trained.extra``: the share of updates dropped because of a non-finite gradient. Above ``allowed`` the run counts as failed: the search
    rejects its setting and a final run stops (``finite_gradients`` below one)."""
    return {"skipped_updates": float(share), **({"finite_gradients": 1.0 - float(share)} if share > allowed else {})}


def _with_history(plant, k):
    example = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype),
                           jax.eval_shape(lambda key: plant.reset(key)[1], jax.random.PRNGKey(0)))
    return (History(plant, k) if k > 1 else plant), lambda policy: stack_policy(policy, k, example)


def _curve(steps, returns, episodes) -> dict:
    keep = np.asarray(episodes) > 0
    return {"step": np.asarray(steps)[keep].tolist(), "return": np.asarray(returns, float)[keep].tolist(),
            "episodes": np.asarray(episodes, float)[keep].tolist()}


# ---- PPO ------------------------------------------------------------------------------------
PPO_TRACED = ("lr", "gamma", "gae_lambda", "ent_coef", "clip_eps")


def _train_ppo(pair, configs, steps, seeds):
    out: list = [None] * len(seeds)
    for c, idx, hyper in grouped(configs, PPO_TRACED):
        k, mb, rollout = int(c.pop("history")), int(c.pop("minibatch_size")), int(c.pop("rollout"))
        env, finish = _with_history(pair.plant, k)
        if steps < 10 * rollout:                      # small budgets: still make about ten updates
            rollout = min(steps, max(16 * c["num_envs"], steps // 10))
        num_steps = rollout // c["num_envs"]
        cfg = PPOConfig(total_timesteps=int(steps), num_steps=num_steps,
                        num_minibatches=max(1, num_steps * c["num_envs"] // mb), **c)
        prog = make_ppo(env, (), cfg)

        def one(key, h):
            with jax.ensure_compile_time_eval():      # keep the space bounds concrete
                train = make_ppo(env, (), dataclasses.replace(cfg, **h)).train
            return train((), key)

        params, m = jax.device_get(jax.jit(jax.vmap(one))(_keys(seeds, idx), hyper))
        policy = finish(prog.agent.make_policy(deterministic=True))
        x = np.arange(1, prog.num_updates + 1) * prog.steps_per_update
        skipped = np.asarray(m.skipped_fraction, float).mean(-1)
        for j, i in enumerate(idx):
            out[i] = Trained(policy, jax.tree.map(lambda a: a[j], params), prog.num_updates * prog.steps_per_update,
                             _curve(x, m.mean_return[j], m.completed_episodes[j]), extra=skipped_updates(skipped[j], cfg.max_nonfinite_fraction))
    return out


PPO = Learner(
    "ppo", "T0", "PPO", "arXiv:1707.06347, Table 3 and Section 6.1",
    dict(rollout=2048, num_envs=8, num_epochs=10, minibatch_size=64, lr=3e-4, gamma="task", gae_lambda=0.95, clip_eps=0.2,
         ent_coef=0.0, hidden_dim=64, anneal_lr=False, vf_clip_eps=1e9, center_neg_reward=False, norm_obs=True,
         norm_reward=True, max_grad_norm=0.5, history=1),
    ["the 2048-step rollout is collected by 8 parallel plants; it is shortened when the budget is below 20480 steps",
     "observations are normalised; rewards are divided by the running standard deviation of the return",
     "gradient norm clipped at 0.5", "actions are squashed by tanh to the bounds", "scored with the mean action"],
    [{}, {"lr": 1e-3}, {"lr": 1e-4}, {"ent_coef": 0.01}, {"gamma": "alternative"}, {"history": 4}, {"gae_lambda": 0.9},
     {"lr": 1e-3, "history": 4}],
    _train_ppo)


# ---- SAC ------------------------------------------------------------------------------------
def _train_sac(pair, configs, steps, seeds):
    out: list = [None] * len(seeds)
    traced = [n for n in TRACED if all(n in c for c in configs)]          # init_log_std is not among the defaults
    for c, idx, _ in grouped(configs, traced):
        k = int(c.pop("history"))
        env, finish = _with_history(pair.plant, k)
        policy, pp, log = train_sac(env, (), SACConfig(total_steps=int(steps), **c), [seeds[i] for i in idx],
                                    [{n: configs[i][n] for n in traced} for i in idx])
        policy, pp = finish(policy), jax.device_get(pp)
        for j, i in enumerate(idx):
            e = log["episodes"][j]
            out[i] = Trained(policy, jax.tree.map(lambda x: x[j], pp), log["env_steps"],
                             _curve(e["env_step"], e["return"], np.ones(len(e["return"]))),
                             extra={"warmup_steps": log["start_steps"], "final_alpha": float(log["alpha"][j, -1])})
    return out


SAC = Learner(
    "sac", "T0", "SAC", "arXiv:1812.05905, Table 1",
    dict(num_envs=1, grad_steps=1, batch_size=256, buffer_size=1_000_000, hidden=256, lr=3e-4, gamma="task", tau=0.005,
         init_alpha=1.0, learn_alpha=True, target_entropy_per_dim=-1.0, norm_obs=True, norm_reward=True, noise_corr=0.0, n_step=1, history=1),
    ["observations are normalised; rewards are divided by their running root mean square",
     "the first min(1000, a tenth of the run) actions are uniform random"],
    [{}, {"lr": 1e-3}, {"lr": 1e-4}, {"init_alpha": 0.1}, {"gamma": "alternative"}, {"history": 4}, {"tau": 0.01},
     {"lr": 1e-3, "history": 4}],
    _train_sac)


# ---- algorithms with the common signature of ``mbrl.train`` --------------------------------------
def policy_of(pair, act_fn, init_carry, params, flat_obs=True) -> Policy:
    """``make_act`` of ``mbrl.train`` (one environment, maybe with memory) as a batched Policy.
    ``params`` only give the shape of a memory that depends on them."""
    flat = ObsFlattener(pair.plant.observation_space()) if flat_obs else (lambda o: o)
    split = lambda key, first: jax.random.split(key, first.shape[0])
    if init_carry is None:
        return Policy(lambda pp, c, obs, first, key: (jax.vmap(lambda o, k: act_fn(pp, o, k))(flat(obs), split(key, first)), c),
                      lambda n: ())
    start = init_carry if callable(init_carry) else (lambda pp: init_carry)
    shape = jax.eval_shape(start, params)

    def apply(pp, c, obs, first, key):
        fresh = jax.tree.map(lambda x: jnp.broadcast_to(x, first.shape + jnp.shape(x)), start(pp))
        return jax.vmap(lambda c, o, f, k: act_fn(pp, c, o, f, k))(tree_where(first, fresh, c), flat(obs), first, split(key, first))

    return Policy(apply, lambda n: jax.tree.map(lambda x: jnp.zeros((n,) + x.shape, x.dtype), shape))


def _mbpo(mod, spec):
    def fit(pair, cfg, keys, steps, real, hyper):
        pl = mod.plan(cfg, steps)
        params, _, metrics, ps, model_steps = run_many(mod.make_train, pair, cfg, keys, steps, real, hyper)
        done, skipped, bad = (np.asarray(metrics[k]) for k in ("policy_updates", "policy_updates_skipped", "model_updates_skipped"))
        seen = [{"nonfinite_updates": check_nonfinite("MBPO policy and value gradients", skipped[j].sum(), done[j].sum(), cfg.max_nonfinite_fraction),
                 "nonfinite_model_updates": mod.check_model_fit(cfg, pl, bad[j])}
                for j in range(len(keys))]
        return params, ps, {"real_steps": _counted(ps, pl), "model_steps_by_seed": np.asarray(model_steps), "plan": pl, "seen": seen}
    return fit


def _pets(mod, spec):
    def fit(pair, cfg, keys, steps, real, hyper):
        pl = mod.make_train(pair, cfg, steps, real)[1]
        params, _, _, ps = run_many(mod.make_train, pair, cfg, keys, steps, real, hyper)
        return params, ps, {"real_steps": _counted(ps, pl), "model_steps": pl["model_steps"], "plan": pl}
    return fit


TDMPC_TRACED = ("lr", "entropy_coef", "temperature", "gamma", "min_std", "max_std")


def _train_tdmpc(pair, configs, steps, seeds):
    """Runs that share the program are trained in one ``vmap``. Held decisions skip the search in the evaluation."""
    from ..mbrl.tdmpc import Config, Hyper, _usage, act_fn, init_carry, make_train, report
    out: list = [None] * len(seeds)
    for c, idx, h in grouped(configs, TDMPC_TRACED):
        cfg = Config(num_checkpoints=1, **c)
        run, pl = make_train(pair, cfg, int(steps), LoggedVecPlant(pair.plant, cfg.num_envs, int(steps)))
        hyper = Hyper(*(h[k] for k in TDMPC_TRACED))
        params, _, metrics, plant = jax.jit(jax.vmap(run))(_keys(seeds, idx), hyper)
        seen = report(metrics)
        used = _usage(cfg, pl, plant, int(np.unique(plant.real_steps).item()))
        curves, params = training_curves(plant), jax.device_get(params)
        policy = _skip_held(policy_of(pair, act_fn, init_carry, jax.tree.map(lambda x: x[0], params)))
        for j, i in enumerate(idx):
            out[i] = Trained(policy, jax.tree.map(lambda x: x[j], params), used["real_steps"], curves[j], 0,
                             used["model_steps"], {"plan": pl, **{k: float(v[j]) for k, v in seen.items()}})
    return out


def _skip_held(policy: Policy) -> Policy:
    """Search only on steps where at least one episode needs a new decision (``carry.left`` steps are still held)."""
    def apply(pp, c, obs, first, key):
        return jax.lax.cond(jnp.any(first | (c.left <= 0)), lambda: policy.apply(pp, c, obs, first, key),
                            lambda: (c.act, c._replace(left=c.left - 1, age=c.age + 1)))
    return Policy(apply, policy.init_carry)


def _dreamer(mod, spec):
    def fit(pair, cfg, keys, steps, real, hyper):
        pl = mod.plan(cfg, steps)
        params, _, _, ps = run_many(lambda *a: mod.make_program(*a)[::-1], pair, cfg, keys, steps, real, hyper)
        model_steps = pl["gradient_steps"] * cfg.batch_size * (cfg.imag_last or cfg.batch_length) * cfg.imag_length
        return params, ps, {"real_steps": _counted(ps, pl), "model_steps": model_steps, "plan": pl}
    return fit


def _counted(plant_state, plan) -> int:
    counted = np.unique(np.asarray(plant_state.real_steps))
    if counted.tolist() != [plan["real_steps"]]:
        raise RuntimeError(f"plant-step ledger mismatch: counted {counted}, planned {plan['real_steps']}")
    return int(counted[0])


def from_registry(algo: str, fit, num_envs=lambda mod, cfg, steps: cfg.num_envs, fixed: dict | None = None, traced: tuple = ()):
    """Training entry for an algorithm of ``mbrl.train``. Runs that differ only in the seed and in the settings
    ``traced`` share one ``vmap``. The tuning score comes from the completed training episodes."""
    def train(pair, configs, steps, seeds):
        spec, Config, make_act = load_algo(algo)
        mod = importlib.import_module(spec.module)
        names = {f.name for f in dataclasses.fields(Config)}
        out: list = [None] * len(seeds)
        for c, idx, hyper in grouped(configs, traced):
            p = pair._replace(gamma=c.pop("gamma")) if "gamma" in c else pair
            c = {**c, **(fixed or {}), **({"num_checkpoints": 1} if "num_checkpoints" in names else {}),
                 **({"discount": p.gamma} if "discount" in names else {})}
            cfg = Config(**c)
            real = LoggedVecPlant(p.plant, num_envs(mod, cfg, int(steps)), int(steps))
            params, plant, used = fit(mod, spec)(p, cfg, _keys(seeds, idx), int(steps), real, hyper)
            curves, params = training_curves(plant), jax.device_get(params)
            for j, i in enumerate(idx):
                one = jax.tree.map(lambda x: x[j], params)
                policy = policy_of(p, *make_act(p, used.get("config", cfg)), one, spec.flat_obs)
                model_steps = used["model_steps_by_seed"][j] if "model_steps_by_seed" in used else used.get("model_steps", 0)
                out[i] = Trained(policy, one, int(used["real_steps"]), curves[j], 0, int(model_steps),
                                 {"plan": used.get("plan", {}), **(used["seen"][j] if "seen" in used else {})})
        return out
    return train


def scored_twin(env):
    """The twin without the changes of the training reward: neither those of ``runs.shaping`` and ``runs.limits`` nor the smoothed costs
    that give gradients (``smooth_costs``). Scores use the reward of the environment."""
    while type(env).__module__ in ("reproduce.exam.runs.shaping", "reproduce.exam.runs.limits"):
        env = env.env
    return smooth_costs(env, False)


def scored_in_twin(pair, policy, params, trained_steps: int, runs: int, block: int | None = None) -> list[Trained]:
    pair = pair._replace(twin=scored_twin(pair.twin))
    ret, cost = twin_returns(pair, policy, params, runs, block)
    params = jax.device_get(params)
    return [Trained(policy, jax.tree.map(lambda x: x[j], params), 0,
                    {"step": [trained_steps], "return": [float(ret[j])], "episodes": [PROTOCOL["twin_score_episodes"]]},
                    twin_steps=trained_steps + cost) for j in range(runs)]


# ---- SHAC (trained in the twin, takes no plant step) -------------------------------------------
SHAC_TRACED = ("actor_lr", "critic_lr", "gamma")


def shac_refusal(pair, config: dict, steps: int) -> str | None:
    """See ``mbrl.shac.refusal``. ``steps``: twin steps including those of the episodes that are scored."""
    from ..mbrl.shac import SHACConfig, refusal
    steps = int(steps) - PROTOCOL["twin_score_episodes"] * int(pair.episode_steps)
    names = {f.name for f in dataclasses.fields(SHACConfig)}
    settings = {k: v for k, v in config.items() if k in names}
    return refusal(SHACConfig(**{"num_checkpoints": 1, **settings, "twin_steps": steps}))


def _train_shac(pair, configs, steps, seeds):
    from ..mbrl.shac import SHACConfig, make_act, train_shac
    from ..mbrl.shac import resolve as shac_schedule
    out: list = [None] * len(seeds)
    pair = pair._replace(twin=smooth_costs(pair.twin, True))
    space, twin = pair.twin.observation_space(pair.twin.default_params()), copy.copy(pair.twin)
    twin.observation_space = lambda params=None: space       # concrete bounds, also inside vmap
    pair = pair._replace(twin=twin)
    steps = int(steps) - PROTOCOL["twin_score_episodes"] * int(pair.episode_steps)
    for c, idx, hyper in grouped(configs, SHAC_TRACED):
        base = shac_schedule(SHACConfig(twin_steps=steps, num_checkpoints=1, **c))

        def one(key, h):
            h = dict(h)
            p = pair._replace(gamma=h.pop("gamma"))
            return train_shac(p, dataclasses.replace(base, **h), key)[::2]

        params, m = jax.jit(jax.vmap(one))(_keys(seeds, idx), hyper)
        policy = policy_of(pair, *make_act(pair, base), params)
        done = scored_in_twin(pair, policy, params, base.iterations * base.num_envs * base.horizon, len(idx))
        for j, i in enumerate(idx):
            out[i] = done[j]
            out[i].extra["finite_gradients"] = float(np.mean(np.asarray(m["grad_finite"][j])))
    return out


SHAC = Learner(
    "shac", "T2", "SHAC in the twin", "arXiv:2204.07137; settings in mbrl/shac.py",
    dict(num_envs=64, horizon=32, actor_lr=2e-3, critic_lr=5e-4, gamma="task", lam=0.95, target_alpha=0.995, init_log_std=-1.0),
    ["trained in the twin only and transferred without any plant step; differences to the paper are listed in mbrl/shac.py"],
    [{}, {"actor_lr": 5e-3}, {"actor_lr": 5e-4}, {"critic_lr": 2e-3}, {"gamma": "alternative"}, {"horizon": 16},
     {"init_log_std": -2.0}, {"num_envs": 256}],
    _train_shac, uses_plant=False, refuse=shac_refusal)


# ---- MBPO -----------------------------------------------------------------------------------
MBPO = Learner(
    "mbpo", "T1", "MBPO", "arXiv:1906.08253; settings in mbrl/mbpo.py",
    dict(lr=3e-4, gamma="task", init_alpha=1.0, updates_per_step=20, real_ratio=0.05, model_lr=1e-3, rollout_schedule=(1, 1, 0, 1)),
    ["epochs and random warm-up are shortened for small budgets; differences to the paper are listed in mbrl/mbpo.py"],
    [{}, {"lr": 1e-3}, {"lr": 1e-4}, {"init_alpha": 0.1}, {"gamma": "alternative"}, {"updates_per_step": 10}, {"real_ratio": 0.25},
     {"rollout_schedule": (1, 5, 2, 6)}],
    from_registry("mbpo", _mbpo, traced=("lr", "gamma", "init_alpha", "model_lr")))


# ---- other learned models -------------------------------------------------------------------------
PETS = Learner(
    "pets", "T1", "PETS", "arXiv:1805.12114; settings in mbrl/pets.py",
    dict(lr=1e-3, propagation="ts1", horizon=25, iterations=5, epochs=5),
    ["the reward is learned; differences to the paper are listed in mbrl/pets.py", "plans are scored without discount, as in the paper"],
    [{}, {"lr": 3e-4}, {"propagation": "tsinf"}, {"horizon": 15}, {"horizon": 40}, {"epochs": 20}, {"iterations": 8},
     {"horizon": 15, "epochs": 20}],
    from_registry("pets", _pets, traced=("lr",)), plans=True)

TDMPC2 = Learner(
    "tdmpc2", "T1", "TD-MPC2", "arXiv:2310.16828, Table 8; settings in mbrl/tdmpc.py",
    dict(lr=3e-4, entropy_coef=1e-4, temperature=0.5, min_std=0.05, max_std=2.0, gamma="task", history=1, horizon=3),
    ["the discount is that of the task, not Eq. 7; other differences to the paper are listed in mbrl/tdmpc.py"],
    [{}, {"lr": 1e-3}, {"lr": 1e-4}, {"entropy_coef": 1e-3}, {"gamma": "alternative"}, {"history": 4}, {"horizon": 5},
     {"lr": 1e-3, "history": 4}],
    _train_tdmpc, plans=True)

DREAMER = Learner(
    "dreamer", "T1", "DreamerV3 (small)", "arXiv:2301.04104v2, Table 4; settings in mbrl/dreamer.py",
    dict(lr=3e-4, entropy=3e-4, gamma="task", train_ratio=256.0, imag_length=15),
    ["the smallest model size of the authors; differences to the paper are listed in mbrl/dreamer.py"],
    [{}, {"lr": 1e-3}, {"lr": 1e-4}, {"entropy": 3e-3}, {"gamma": "alternative"}, {"train_ratio": 512.0}, {"imag_length": 30},
     {"lr": 1e-3, "train_ratio": 512.0}],
    from_registry("dreamer", _dreamer, lambda mod, cfg, steps: mod.plan(cfg, steps)["num_envs"], traced=("lr", "entropy", "gamma", "ac_lr", "lr_end", "lam", "slow_rate")))


# ---- sampling planners in the twin: nothing to learn, eight settings to choose from ---------------------
def planner_steps(cfg) -> int:
    """Twin steps of one decision. The planner says how many sequences it scores: iCEM draws fewer in every round and adds the best ones of before."""
    from ..mbrl.planners import _planner_config, make_planner
    return make_planner(_planner_config(cfg), None, 1).samples_per_call * cfg.particles * (cfg.rollout or cfg.horizon * cfg.hold)


def sampling_policy(pair, cfg, seed):
    """Build a planner without running the tuning episodes."""
    from ..mbrl.planners import _make_loop, train as twin_parameters
    params = twin_parameters(pair, cfg, jax.random.PRNGKey(int(seed)), 0)[0]
    memory, act = _make_loop(pair, cfg)[:2]       # a batch at a time, so that held decisions skip the search
    policy = Policy(lambda pp, c, obs, first, key, act=act: act(pp, c, obs, first, key),
                    lambda n, memory=memory: jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), memory))
    return policy, params


def _planner(kind: str):
    def train(pair, configs, steps, seeds):
        from ..mbrl.planners import Config
        out = []
        for c, seed in zip(configs, seeds):
            cfg = Config(planner=kind, **c)
            policy, params = sampling_policy(pair, cfg, seed)
            out += scored_in_twin(pair, policy, jax.tree.map(lambda x: x[None], params), 0, 1, 1)
            out[-1].extra["twin_steps_per_decision"] = planner_steps(cfg)
        return out
    return train


_PLANNER_NOTES = ["plans in the twin from the state reconstructed by the environment's estimator",
                  "the twin steps in the table are those of the tuning episodes; the search inside each decision is not counted there"]
CEM = Learner(
    "cem", "T2", "iCEM planning in the twin", "arXiv:2008.06389; settings in mbrl/planners.py",
    dict(horizon=25, hold=1, samples=200, elites=20, iterations=5, noise_beta=2.0, particles=4, twin_params="nominal"), _PLANNER_NOTES,
    [{}, {"horizon": 10}, {"horizon": 50}, {"hold": 2}, {"hold": 4}, {"twin_params": "prior"}, {"particles": 8}, {"noise_beta": 1.0}],
    _planner("icem"), uses_plant=False, plans=True, obs=("sensors",))
MPPI = Learner(
    "mppi", "T2", "MPPI planning in the twin", "arXiv:1707.02342; settings in mbrl/planners.py",
    dict(horizon=25, hold=1, samples=200, iterations=5, temperature=1.0, particles=4, twin_params="nominal"), _PLANNER_NOTES,
    [{}, {"horizon": 10}, {"horizon": 50}, {"hold": 2}, {"hold": 4}, {"twin_params": "prior"}, {"temperature": 0.1}, {"temperature": 10.0}],
    _planner("mppi"), uses_plant=False, plans=True, obs=("sensors",))


def learners() -> dict[str, Learner]:
    """The general learners and planners."""
    from ..runs.learners import EXTRA
    return {x.name: x for x in (*EXTRA, PPO, SAC, PETS, MBPO, TDMPC2, DREAMER, CEM, MPPI, SHAC)}


VARIANTS = {"+limit": {}, "+potential": {"shaping": "potential"}, "+limit+potential": {"shaping": "potential"}}      # suffix -> settings
BEST_OF = dict.fromkeys(("adaptive-optics-v1", "adaptive-optics-modal14-v1"), (40, 72, 80))
"""The suffix ``+best_of_<n>`` identifies a separate choice from all n settings of a longer search."""
SECOND_LONG = {"rocket-landing-v1": {"ppo+falling_rate": "learning rate falling to 0", "ppo+falling_rate_2b": "learning rate falling to 0 over 2 billion steps",
                                     "ppo+all_seeds": "with the seeds that had not finished at first"}}      # more long runs of a method that already has one in its environment
AT_LENGTH = ("shac_20m", "ppo_dr_20m")      # the rows of these names have settings from shorter runs; <name>+searched_at_length has its own search at this length
VARIANT_LABEL = {"+limit": "violation limit", "+potential": "shaped reward", "+limit+potential": "violation limit and shaped reward"}


OWN_LEARNERS = {**dict.fromkeys(("adaptive-optics-v1", "adaptive-optics-modal14-v1"), "reproduce.exam.leaderboard.tuning.ao.task"),
                **dict.fromkeys(("loon-balloon-v2", "tokamak-v2"), "reproduce.exam.runs.planner_entry"),
                "battery-fastcharge-v1": "reproduce.exam.leaderboard.tuning.battery.controllers"}
"""These modules provide environment-specific learners and planners under the same row names."""
MORE_LEARNERS = {"tokamak-v2": "reproduce.exam.leaderboard.tuning.tokamak.tokrun"}
"""These modules add methods that use the general training options."""


def own_learners(env: str | None) -> dict[str, Learner]:
    if env not in OWN_LEARNERS:
        return {}
    make = importlib.import_module(OWN_LEARNERS[env]).learners
    return make(env) if inspect.signature(make).parameters else make()


def benchmark_learners(env: str | None = None) -> dict[str, Learner]:
    """The general and environment-specific learners, with held actions, corrections of the rule and two
    more settings of every learner that trains: ``price`` of a violation and ``shaping`` of the reward. A learner that trains in the
    twin only has a row for each length of training in the protocol.

    ``shaping`` and ``price`` change the reward seen in training, never the one that is scored. They are options of the search like any other. The
    setting that the search did not choose may be shown under a name with a suffix of ``VARIANTS``: listed apart, never ranked."""
    from ..runs.learners import all_learners
    out = all_learners()
    if env in MORE_LEARNERS:
        out = {**out, **importlib.import_module(MORE_LEARNERS[env]).more(out)}
    from ..runs.pinn import HAVE
    if env is not None and env not in HAVE:
        out = {n: x for n, x in out.items() if not n.endswith("_in_pinn")}
    beside = {n: x for n, x in out.items() if n.endswith(("_in_pinn", "_in_twin")) and not x.plans}
    out |= {n: dataclasses.replace(x, twin_steps=x.twin_steps or PROTOCOL["twin_budgets"][""]) for n, x in beside.items()}
    for ln in [x for x in out.values() if not x.uses_plant and not x.plans and x.name not in beside]:
        for suffix, steps in PROTOCOL["twin_budgets"].items():
            out[ln.name + suffix] = dataclasses.replace(ln, name=ln.name + suffix, label=f"{ln.label}, {steps // 1_000_000} million twin steps", twin_steps=steps)
    for ln in [_with_options(x) for x in out.values() if x.uses_plant or not x.plans]:       # not the planners that learn nothing
        out[ln.name] = ln
        out |= {ln.name + v: dataclasses.replace(ln, name=ln.name + v, label=f"{ln.label}, {VARIANT_LABEL[v]}", defaults={**ln.defaults, **c}, candidates=[{}])
                for v, c in VARIANTS.items()}
    out |= own_learners(env)
    out |= {n: dataclasses.replace(x := out[n.split("+")[0]], name=n, label=f"{x.label}, {what}") for n, what in SECOND_LONG.get(env, {}).items()}
    out |= {f"{n}+searched_at_length": dataclasses.replace(out[n], name=f"{n}+searched_at_length", label=f"{out[n].label}, settings searched at this length") for n in AT_LENGTH if n in out}
    return out | {f"{x.name}+best_of_{n}": dataclasses.replace(x, name=f"{x.name}+best_of_{n}", label=f"{x.label}, best of all {n} settings tried") for x in list(out.values()) if "+" not in x.name for n in BEST_OF.get(env, ())}


def _with_options(learner: Learner) -> Learner:
    def train(pair, configs, steps, seeds):
        shaped = importlib.import_module("reproduce.exam.runs.shaping").shaped
        priced = importlib.import_module("reproduce.exam.runs.limits").priced
        kind = [(float(c.get("price", 0.0)), c.get("shaping", "none")) for c in configs]
        out: list = [None] * len(seeds)
        for price, shaping in dict.fromkeys(kind):
            idx = [i for i, k in enumerate(kind) if k == (price, shaping)]
            ln = {"none": lambda x: x, "potential": shaped}[shaping](learner)
            inner = [{k: v for k, v in configs[i].items() if k not in ("price", "shaping")} for i in idx]
            for i, r in zip(idx, ln.train(priced(pair, price) if price else pair, inner, steps, [seeds[i] for i in idx])):
                out[i] = r
        return out
    return dataclasses.replace(learner, train=train, defaults={**learner.defaults, "price": 0.0, "shaping": "none"})

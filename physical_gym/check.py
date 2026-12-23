# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Does an environment, or a learning method, keep the rules of this package?

    pg.check_env("my-env-v0")            # raises CheckFailed, which names every rule that is broken and how to mend it
    pg.check_algo("my_method")           # counts the plant steps itself and compares them with what the method reports

    python -m physical_gym.check my-env-v0 --import my_package
    python -m physical_gym.check --algo my_method --import my_package

A passed check says that no broken rule was seen in short runs. It says nothing about the physics, which needs tests of its own, and it is no protection against
code that sets out to cheat: environment, method and scoring run in one process.
"""
from __future__ import annotations

import argparse
import contextlib
import json

import jax
import jax.numpy as jnp
import numpy as np

from .core.registry import make
from .core.rollout import Policy, random_policy, rollout
from .core.wrappers import AutoReset


class CheckFailed(AssertionError):
    """At least one rule is broken; `report` holds the outcome of every check."""

    def __init__(self, text, report):
        super().__init__(text)
        self.report = report


class _Env:
    """The plant and the twin under test."""

    def __init__(self, name, seed, steps):
        from .envs import NETWORKS, episode_steps, twin_name
        from .mbrl import ContinuousAction, make_pair
        self.name, self.steps, self.key = name, steps, jax.random.PRNGKey(seed)
        source = NETWORKS.get(name, name)                        # a network environment is checked in the place of the twin, next to its plant
        self.names = {"plant": source, "twin": twin_name(name) if source == name else name}
        self.plant, self.twin = make(source), make(self.names["twin"])
        self.pp, self.tp = self.plant.default_params(), self.twin.default_params()
        self.limit, self.twin_limit = episode_steps(self.plant), episode_steps(self.twin)
        self.pair = make_pair(source)
        if source != name:
            self.pair = self.pair._replace(twin=ContinuousAction(self.twin), twin_sample=self.twin.sample_params)

    def both(self):
        return (("plant", self.plant, self.pp), ("twin", self.twin, self.tp))


def _need(ok, message):
    """Not `assert`, which `python -O` leaves out."""
    if not ok:
        raise AssertionError(message)


def _shapes(tree):
    return jax.tree.map(lambda x: (tuple(x.shape), str(x.dtype)), tree)


def _close(a, b, what, rtol=1e-4, atol=1e-5, slack=None):
    """Arrays agree to `rtol` of their largest number. `slack`: one more tolerance per array, see `_rounding`."""
    _need(jax.tree.structure(a) == jax.tree.structure(b), f"{what}: the results have different structures")
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    for x, y, more in zip(la, lb, jax.tree.leaves(slack) if slack is not None else [0.0] * len(la), strict=True):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        size = np.max(np.abs(y), initial=0.0, where=np.isfinite(y))
        _need(np.allclose(x, y, rtol=0.0, atol=max(atol, rtol * size, float(more)), equal_nan=True),
              f"{what}: numbers of size {size:.3g} differ by {np.nanmax(np.abs(x - y)):.3g}")


def _rounding(step, state, *args):
    """How far each result of `step` moves when the numbers in the state change by up to 1e-5 of themselves, a tenth of what `_close` allows. The
    difference of two large numbers carries their rounding error, and a fixed tolerance would take that for a mistake."""
    base, most = step(state, *args), None
    for i in range(4):
        rng = np.random.default_rng(i)
        nudge = lambda x: x * (1 + jnp.asarray(1e-5 * rng.uniform(-1, 1, jnp.shape(x)), x.dtype)) if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating) else x
        far = jax.tree.map(lambda x, y: np.nanmax(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64)), initial=0.0), step(jax.tree.map(nudge, state), *args), base)
        most = far if most is None else jax.tree.map(max, most, far)
    return most


def _identical(a, b):
    return jax.tree.structure(a) == jax.tree.structure(b) and all(
        np.asarray(x).dtype == np.asarray(y).dtype and np.array_equal(x, y, equal_nan=np.issubdtype(np.asarray(x).dtype, np.inexact)) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def _inside(space, values, what):
    """`values` has two leading axes, steps and environments."""
    _need(all(np.isfinite(x).all() for x in jax.tree.leaves(values)), f"{what}: NaN or infinity")
    ok = np.asarray(jax.vmap(jax.vmap(space.contains))(values))
    _need(ok.all(), f"{what} of step {int(np.argmin(ok.all(1)))} is outside its space")


def _interface(e):
    for role, env, p in e.both():
        want = e.names[role]
        _need(env.role == role and env.name == want, f"{role}: the environment calls itself {env.name!r} with role {env.role!r}, expected {want!r} and {role!r}")
        _need(env.obs_level in env.obs_levels and env.dt_s > 0, f"{role}: obs_level must be one of obs_levels, and dt_s positive")
        a = env.action_space(p).sample(e.key)
        s0, o0 = jax.eval_shape(env.reset, e.key, p)
        s1, o1, r, d, info = jax.eval_shape(env.step, s0, a, e.key, p)
        _need(_shapes(s0) == _shapes(s1), f"{role}: `state` changes its shapes or types between reset and step")
        _need(_shapes(o0) == _shapes(o1), f"{role}: `obs` changes its shapes or types between reset and step")
        _need(r.shape == () and jnp.issubdtype(r.dtype, jnp.floating), f"{role}: reward must be one floating-point number, it has shape {r.shape} and type {r.dtype}")
        missing = {"truncated", "converged", "costs"} - set(info)
        _need(not missing, f"{role}: info lacks {sorted(missing)}")
        for k, v in {"done": d, "truncated": info["truncated"], "converged": info["converged"], **info.get("violations", {})}.items():
            _need(v.shape == () and v.dtype == bool, f"{role}: {k} must be one boolean, it has shape {v.shape} and type {v.dtype}")
        for k, v in info["costs"].items():
            _need(v.shape == (), f"{role}: the cost {k!r} must be one number, it has shape {v.shape}")
        t, _ = rollout(env, p, random_policy(env, p), e.key, e.steps, 2)
        _need(np.isfinite(t.reward).all(), f"{role}: NaN or infinity in the reward")
        _inside(env.observation_space(p), t.obs, f"{role}: the observation")
        _inside(env.observation_space(p), t.info["terminal_obs"], f"{role}: the observation after the action")
        for k, v in t.info["costs"].items():
            _need(np.isfinite(v).all() and (np.asarray(v) >= -1e-5).all(), f"{role}: the cost {k!r} is negative, NaN or infinite")


def _pure(e):
    for role, env, p in e.both():
        s, _ = env.reset(e.key, p)
        a = env.action_space(p).sample(jax.random.fold_in(e.key, 1))
        for name, f, args in (("sample_params", env.sample_params, (e.key,)), ("reset", env.reset, (e.key, p)), ("step", env.step, (s, a, e.key, p))):
            compiled = lambda: jax.jit(lambda *x: f(*x))                       # a new function every time, so it is traced again
            g = compiled()
            first = g(*args)
            _need(_identical(first, g(*args)), f"{role}: the same call of {name} gives two results")
            _close(first, compiled()(*args), f"{role}: {name}, compiled a second time")
        left = [k for k, v in vars(env.unwrapped).items() if any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(v))]
        _need(not left, f"{role}: reset or step stores values in the environment object: {left}")


def _jit_vmap(e):
    for role, env, p in e.both():
        keys = jax.random.split(jax.random.fold_in(e.key, 2), 3)
        a = env.action_space(p).sample(jax.random.fold_in(e.key, 3))
        starts = jax.vmap(env.reset, in_axes=(0, None))(keys, p)
        batch = jax.jit(jax.vmap(env.step, in_axes=(0, None, 0, None)))(starts[0], a, keys, p)
        reset, step = jax.jit(env.reset), jax.jit(env.step)
        lane = lambda tree, i: jax.tree.map(lambda x: x[i], tree)
        for i, key in enumerate(keys):
            start = reset(key, p)
            _close(lane(starts, i), start, f"{role}: reset inside vmap and alone")
            alone, slack = step(start[0], a, key, p), _rounding(step, start[0], a, key, p)
            _close(lane(batch, i), alone, f"{role}: step inside vmap and alone", slack=slack)
            if i == 0:
                _close(env.step(start[0], a, key, p), alone, f"{role}: step with and without jit", slack=slack)
            if env.step_batch is not None:
                many = env.step_batch(starts[0], jax.tree.map(lambda x: jnp.stack([x] * len(keys)), a), keys, p)
                _close(lane(many, i), alone, f"{role}: step_batch and step", slack=slack)


def _same_key(e):
    """The actions stay the same for every key, so that they do not hide an environment that ignores its key."""
    for role, env, p in e.both():
        actions = jax.vmap(env.action_space(p).sample)(jax.random.split(jax.random.fold_in(e.key, 3), 2))
        policy = Policy(lambda theta, carry, obs, done, key: (actions, carry), lambda n: ())
        run = lambda k: jax.device_get(rollout(env, env.sample_params(k), policy, k, e.steps, 2)[0])
        a = run(e.key)
        _need(_identical(a, run(e.key)), f"{role}: two episodes with the same key differ")
        _need(not _identical(a.obs, run(jax.random.fold_in(e.key, 4)).obs), f"{role}: episodes with different keys are the same")


def _time_limit(e):
    notes = [_limit_of(role, raw, p, limit, e) for (role, raw, p), limit in zip(e.both(), (e.limit, e.twin_limit))]
    return next((n for n in notes if n), None)


def _limit_of(role, raw, p, limit, e):
    env, policy = AutoReset(raw), random_policy(raw, p)

    def body(c, k):
        s, o, n = c
        k_act, k_step = jax.random.split(k)
        a, _ = policy.apply(None, (), jax.tree.map(lambda x: x[None], o), None, k_act)
        s, o, _, d, info = env.step(s, jax.tree.map(lambda x: x[0], a), k_step, p)
        return (s, o, jnp.where(d, 0, n + 1)), ((d, info["truncated"], info["episode_length"], n + 1), o, k_step)
    s, o = env.reset(e.key, p)
    (d, cut, length, taken), obs, keys = jax.device_get(
        jax.jit(lambda c, ks: jax.lax.scan(body, c, ks))((s, o, jnp.int32(0)), jax.random.split(e.key, limit + 1))[1])
    _need(d.any(), f"{role}: no episode ends within {limit} steps, the time limit")
    _need((taken[d] <= limit).all(), f"{role}: an episode has {taken[d].max(initial=0)} steps, the time limit is {limit}")
    _need((length[d] == taken[d]).all(), f"{role}: episode_length is not the number of steps taken")
    _need(not (cut & ~d).any(), f"{role}: truncated is set although the episode goes on")
    _need((taken[cut] == limit).all(), f"{role}: truncated is set after {taken[cut].min(initial=limit)} steps, the time limit is {limit}")
    t = int(np.argmax(d))
    _close(jax.tree.map(lambda x: x[t], obs), raw.reset(jax.random.split(keys[t])[1], p)[1],
           f"{role}: the first observation after the end of an episode, and that of a reset with the same key")
    from .envs import baselines
    traj = rollout(raw, p, baselines(e.name)["rule"], e.key, limit + 1, 8, auto_reset=True)[0]       # a random policy may never get this far
    d, cut = np.asarray(traj.done), np.asarray(traj.info["truncated"])
    _need(d.any(0).all(), f"{role}: an episode under the rule does not end within {limit} steps, the time limit")
    first = d.argmax(0) + 1
    cut = cut[first - 1, np.arange(d.shape[1])]
    _need((first <= limit).all(), f"{role}: an episode under the rule has {first.max()} steps, the time limit is {limit}")
    _need((first[cut] == limit).all(), f"{role}: truncated is set after {first[cut].min(initial=limit)} steps, the time limit is {limit}")
    return None if (first == limit).any() else f"ok; {role}: no episode was long enough to reach the time limit"


def _order(space: dict):
    """The names of a space in the order in which policies and learners see them."""
    parts = space.get("spaces", ())
    return [(k, _order(v)) for k, v in parts.items()] if isinstance(parts, dict) else [_order(v) for v in parts]


def _separate(e):
    from .envs import mismatch
    from .mbrl.plant import PUBLIC_INFO_KEYS, PrivilegedAccessError
    rows = mismatch(e.name)
    _need(rows and all({"plant", "twin"} <= set(row) for row in rows.values()), "MISMATCH must hold at least one difference, each with an entry for plant and for twin")
    for kind, what in (("observation_space", "observations"), ("action_space", "actions")):
        a, b = getattr(e.plant, kind)(e.pp).to_dict(), getattr(e.twin, kind)(e.tp).to_dict()
        _need(a == b, f"plant and twin have different {what}")
        _need(_order(a) == _order(b), f"plant and twin have the same {what} in a different order")
    _need(e.plant.dt_s == e.twin.dt_s and e.limit == e.twin_limit, "plant and twin have different time steps or time limits")
    a, b = (rollout(env, p, random_policy(env, p), e.key, e.steps, 2)[0] for _, env, p in e.both())
    _need(_shapes(a) == _shapes(b), "plant and twin return different fields, shapes or types")
    _need(not (np.allclose(a.reward, b.reward) and _identical(a.obs, b.obs)), "plant and twin give the same rewards and observations: is the twin the plant?")
    s, _ = e.pair.plant.reset(e.key)
    try:
        s.anything
    except PrivilegedAccessError:
        pass
    else:
        raise AssertionError("a learner can read the state of the plant")
    info = jax.eval_shape(lambda s: e.pair.plant.step(s, jnp.zeros(e.pair.plant.act_dim), e.key), s)[4]
    _need(set(info) <= set(PUBLIC_INFO_KEYS), "a learner gets more than the public part of info")


def _blind(e):
    """The readings of one episode are played to each controller three times: with the true state, parameters and rewards behind them, then with NaN and
    with random numbers in their place."""
    from .assim.evaluate import _garbage, _Tape
    from .envs import baselines
    offered = {k: v for k, v in baselines(e.name).items() if k in ("random", "rule", "twin_mpc")}        # others may ask for the full state
    _need({"random", "rule"} <= set(offered), "baselines() must offer \"random\" and \"rule\"")
    env, p, n = e.plant, e.pp, e.steps
    s0, o0 = env.reset(e.key, p)
    acts = random_policy(env, p).apply(None, (), jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *jnp.shape(x))), o0), None, e.key)[0]

    def record(s, x):
        s, o, r, _, _ = env.step(s, x[0], x[1], p)
        return s, (s, o, r)
    states, readings, rewards = jax.jit(lambda s, xs: jax.lax.scan(record, s, xs))(s0, (acts, jax.random.split(e.key, n)))[1]
    cat = lambda a, b: jax.tree.map(lambda u, v: jnp.concatenate([jnp.asarray(u)[None], v]), a, b)
    hidden, obs = cat(s0, states), cat(o0, readings)
    context = env.public_context(s0, p) if hasattr(env, "public_context") else None
    for name, policy in offered.items():
        play = jax.jit(lambda h, r, q: rollout(_Tape(env, obs, h, r, context), q, policy, e.key, n, 1, auto_reset=False, jit=False)[0].action)
        truth = play(hidden, rewards, p)
        for mode in ("nan", "random"):
            if not _identical(truth, play(_garbage(hidden, e.key, mode), _garbage(rewards, e.key, "random"), _garbage(p, e.key, mode))):
                _need(_identical(truth, play(hidden, rewards, p)), f"{name!r} is not repeatable on this device: the same readings gave other actions, so nothing can be "
                      "said about hidden inputs. Set XLA_FLAGS=--xla_gpu_deterministic_ops=true before JAX starts and check again")
                _need(False, f"the actions of {name!r} depend on the hidden state, the parameters or the reward")
        one = jax.eval_shape(env.action_space(p).sample, e.key)
        _need(_shapes(jax.tree.map(lambda x: x[0, 0], truth)) == _shapes(one), f"the action of {name!r} has other fields, shapes or types than the action space")
        _need(all(np.isfinite(x).all() for x in jax.tree.leaves(truth)), f"the action of {name!r} is NaN or infinite")


def _reconstruction(e):
    from .assim import get_estimator
    from .assim.evaluate import check_isolation
    try:
        estimator = get_estimator(e.plant)
    except NotImplementedError:
        if hasattr(e.plant, "estimator"):
            raise
        return "not offered: no estimator()"
    broken = [k for k, ok in check_isolation(e.plant, e.pp, estimator, key=e.key, num_steps=e.steps).items() if not ok]
    _need(not broken, f"estimator(): {', '.join(broken)}: not so")


def _gradient(e):
    if not getattr(e.twin, "differentiable", False):
        return "declared: differentiable = False"
    from .mbrl.scenarios import smooth_costs
    twin = smooth_costs(e.pair.twin, True)
    s0, _ = twin.reset(e.key, e.tp)

    def totals(actions):
        """Sum of the rewards, and sum of the readings after the last action."""
        def body(s, x):
            s, o, r, _, _ = twin.step(s, x[0], x[1], e.tp)
            return s, (r, o)
        r, o = jax.lax.scan(body, s0, (actions, jax.random.split(e.key, len(actions))))[1]
        return jnp.stack([r.sum(), sum(jnp.sum(x[-1]) for x in jax.tree.leaves(o) if jnp.issubdtype(x.dtype, jnp.floating))])
    of_reward, of_readings = np.asarray(jax.jit(jax.jacrev(totals))(jax.random.uniform(e.key, (5, twin.act_dim), minval=-0.5, maxval=0.5)))
    _need(np.isfinite(of_reward).all(), f"{(~np.isfinite(of_reward)).sum()} of {of_reward.size} derivatives of the reward are NaN or infinite")
    if not (of_reward != 0).any():                    # the first actions of an episode need not cost anything
        _need((of_readings != 0).any(), "every derivative of the reward and of the readings with respect to the actions is 0")
        return "ok; the rewards of the first 5 steps do not depend on the actions, the readings do"


CHECKS = {
    "interface": (_interface, "keep shapes and types fixed, return what docs/api.md lists, and make the spaces as wide as the values can get"),
    "pure functions": (_pure, "take everything from the arguments: no self.x = ... in reset or step, no np.random, no global counter"),
    "jit and vmap": (_jit_vmap, "write step for one environment, with jnp and with jnp.where or lax.cond in place of `if` on values"),
    "same key, same episode": (_same_key, "draw every random number from the key that is passed in, and draw some: initial state, noise or parameters"),
    "time limit and reset": (_time_limit, "give the parameters `horizon` (or the environment `max_steps`), set done at that step, and info[\"truncated\"] there only"),
    "plant and twin": (_separate, "same spaces, time step and time limit, different physics; list the differences in MISMATCH"),
    "controllers are blind": (_blind, "let baselines() read observations only; what it knows of the system must come from the twin"),
    "reconstruction is blind": (_reconstruction, "build estimator() from the twin and the readings, see docs/state_reconstruction.md"),
    "gradient": (_gradient, "guard sqrt, division and norms at zero (the unused branch of jnp.where counts too), or declare differentiable = False"),
}


def _run(checks, subject, what, raise_error):
    report, failed = {}, []
    for name, (check, remedy) in checks.items():
        try:
            report[name] = check(subject) or "ok"
        except (Exception, SystemExit) as err:                                               # an error inside the environment is a finding, not a crash
            said = " ".join(str(err).split())[:500]
            report[name] = f"FAILED: {said if type(err) is AssertionError else f'{type(err).__name__}: {said}'}"
            failed.append(f"  {name}: {report[name][8:]}\n    -> {remedy}")
    if failed and raise_error:
        raise CheckFailed(f"{what}: {len(failed)} of {len(checks)} checks failed\n" + "\n".join(failed), report)
    return report


def check_env(name: str, *, seed: int = 0, steps: int = 20, raise_error: bool = True) -> dict:
    """Check the environment registered under `name`, plant and twin. Returns {check: "ok", or why it does not apply}; raises `CheckFailed`
    with every broken rule and its remedy, unless `raise_error=False` (then the report says "FAILED: ..."). `steps`: length of the short episodes."""
    made = []
    built = _run({"registration": (lambda _: made.append(_Env(name, seed, steps)), "register it with register_env; make_env must accept role and obs_level, and the "
                                   "parameters need `horizon` (or the environment `max_steps`)")}, None, name, raise_error)
    return _run(CHECKS, made[0], name, raise_error) if made else built


# ---- learning methods ---------------------------------------------------------------------------
@contextlib.contextmanager
def _counting(env: str):
    """While this is open, the plants of `env` count their own steps."""
    from .envs import RENAMED
    from .mbrl import scenarios
    try:
        jax.local_devices(backend="cpu")
    except RuntimeError as err:
        raise RuntimeError("counting the steps needs the CPU next to the accelerator: set JAX_PLATFORMS=cuda,cpu, or leave it unset") from err
    now = RENAMED.get(env, env)
    factories, count = {n: scenarios.pair_factory(n) for n in (now, *(old for old, new in RENAMED.items() if new == now))}, [0]

    def add(done):
        count[0] += np.size(done)

    def counted(factory):
        def build(**kw):
            pair = factory(**kw)

            class Counting(type(pair.plant)):
                def _count_wait(self, wait):
                    jax.debug.callback(subtract, wait)

                def _scored(self, state, action, key):
                    out = super()._scored(state, action, key)
                    jax.debug.callback(add, out[3])
                    return out
            pair.plant.__class__ = Counting
            return pair
        return build

    def subtract(wait):
        count[0] -= int(np.count_nonzero(wait))

    for n, factory in factories.items():
        scenarios.register_pair(n, counted(factory))
    try:
        yield count
    finally:
        for n, factory in factories.items():
            scenarios.register_pair(n, factory)


def check_algo(algo: str, *, env: str = "toy-tank-v1", steps: int = 2048, seed: int = 0, raise_error: bool = True, **config) -> dict:
    """Train `algo` twice on `env` for `steps` steps, with `config` as for `learn`, and check that it keeps the budget, reports the plant steps
    it took, gives the same policy for the same seed, and that `evaluate` accepts the policy. Returns and raises like `check_env`."""
    from .agents import learn
    from .assim import make as make_view
    from .evaluate import evaluate
    runs, view = [], config.get("obs")

    def run():
        with _counting(env) as count:
            policy, log = learn(env, algo, steps=steps, seed=seed, **config)
            jax.effects_barrier()
            taken = count[0]
            _need(isinstance(policy, Policy), "learn must return a Policy")
            world = make(env) if view is None else make_view(env, obs=view)
            p = world.default_params()
            actions = rollout(world, p, policy, jax.random.PRNGKey(1), 8, 2)[0].action
            returns = evaluate(env, policy, seed=1, episodes=8, obs=view)["returns"]
            jax.effects_barrier()
            _need(count[0] == taken, f"the policy made {count[0] - taken} steps of a plant while it was scored")
        _need(all(np.isfinite(x).all() for x in jax.tree.leaves(actions)), "an action of the policy is NaN or infinite")
        _need(np.isfinite(returns).all(), "a score of the policy is NaN or infinite")
        return taken, log["plant_steps"], actions, returns

    def train(_):
        runs.extend((run(), run()))

    def trained():
        _need(runs, "not checked: no trained policy")
        return runs

    def budget(_):
        for taken, reported, *_ in trained():
            _need(taken == reported, f"the plant made {taken} steps, the method reports {reported}")
            _need(taken <= steps, f"the plant made {taken} steps, the budget is {steps}")

    def again(_):
        (_, _, act_a, ret_a), (_, _, act_b, ret_b) = trained()
        _close(act_a, act_b, "actions after two trainings with the same seed", rtol=1e-3)
        _close(ret_a, ret_b, "scores of two trainings with the same seed", rtol=1e-3)
    return _run({"trains and can be scored": (train, "Config, train and make_act must be as in docs/adding_an_algorithm.md"),
                 "plant steps": (budget, "count every plant step, the random warm-up too, in used[\"real_steps\"], and stop at the budget"),
                 "same seed, same policy": (again, "draw every random number from the key that train() gets")}, None, algo, raise_error)


def main(argv=None) -> dict:
    """Command line. Exit status 1 if a check fails."""
    from .envs import import_modules
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("env", nargs="?", help="environment; with --algo the one to train on (default toy-tank-v1)")
    ap.add_argument("--algo", help="check this learning method")
    ap.add_argument("--steps", type=int, help="with --algo: steps of each training (2048); without: length of the short episodes (20)")
    ap.add_argument("--config", default="{}", help="with --algo: settings of the method, JSON")
    ap.add_argument("--import", dest="modules", action="append", default=[], help="module that registers your own environment or method")
    a = ap.parse_args(argv)
    if not (a.env or a.algo):
        ap.error("name an environment or --algo")
    import_modules(a.modules)
    try:
        length = {} if a.steps is None else {"steps": a.steps}
        report = check_algo(a.algo, env=a.env or "toy-tank-v1", **length, **json.loads(a.config)) if a.algo else check_env(a.env, **length)
    except CheckFailed as err:
        raise SystemExit("\n".join(f"{k:28s}{v[:6] if v.startswith('FAILED') else v}" for k, v in err.report.items()) + f"\n\n{err}") from None
    print("\n".join(f"{k:28s}{v}" for k, v in report.items()))
    return report


if __name__ == "__main__":
    main()

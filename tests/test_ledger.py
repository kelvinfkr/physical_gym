# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Plant-step accounting, the ring buffer and the command line."""
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.mbrl import VecPlant, make_pair
from physical_gym.mbrl.buffer import buffer_add, buffer_init, buffer_sample, buffer_valid
from physical_gym.mbrl.mbpo import MBPOConfig, plan
from physical_gym.mbrl.train import main, run


def test_vecplant_counts_every_step_across_resets():
    pair = make_pair("toy-tank-v1")
    vp = VecPlant(pair.plant, 4)
    s, _ = vp.reset(jax.random.PRNGKey(0))
    step = jax.jit(vp.step)
    episodes = 0
    for t in range(260):                       # longer than one episode (200 steps): auto-reset happens
        s, _, _, d, _ = step(s, jnp.ones((4, 1)), jax.random.PRNGKey(t))
        episodes += int(d.sum())
    assert int(s.real_steps) == 260 * 4
    assert episodes >= 4


@pytest.mark.parametrize("budget", [1000, 4000, 10_000, 100_000])
def test_plan_never_exceeds_budget(budget):
    for n in (1, 4, 16):
        for free in (False, True):
            p = plan(MBPOConfig(num_envs=n, model_free=free), budget)
            assert 0 < p["real_steps"] <= budget
            tenth = min(MBPOConfig().init_random_steps, budget // 10) // n
            assert p["warmup_iters"] == (tenth if free else max(tenth, p["epoch_iters"]))      # no policy learns from a model that was never fitted
            assert p["epochs"] % p["num_checkpoints"] == 0


def test_buffer_ring_and_mask():
    buf = buffer_init({"x": jnp.float32(0)}, 5)
    buf = buffer_add(buf, {"x": jnp.arange(4.0)}, jnp.array([True, False, True, True]))
    assert int(buf.size) == 3 and np.allclose(buf.data["x"][:3], [0, 2, 3])
    buf = buffer_add(buf, {"x": jnp.arange(10.0, 14.0)})
    assert int(buf.size) == 5 and int(buf.ptr) == 2
    assert np.allclose(np.sort(np.asarray(buf.data["x"])), [3, 10, 11, 12, 13])
    assert bool(buffer_valid(buf).all())
    s = buffer_sample(buf, jax.random.PRNGKey(0), 64)["x"]
    assert set(np.asarray(s).tolist()) <= {3.0, 10.0, 11.0, 12.0, 13.0}


def test_cli_shac_writes_metrics(tmp_path):
    out = main(["--env", "lq-v0", "--algo", "shac", "--budget", "0", "--seed", "0", "--twin-steps", "40000",
                "--eval-episodes", "16", "--num-checkpoints", "2", "--out-dir", str(tmp_path)])
    d = json.loads((tmp_path / "metrics.json").read_text())
    assert {"config", "ledger", "summary", "curves", "eval"} <= set(d)
    assert d["ledger"]["real_steps"] == 0 and d["ledger"]["twin_steps"] > 0
    assert len(d["curves"]["timesteps"]) == len(d["curves"]["eval_mean_return"]) == 2
    assert {"eval_mean_return", "eval_cvar5_return", "eval_violation_rate"} <= set(d["eval"])
    assert out["curves"]["eval_mean_return"][-1] > out["curves"]["eval_mean_return"][0]


def test_cli_mbpo_respects_budget():
    ov = dict(num_envs=2, epoch_steps=64, rollouts_per_step=8, updates_per_step=2, ensemble=2,
              model_hidden=(16,), hidden=(16,), model_train_steps=5, batch=16, model_batch=16)
    d = run("toy-tank-v1", "mbpo", 300, 0, eval_episodes=8, num_checkpoints=2, overrides=ov)
    assert 0 < d["ledger"]["real_steps"] <= 300
    assert d["ledger"]["model_steps"] > 0 and d["ledger"]["twin_steps"] == 0
    assert d["curves"]["timesteps"][-1] == d["ledger"]["real_steps"]


def test_cli_unimplemented_algorithm_says_so(temporary_registrations):
    from physical_gym.mbrl.train import register_algo
    register_algo("planned-only", "T1", "not_written_yet")      # registered name, module not installed
    with pytest.raises(SystemExit) as e:
        run("toy-tank-v1", "planned-only", 1000, 0)
    assert "not part of this installation" in str(e.value) and "shac" in str(e.value)
    with pytest.raises(SystemExit):
        run("toy-tank-v1", "no-such-algo", 1000, 0)


def test_referee_supports_policies_with_memory():
    from physical_gym.mbrl.evaluate import make_evaluator
    pair = make_pair("lq-v0")

    def act(pp, carry, obs, first, key):         # counts steps; `first` must be True exactly once
        n, firsts = carry
        return jnp.zeros((1,)), (n + 1, firsts + first.astype(jnp.int32))

    ev = make_evaluator(pair, lambda pp, c, o, f, k: (act(pp, c, o, f, k)[0], act(pp, c, o, f, k)[1]), 4,
                        init_carry=(jnp.int32(0), jnp.int32(0)))
    out = ev(None, jax.random.PRNGKey(0))
    assert out["return"].shape == (4,)
    ev2 = make_evaluator(pair, lambda pp, c, o, f, k: (jnp.where(f, 1.0, 0.0) * jnp.ones((1,)), c), 4,
                         init_carry=lambda pp: jnp.float32(0.0))
    ev0 = make_evaluator(pair, lambda pp, o, k: jnp.zeros((1,)), 4)
    r2, r0 = ev2(None, jax.random.PRNGKey(0))["return"], ev0(None, jax.random.PRNGKey(0))["return"]
    assert not np.array_equal(np.asarray(r2), np.asarray(r0))     # the first-step action differed


def test_registry_contract():
    from physical_gym.mbrl.train import algorithms, load_algo
    assert {"shac", "mbpo", "ppo"} <= set(algorithms())
    for name in ("shac", "mbpo", "ppo"):
        spec, Config, train_fn, make_act = load_algo(name)
        assert callable(train_fn) and callable(make_act) and spec.tier in ("T0", "T1", "T2", "T3")


def test_referee_scores_every_policy_on_the_same_episodes():
    from physical_gym.mbrl.evaluate import make_evaluator
    pair = make_pair("toy-tank-v1")
    ev = make_evaluator(pair, lambda pp, o, k: jnp.full((1,), pp), 8)
    a = ev(jnp.float32(0.2), jax.random.PRNGKey(5))
    b = ev(jnp.float32(0.2), jax.random.PRNGKey(5))
    c = ev(jnp.float32(-0.9), jax.random.PRNGKey(5))
    assert np.array_equal(np.asarray(a["return"]), np.asarray(b["return"]))
    assert not np.array_equal(np.asarray(a["return"]), np.asarray(c["return"]))


def test_learners_take_the_discount_from_the_pair_and_scores_are_full_episode_returns():
    import inspect
    import re
    from physical_gym.mbrl import mbpo, shac
    from physical_gym.mbrl.evaluate import make_evaluator
    for mod in (shac, mbpo):                       # no literal discount inside a learner
        src = inspect.getsource(mod)
        code = "\n".join(l.split("#")[0] for l in src.split('"""')[2::2] for l in l.splitlines())
        assert not re.search(r"gamma\s*=\s*0\.\d+", code), mod.__name__
        assert "pair.gamma" in src
    # the discount changes what SHAC learns
    pair = make_pair("lq-v0")
    cfg = shac.SHACConfig(iterations=20, num_checkpoints=1)
    a, *_ = shac.train_shac(pair, cfg, jax.random.PRNGKey(0))
    b, *_ = shac.train_shac(pair._replace(gamma=0.5), cfg, jax.random.PRNGKey(0))
    assert not np.allclose(np.asarray(a.net[0].w), np.asarray(b.net[0].w))
    # the referee's score is the sum of raw rewards over the whole episode (not mean step reward x steps)
    tank = make_pair("toy-tank-v1")
    ep = make_evaluator(tank, lambda pp, o, k: -jnp.ones((1,)), 4)(None, jax.random.PRNGKey(0))
    s, _ = tank.plant.reset(jax.random.split(jax.random.fold_in(jax.random.PRNGKey(0), 0))[0])
    assert float(ep["length"][0]) < 200                                   # closed valve: early overflow
    total = float(sum(np.asarray(v)[0] for v in ep["costs"].values()))
    assert abs(float(ep["return"][0]) + total) < 1e-3 * max(1.0, total)    # return = -(all costs, incl. early end)


def test_pairs_of_other_families_are_found_by_name():
    from physical_gym.mbrl import available
    assert "Pendulum-v1" in available()
    assert make_pair("Pendulum-v1").episode_steps > 0


def test_shac_runs_under_vmap_over_seeds():
    from physical_gym.mbrl.shac import SHACConfig, train_shac
    pair = make_pair("lq-v0")
    cfg = SHACConfig(iterations=4, num_checkpoints=2)
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    policy, snaps, metrics = jax.vmap(lambda k: train_shac(pair, cfg, k)[:3])(keys)
    assert metrics["grad_finite"].shape == (3, 4) and bool(metrics["grad_finite"].all())
    w = np.asarray(policy.net[0].w)
    assert w.shape[0] == 3 and not np.allclose(w[0], w[1])


def _stub_learner(monkeypatch, reported=None):
    import dataclasses
    import sys
    import types

    @dataclasses.dataclass(frozen=True)
    class Config:
        gamma: float | None = None
        reward_scale: float | None = None

    def train(pair, cfg, key, budget):
        usage = {"real_steps": 0, "num_checkpoints": 1, "checkpoint_real_steps": [0]}
        if reported is not None:
            usage["reward_scale"] = reported
        return None, {"w": jnp.zeros((1, 1))}, {}, usage

    mod = types.ModuleType("stub_learner")
    mod.Config, mod.train = Config, train
    mod.make_act = lambda pair, cfg: ((lambda pp, obs, key: jnp.zeros((1,))), None)
    monkeypatch.setitem(sys.modules, "stub_learner", mod)
    from physical_gym.mbrl import train as T
    monkeypatch.setitem(T._ALGOS, "stub", T.AlgoSpec("T0", "stub_learner", "Config", "train", "make_act", True, ""))


def test_saved_discount_and_reward_scale_are_the_ones_trained_with(monkeypatch):
    pair = make_pair("lq-v0")
    _stub_learner(monkeypatch)
    c = run("lq-v0", "stub", 0, 0, eval_episodes=4, overrides=dict(gamma=0.5, reward_scale=2.0))["config"]
    assert (c["gamma"], c["reward_scale"]) == (0.5, 2.0)                 # the learner's own settings, not the pair's
    assert (c["pair_gamma"], c["pair_reward_scale"]) == (pair.gamma, pair.reward_scale)
    c = run("lq-v0", "stub", 0, 0, eval_episodes=4)["config"]
    assert (c["gamma"], c["reward_scale"]) == (pair.gamma, 1.0)          # says nothing: trained on the raw reward
    _stub_learner(monkeypatch, reported=0.25)
    assert run("lq-v0", "stub", 0, 0, eval_episodes=4)["config"]["reward_scale"] == 0.25


def test_every_learner_that_scales_rewards_by_the_pair_says_so():
    import importlib
    import inspect
    from physical_gym.mbrl.train import algorithms
    for name, spec in algorithms().items():
        try:
            src = inspect.getsource(importlib.import_module(spec.module))
        except ImportError:
            continue
        if "pair.reward_scale" in src:
            assert '"reward_scale": float(pair.reward_scale)' in src, name

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Learning, planning, accounting and score reports."""
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym as pg
from physical_gym import core, surrogate as S
from physical_gym.mbrl import VecPlant, make_pair, planners, train
from physical_gym.mbrl.evaluate import make_evaluator

KEY = jax.random.PRNGKey(0)
PENDULUM = "Pendulum-v1"
ROWS = Path(__file__).resolve().parents[1] / "reproduce/rows"


def test_a_search_of_another_length_says_so(capsys):
    from reproduce import search
    search.say_how_long("adaptive-optics-v1", dict(row="tdmpc2", settings_tried=33))
    search.say_how_long("adaptive-optics-v1", dict(row="ppo", settings_tried=36))
    assert not capsys.readouterr().out
    search.say_how_long("rocket-landing-v1", dict(row="ppo", settings_tried=36))
    assert "tried 36 settings" in capsys.readouterr().out


def test_the_search_of_adaptive_optics_does_not_know_what_was_chosen():
    from reproduce.exam.leaderboard.tuning.ao import learn, task
    rows = {r["row"]: r["config"] for r in json.loads((ROWS / "adaptive-optics-v1.json").read_text())["rows"] if r["kind"] == "learner" and r["row"] in task.METHODS}
    assert len(rows) > 15
    for name, c in rows.items():
        algo, base = task.METHODS[name]
        own = learn.own_space(algo, base)
        assert c["scale"] in own["scale"] and c["stack"] in own["stack"] and len(own["scale"]) == 3
        assert ("center" in own) or c["reward_shift"] < 0


def test_the_search_of_adaptive_optics_breaks_ties_like_the_official_one(monkeypatch):
    """No setting keeps to the limit and two violate equally often: the one that stood higher in the search is taken, not the one with the higher return."""
    from reproduce.exam.leaderboard.tuning.ao import learn
    found = [{"setting": {"lr": lr}, "return": r} for lr, r in ((1e-3, -1.0), (3e-4, -2.0), (1e-4, -3.0))]
    again = [{"setting": {"lr": lr}, "return": r, "violated_episodes": n} for lr, r, n in ((1e-4, -1.0, 500), (3e-4, -2.0, 500), (1e-3, -3.0, 900))]
    monkeypatch.setattr(learn, "_stage", lambda *a: again)
    monkeypatch.setattr(learn, "_violations", lambda e: 0)
    monkeypatch.setattr(learn, "rules_to_beat", lambda env: ["rule"])
    monkeypatch.setattr("reproduce.exam.leaderboard.tuning.ao.common.rollout", lambda *a, **k: None)
    monkeypatch.setattr("reproduce.exam.leaderboard.tasks.load_task", lambda *a, **k: SimpleNamespace(pair=SimpleNamespace(plant=None), baselines={"rule": None}))
    monkeypatch.setattr(learn, "share", lambda r, n=512: r.get("violated_episodes", 0) / n)
    chosen = learn.choose(SimpleNamespace(name="adaptive-optics-v1"), ("shac", "rule"), {"rows": found, "steps": 1})
    assert not chosen["met_limit"] and chosen["best"] == {"lr": 3e-4}


def test_the_calibration_keeps_to_its_own_budget(monkeypatch):
    from reproduce.exam.mbrl.control import search_battery
    asked = []
    monkeypatch.setattr(search_battery, "_prior", lambda task, seed, budget: (asked.append(budget), (None, 996, {}))[1])
    monkeypatch.setattr(search_battery, "program", lambda *a: (None, None, None))
    monkeypatch.setattr(search_battery, "with_numbers", lambda *a: None)
    for budget in (100_000, 1000, 500):
        search_battery.calibrated(None, {}, budget, [101])
    assert asked == [1000, 1000, 500]


def test_the_correction_of_adaptive_optics_trains_as_it_did():
    from physical_gym.train.td3 import TD3Config
    from reproduce.exam.leaderboard.tuning.ao import task
    row = task.learners()["residual"].defaults
    assert not {"zero_init", "policy_start"} & row.keys() and not TD3Config().zero_init and TD3Config().policy_start == 0


def test_wait_returns_no_feedback_and_preserves_active_rows():
    from physical_gym.mbrl import TapedVecPlant
    real = VecPlant(make_pair(PENDULUM).plant, 2)
    taped = TapedVecPlant(real, 1)
    u = jnp.ones((2, 1))
    initial, _ = real.reset(KEY)
    normal = real.step(initial, u, KEY)
    s, _ = taped.reset(KEY)
    s, *out = taped.step(s, u, KEY, jnp.array([True, False]))
    assert s.real_steps == 1
    tape = taped.recording(s)
    for x, y, z in zip(jax.tree.leaves(out), jax.tree.leaves(normal[1:]), jax.tree.leaves((tape.obs, tape.reward, tape.done, tape.info))):
        assert not np.any(x[0]) and not np.any(z[0, 0])
        assert np.asarray(x[1]).tobytes() == np.asarray(y[1]).tobytes()


def test_counting_excludes_waiting_rows():
    from physical_gym.check import _counting
    with _counting(PENDULUM) as count:
        vp = VecPlant(make_pair(PENDULUM).plant, 2)
        s, _ = vp.reset(KEY)
        s, *_ = jax.jit(vp.step)(s, jnp.ones((2, 1)), KEY, jnp.array([False, True]))
        jax.effects_barrier()
        assert count[0] == int(s.real_steps) == 1


@dataclass
class Config:
    gamma: float = 0.99
    discount: float | None = None


def stub(monkeypatch):
    def fit(pair, cfg, key, budget):
        return jnp.array([pair.gamma]), jnp.zeros((1, 1)), {}, dict(real_steps=1, num_checkpoints=1, checkpoint_real_steps=[0])

    spec = SimpleNamespace(tier="T0", flat_obs=True)
    make_act = lambda pair, cfg: (lambda theta, obs, key: theta, None)
    monkeypatch.setattr(train, "load_algo", lambda name: (spec, Config, fit, make_act))


def evaluator(*args, **kwargs):
    def score(p, key):
        return {"return": p, "length": jnp.ones(1), "violations": {}, "costs": {}}
    score.many = jax.vmap(score, (0, None))
    return score


@pytest.mark.parametrize("name", ["ppo", "ppo_recurrent", "sac", "td3"])
def test_cli_discount_reaches_trainer(monkeypatch, name):
    stub(monkeypatch)
    monkeypatch.setattr(train, "make_evaluator", evaluator)
    original = train.load_algo(name)
    def fit(pair, cfg, key, budget):
        assert pair.gamma == cfg.gamma == 0.5
        return original[2](pair, cfg, key, budget)
    monkeypatch.setattr(train, "load_algo", lambda name: (*original[:2], fit, original[3]))
    assert train.run(PENDULUM, name, 1, 0, overrides={"gamma": 0.5})["config"]["gamma"] == 0.5


def test_final_policy_can_differ_from_snapshot(monkeypatch):
    stub(monkeypatch)
    monkeypatch.setattr(train, "make_evaluator", evaluator)
    out = train.run(PENDULUM, "own", 1, 0)
    assert out["curves"]["eval_mean_return"] == [0.]
    assert out["summary"]["final_return"] == out["eval"]["eval_mean_return"] > 0


def test_tdmpc_logs_effective_discount(monkeypatch):
    stub(monkeypatch)
    _, log = pg.learn(PENDULUM, "tdmpc2", steps=1, gamma=0.8, discount=0.9)
    assert log["gamma"] == 0.9


@pytest.mark.parametrize("extra", [{"base": "none"}, {"residual_scale": 1.}])
def test_planner_rejects_conflicting_corrections(extra):
    with pytest.raises(ValueError, match=next(iter(extra))):
        pg.learn("toy-tank-v1", "cem", on="rule", scale=0.02, **extra)


class OneStep:
    act_dim = 1

    def observation_space(self):
        return core.Box(-1., 1., (1,))

    def reset(self, key):
        return jnp.int32(0), jnp.zeros(1)

    def step(self, s, u, key, params=None):
        r = jnp.where(s == 0, 1., jnp.nan)
        return s + 1, jnp.zeros(1), r, jnp.bool_(True), {"costs": {"loss": -r}, "truncated": jnp.bool_(False)}

    scored_step = step


def test_finished_rewards_and_costs_ignore_nan():
    pair = SimpleNamespace(plant=OneStep(), episode_steps=2, violations=lambda info: {})
    ev = make_evaluator(pair, lambda p, o, k: o, episodes=1)
    result = ev((), KEY)
    assert result["return"][0] == 1 and result["costs"]["loss"][0] == -1


def test_finished_plans_ignore_nan():
    objective = planners.twin_objective(OneStep(), terminal_value=lambda s, p: jnp.inf)
    assert objective((), jnp.int32(0), jnp.zeros((1, 2, 1)), KEY)[0] == 1


def test_margin_includes_partial_decision(monkeypatch):
    pair = make_pair(PENDULUM)
    cfg = planners.Config(hold=2, particles=1)
    carry = planners._Loop((), jnp.int32(0), (), jnp.zeros(1), (), ())
    act = lambda pp, mem, obs, first, key: (mem.decision, mem)
    monkeypatch.setattr(planners, "_make_loop", lambda *a: (carry, act, lambda *a: jnp.zeros((2, 1, 1))))
    monkeypatch.setattr(planners, "train", lambda *a: ((),))
    monkeypatch.setattr(planners, "step_limits_of", lambda e: lambda s, after, p: jnp.array([after.t - 2.]))
    rec = planners.limit_records(pair, cfg, KEY, episodes=1, steps=3)
    assert rec["real"].shape == (3, 1, 1)
    assert planners.margin_from_records(rec, 2, quantile=1., per="decision")[0] == 1.


def test_mixed_limit_types_keep_boolean_decisions():
    net = S._Own.__new__(S._Own)
    net.task = SimpleNamespace(twin=SimpleNamespace(decode=lambda u: u), flat=lambda x: x, limits=("a", "b", "c"))
    net._step = lambda *a: (0, 0, 0., False, dict(a=False, b=True, c=jnp.float32(-100)))
    flags = net.step((), (), (), KEY)[-1]
    drawn = jax.vmap(lambda k: S._draw(flags, k))(jax.random.split(KEY, 32))
    np.testing.assert_array_equal(drawn, [[False, True, False]] * 32)


def test_custom_encoder_cannot_share_hidden_state_for_trust():
    def step(p, s, a, key):
        return s, s / p, 0., False
    model = pg.Surrogate(PENDULUM, step, lambda key: jnp.float32(2.), encode=lambda p, readings, actions: p * readings[-1])
    with pytest.raises(ValueError, match="trust.*encode"):
        pg.fit_surrogate(PENDULUM, kind=model, members=2, trust=1., steps=1)


def test_shared_starts_are_reported(monkeypatch):
    model = pg.Surrogate(PENDULUM, lambda p, s, a, k: (s, jnp.zeros(3), 0., False), jnp.ones(1))
    monkeypatch.setattr(S, "_pair", lambda *args: make_pair(PENDULUM)._replace(episode_steps=3))
    y = jnp.zeros((3, 2))
    obs = jnp.zeros((3, 2, 3))
    rec = S.Data(obs, y[..., None], y, y > 0, y > 0, jnp.zeros((3, 2, 0), bool), obs, y)
    monkeypatch.setattr(S, "_record", lambda *a, **kw: rec)
    monkeypatch.setattr(S, "_run", lambda *a: (jnp.zeros((32, 3, 3)), jnp.zeros((32, 3)), jnp.zeros((32, 3), bool)))
    with pytest.warns(UserWarning, match="distinct start"):
        r = pg.check_surrogate(PENDULUM, model, episodes=2, horizons=(1, 3))
    for h in (1, 3):
        row = r["inside"]["surrogate"][h]
        assert row["starts"] == 32 and row["distinct_starts"] == 2
    assert "validation" in str(r)


def test_tdmpc_replay_ignores_waiting_feedback(monkeypatch):
    from physical_gym.mbrl import plant, tdmpc
    pair = make_pair(PENDULUM)
    monkeypatch.setattr(pair.plant, "_sample", lambda k: pair.twin.default_params()._replace(max_steps=jnp.int32(1)))
    cfg = tdmpc.Config(horizon=1, action_repeat=2, enc_dim=8, mlp_dim=8, latent_dim=8, num_q=2)

    def collect():
        run, _ = tdmpc.make_train(pair, cfg, 8)
        state, metrics = jax.jit(run.random_phase)(KEY)
        assert state.plant.real_steps == 1
        return state.replay, metrics

    masked = collect()
    monkeypatch.setattr(plant, "_public_step", lambda wait, *out: out)
    for a, b in zip(jax.tree.leaves(masked), jax.tree.leaves(collect())):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def test_pets_checkpoint_counts_actual_steps(monkeypatch):
    from physical_gym.mbrl import pets
    pair = make_pair(PENDULUM)
    monkeypatch.setattr(pair.plant, "_sample", lambda k: pair.twin.default_params()._replace(max_steps=jnp.int32(1)))
    monkeypatch.setattr(pets, "ensemble_fit", lambda m, opt, *a: (m, opt, jnp.float32(0)))
    act = lambda model, plans, obs, first, key: (jnp.zeros((1, 1)), plans)
    monkeypatch.setattr(pets, "make_pets_policy", lambda *a: (act, lambda n: ()))
    cfg = pets.PETSConfig(num_envs=1, trial_steps=2, action_repeat=2, num_checkpoints=2, hidden=(4,), ensemble=2)
    result = pets.train_pets(pair, cfg, KEY, 4)
    used = result[-1]
    from physical_gym.mbrl import plant
    monkeypatch.setattr(plant, "_public_step", lambda wait, *out: out)
    before = pets.train_pets(pair, cfg, KEY, 4)
    for a, b in zip(jax.tree.leaves(result[:3]), jax.tree.leaves(before[:3])):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert used["checkpoint_real_steps"] == [1, 2] and used["real_steps"] == 2


def test_mbpo_keeps_model_steps_per_seed(monkeypatch):
    from reproduce.exam.leaderboard import learners as L
    @dataclass
    class Settings:
        num_envs: int = 1
        max_nonfinite_fraction: float = 0.01
    spec = SimpleNamespace(module=L.__name__, flat_obs=True)
    monkeypatch.setattr(L, "load_algo", lambda a: (spec, Settings, lambda *a: (None, None)))
    monkeypatch.setattr(L, "LoggedVecPlant", lambda *a: None)
    monkeypatch.setattr(L, "training_curves", lambda *a: [{}, {}])
    monkeypatch.setattr(L, "policy_of", lambda *a: None)
    mod = SimpleNamespace(plan=lambda *a: {"real_steps": 1}, make_train=None, check_model_fit=lambda *a: 0)
    metrics = dict.fromkeys(("policy_updates", "policy_updates_skipped", "model_updates_skipped"), np.zeros((2, 1)))
    ps = SimpleNamespace(real_steps=np.ones(2))
    monkeypatch.setattr(L, "run_many", lambda *a: (np.zeros(2), None, metrics, ps, np.array([1, 2])))
    run = L.from_registry("mbpo", lambda module, spec: L._mbpo(mod, spec))
    assert [r.model_steps for r in run(make_pair(PENDULUM), [{}, {}], 1, [11, 12])] == [1, 2]


def test_replay_counters_remain_int32():
    from physical_gym.envs.classic.parity import x64
    from physical_gym.mbrl.buffer import buffer_add, buffer_init
    from physical_gym.train.replay import replay_add, replay_init
    with x64(True):
        x = jnp.zeros((2, 1), jnp.float32)
        b = buffer_init(x[0], 4), replay_init(x, x, 2)
        mask = jnp.array([True, False])
        def add(b, _):
            return (buffer_add(b[0], x, mask), replay_add(b[1], x, x[:, 0], mask, mask, x, x)), None
        for result in (jax.eval_shape(lambda c: add(c, None)[0], b), jax.lax.scan(add, b, None, length=2)[0]):
            assert all(a.dtype == jnp.int32 for a in (*result[0][1:], *result[1][-4:]))


def _as_shac_sees_it(name):
    from physical_gym.correction import wrap
    from physical_gym.envs import learner_hooks
    from physical_gym.mbrl.scenarios import costs_with_gradients
    pair = make_pair(name)
    return wrap(pair._replace(twin=costs_with_gradients(pair.twin)), None, hooks=learner_hooks(name))


def test_shac_gets_the_derivative_by_the_ignition_height():
    pair = _as_shac_sees_it("rocket-landing-v1")
    obs = {**pair.twin.inner.observation_space(None).sample(KEY), "height": jnp.float32(3000.0)}
    ask = lambda env, u: env.applied(jnp.array([0.0, 0.0, 0.0, u]), jnp.zeros(4), obs, ())[0][3]
    assert jax.grad(lambda u: ask(pair.twin, u))(0.1) == 1.0 and jnp.isclose(ask(pair.twin, 0.1), 0.1)
    assert jax.grad(lambda u: ask(pair.plant, u))(0.1) == 0.0 and ask(pair.plant, 0.1) == 1.0
    for u in (-0.4, 0.3):                                              # the same decision to light the engine
        assert (ask(pair.twin, u) > 0) == (ask(pair.plant, u) > 0)

    # through one step of the smooth twin: the later the request crosses zero, the later the engine starts
    env, p = pair.twin, pair.twin.default_params()
    s, _ = env.reset(KEY, p)
    core_env = env.inner.env
    while not hasattr(core_env, "_autopilot"):
        core_env = core_env.env
    raw = s[0]
    raw = raw._replace(av=raw.av._replace(pos=raw.av.pos.at[2].set(3000.0), ask=jnp.float32(-0.2)))
    start = lambda u: core_env._autopilot(raw, jnp.array([0.0, 0.0, 1.0, ask(env, u)]))[1].t_ign
    assert jax.grad(start)(0.1) < 0


def test_shac_gets_a_reward_without_a_jump_on_the_balloon():
    def edge(env):
        while "env" in env.__dict__:
            env = env.env
        return env.smooth_edge_km
    pair = _as_shac_sees_it("loon-balloon-v2")
    assert edge(pair.twin.inner) == 10.0 and edge(make_pair("loon-balloon-v2").twin) == 0.0
    from physical_gym.mbrl.scenarios import smooth_costs
    assert edge(smooth_costs(make_pair("loon-balloon-v2").twin, True)) == 0.0                  # what reproduce uses

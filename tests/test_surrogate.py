# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Neural surrogates: fit, train, plan, check, store. Small sizes: do the pieces fit together, are the steps counted, does nothing of the
plant leak? How good a surrogate is stands in docs/surrogates.md."""
import ast
import inspect
import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym as pg
from physical_gym import surrogate as S
from physical_gym.assim import assert_feedback_ignored
from physical_gym.core import make, rollout
from physical_gym.core.env import Wrapper
from physical_gym.mbrl import make_pair, planners
from physical_gym.mbrl.common import TwinState
from physical_gym.mbrl.plant import ContinuousAction, Plant, Sealed

PENDULUM, TANK = "Pendulum-v1", "toy-tank-v1"
FIT = dict(steps=1600, members=2, hidden=(16,), iterations=30, batch=16, unroll=2, history=2)
PPO = dict(num_envs=8, num_steps=32, num_minibatches=1, num_epochs=1)
OFF = dict(hidden=16, batch_size=32, num_envs=4, start_steps=64)
SHAC = dict(num_envs=4, horizon=8, hidden=(16,))
PLAN = dict(samples=8, horizon=3, iterations=1, elites=2, particles=4)
SIZE = {"ppo": PPO, "ppo_recurrent": dict(PPO, hidden_dim=16), "sac": OFF, "td3": OFF, "shac": SHAC, "cem": PLAN, "mppi": PLAN}
KEY = jax.random.PRNGKey(0)
_fits = {}


def fitted(env, data, kind):
    if (env, data, kind) not in _fits:
        _fits[env, data, kind] = pg.fit_surrogate(env, data=data, kind=kind, **FIT)[0]
    return _fits[env, data, kind]


def same(a, b):
    a, b = jax.tree.leaves(a), jax.tree.leaves(b)
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("env, data, kind", [(TANK, "twin", "mlp"), (TANK, "plant", "residual"), (PENDULUM, "plant", "residual")])
def test_fit_counts_its_steps(env, data, kind):
    sur = fitted(env, data, kind)
    assert (sur.info["plant_steps"], sur.info["twin_steps"]) == ((1600, 0) if data == "plant" else (0, 1600))
    assert sur.members == 2 and sur.info["fit_time_s"] > 0 and np.isfinite(sur.info["loss"]).all()


@pytest.mark.parametrize("steps, used", [(12, 12), (1601, 1600), (1999, 1999)])
def test_the_budget_of_steps_is_a_limit(steps, used, monkeypatch):
    """No rounding up to whole episodes, and the log has what was recorded."""
    seen = []
    record = S._record
    monkeypatch.setattr(S, "_record", lambda *a, **kw: (lambda rec: (seen.append(rec.term.size), rec)[1])(record(*a, **kw)))
    monkeypatch.setattr(S, "_train", lambda net, sur, rec, cfg, members, key, *a: (jax.vmap(net.init)(jax.random.split(key, members)), np.zeros(1, int), {"loss": [0.0]}))
    _, log = pg.fit_surrogate(TANK, data="plant", kind="mlp", **{**FIT, "steps": steps, "members": 1})
    assert seen == [log["plant_steps"]] and used - 8 < log["plant_steps"] <= used


@pytest.mark.parametrize("n", [1, 99, 101])
def test_fit_does_exactly_the_iterations_it_is_asked_for(n, monkeypatch):
    seen, update = [], S.adam_update

    def counted(theta, g, opt, lr, **kw):
        jax.debug.callback(lambda x: seen.append(float(x)), lr)
        return update(theta, g, opt, lr, **kw)
    monkeypatch.setattr(S, "adam_update", counted)
    mine = pg.Surrogate(PENDULUM, _pendulum_step, {"a": jnp.float32(10.0), "b": jnp.float32(1.0)}, physics_loss=_pendulum_equations)
    _, log = pg.fit_surrogate(PENDULUM, kind=mine, data=None, collocation=_points, iterations=n, batch=4)
    jax.effects_barrier()
    assert len(seen) == n and len(log["loss"]) == min(n, 100)


def test_a_fit_that_only_learns_by_heart_keeps_its_early_weights():
    """800 steps and a large network: the training loss goes on falling, the held-out loss does not."""
    _, log = pg.fit_surrogate(TANK, data="twin", members=1, steps=800, hidden=(128, 128), iterations=600, batch=64, unroll=1, history=4, lr=3e-3)
    assert log["best_iteration"][0] < 600 and log["loss"][-1] < log["heldout_loss"]


def test_a_longer_fit_predicts_better_than_no_change():
    sur, log = pg.fit_surrogate(PENDULUM, data="twin", members=1, steps=6400, hidden=(64,), iterations=1500, batch=64, unroll=2, history=1)
    assert log["loss"][-1] < 0.2 * log["loss"][0]
    r = pg.check_surrogate(PENDULUM, sur, episodes=16, horizons=(1, 5))["inside"]
    assert r["surrogate"][5]["error"] < 0.3 * r["no change"][5]["error"]


@pytest.mark.parametrize("env, data, kind, algo", [(TANK, "twin", "mlp", "ppo"), (TANK, "twin", "mlp", "shac"), (TANK, "twin", "mlp", "cem"), (TANK, "plant", "residual", "mppi"),
                                                   (PENDULUM, "plant", "residual", "sac"), (PENDULUM, "plant", "residual", "td3")])
def test_learners_and_planners_run_in_a_surrogate(env, data, kind, algo):
    sur = fitted(env, data, kind)
    steps = {} if algo in ("cem", "mppi") else {"steps": 256}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        policy, log = pg.learn(env, algo, model=sur, **steps, **SIZE[algo])
    assert (log["plant_steps"], log["twin_steps"], log["fit_id"]) == (sur.info["plant_steps"], sur.info["twin_steps"], sur.info["fit_id"])
    assert log["fit_time_s"] == sur.info["fit_time_s"] and 0 <= log["range_check"]["share_outside"] <= 1
    assert log["surrogate_steps"] == steps.get("steps", 0) and (steps or log["surrogate_steps_per_decision"] > 0)
    assert np.isfinite(pg.evaluate(env, policy, seed=1, episodes=2, max_steps=5)["return_mean"])


def test_without_a_model_nothing_changes():
    """The same policy and the same log as a run that never heard of surrogates (0.2.0), and no surrogate code is reached."""
    policy, log = pg.learn(TANK, "shac", steps=64, **SHAC)
    assert set(log) == {"env", "algo", "seed", "on", "gamma", "plant_steps", "twin_steps", "nonfinite_updates", "wall_time_s", "curves"}
    again, _ = pg.learn(TANK, "shac", steps=64, model=None, **SHAC)
    s = [pg.evaluate(TANK, p, episodes=2, max_steps=10)["returns"] for p in (policy, again)]
    assert np.array_equal(*s)
    source = ast.parse(inspect.getsource(pg.learn))
    guarded = [n for n in ast.walk(source) if isinstance(n, ast.If) and any(isinstance(m, ast.Name) and m.id == "model" for m in ast.walk(n.test))]
    inside = {id(m) for n in guarded for m in ast.walk(n)}
    assert all(id(n) in inside for n in ast.walk(source) if isinstance(n, ast.Name) and n.id == "model")


def test_combinations_that_cannot_work_say_why():
    own = pg.Surrogate(PENDULUM, lambda p, s, a, k: (s, jnp.zeros(3), 0.0, False), {"w": jnp.zeros(1)}, reset=lambda p, k: (jnp.zeros(3), jnp.zeros(3)))
    for kw, why in ((dict(data="twin", kind="residual"), "plant"), (dict(data=None), "physics_loss"), (dict(data="plant", kind=own), "sealed"), (dict(trust=2.0, members=1), "ensemble"),
                    (dict(policy="nobody"), "controller"), (dict(kind="gp"), "kind"), (dict(steps=8), "short")):
        with pytest.raises(ValueError, match=why):
            pg.fit_surrogate(PENDULUM, **{**FIT, **kw})
    sur = fitted(PENDULUM, "plant", "residual")
    for algo, why in (("ppo_twin", "algo='ppo'"), ("mbpo", "own model"), ("shac", "")):
        if why:
            with pytest.raises(ValueError, match=why):
                pg.learn(PENDULUM, algo, model=sur, steps=64)
    with pytest.raises(ValueError, match="stands for"):
        pg.learn(TANK, "sac", model=sur, steps=64)
    with pytest.raises(ValueError, match="particles"):
        pg.learn(PENDULUM, "cem", model=sur, **dict(PLAN, particles=1))
    with pytest.raises(ValueError, match="logit"):                                  # a flag has no gradient
        pg.learn(PENDULUM, "shac", model=own, steps=64, **SHAC)


def test_scores_never_come_from_a_surrogate():
    sur = fitted(PENDULUM, "plant", "residual")
    env = S.SurrogateEnv(sur, make_pair(PENDULUM))
    with pytest.raises(ValueError, match="plant"):
        pg.evaluate(env, pg.baselines(PENDULUM)["random"])


def test_store_and_read_back(tmp_path):
    sur = fitted(TANK, "plant", "residual")
    sur.save(tmp_path / "tank.npz")
    new = pg.Surrogate.load(tmp_path / "tank.npz")
    assert same(sur.params, new.params) and same(sur.scales, new.scales) and new.info == sur.info
    pair, a = make_pair(TANK), {"valve": jnp.float32(0.3), "measure": jnp.int32(0)}

    def play(s):
        env = S.SurrogateEnv(s, pair)
        p = env.sample_params(KEY)
        return env.step(env.reset(KEY, p)[0], a, KEY, p)
    assert same(play(sur), play(new))


# ---- a network of one's own -------------------------------------------------------------------------------
def _pendulum_step(params, state, action, key):
    """The equations of the pendulum with a wrong acceleration that `params` can put right."""
    s, p = state
    w = s.theta_dot + 0.05 * (params["a"] * jnp.sin(s.theta) + params["b"] * action[0])
    s = s._replace(theta=s.theta + 0.05 * w, theta_dot=w, t=s.t + 1)
    obs = jnp.stack([jnp.cos(s.theta), jnp.sin(s.theta), w])
    return TwinState(s, p), obs, -(jnp.square(state.env_state.theta) + 0.1 * jnp.square(w)), jnp.float32(-1.0)


def _pendulum_equations(state, action, new):
    return (new.env_state.theta_dot - state.env_state.theta_dot) / 0.05 - 15.0 * jnp.sin(state.env_state.theta) - 3.0 * action[0]


def _points(key):
    k1, k2 = jax.random.split(key)
    env = make(PENDULUM)
    p = env.default_params()
    return TwinState(env.reset(k1, p)[0], p), jax.random.uniform(k2, (1,), minval=-2.0, maxval=2.0)


def test_own_network_is_fitted_by_its_equations_alone(tmp_path):
    init = lambda key: {"a": 10.0 + jax.random.normal(key), "b": jnp.float32(1.0)}
    mine = pg.Surrogate(PENDULUM, _pendulum_step, init, physics_loss=_pendulum_equations)
    sur, log = pg.fit_surrogate(PENDULUM, kind=mine, data=None, collocation=_points, members=2, iterations=2000, batch=64, lr=0.05)
    assert log["plant_steps"] == log["twin_steps"] == 0
    np.testing.assert_allclose(sur.params["a"], 15.0, atol=0.05)
    np.testing.assert_allclose(sur.params["b"], 3.0, atol=0.05)
    _, log = pg.learn(PENDULUM, "shac", model=sur, steps=64, **SHAC)
    assert log["surrogate_steps"] == 64
    pg.learn(PENDULUM, "cem", model=sur, **PLAN)                                       # its state is that of the twin, found from the readings
    sur.save(tmp_path / "own.npz")
    with pytest.raises(ValueError, match="like"):
        pg.Surrogate.load(tmp_path / "own.npz")
    assert same(pg.Surrogate.load(tmp_path / "own.npz", like=mine).params, sur.params)


def test_own_network_with_a_state_of_its_own_learns_from_plant_data():
    def step(params, state, action, key):
        new = state + params["w"] @ jnp.concatenate([state, action])
        return new, new, -jnp.sum(jnp.square(new)), jnp.float32(-1.0)
    mine = pg.Surrogate(PENDULUM, step, lambda key: {"w": 0.01 * jax.random.normal(key, (3, 4))}, reset=lambda p, key: (jnp.asarray([-1.0, 0.0, 0.0]),) * 2,
                        encode=lambda p, readings, actions: readings[-1])
    sur, log = pg.fit_surrogate(PENDULUM, kind=mine, data="plant", **{**FIT, "iterations": 300, "lr": 0.02})
    assert log["plant_steps"] == 1600 and log["loss"][-1] < 0.8 * log["loss"][0]
    pg.learn(PENDULUM, "mppi", model=sur, **PLAN)


def test_shac_refuses_gradients_that_are_not_finite():
    def step(params, state, action, key):
        s, o, r, term = _pendulum_step(params, state, action, key)
        return s, o, r + jnp.sqrt(jnp.abs(action[0]) * 0.0), term
    sur = pg.Surrogate(PENDULUM, step, {"a": jnp.float32(15.0), "b": jnp.float32(3.0)})
    with pytest.raises(ValueError, match="NaN"):
        pg.learn(PENDULUM, "shac", model=sur, steps=64, **SHAC)


# ---- data ---------------------------------------------------------------------------------------------------
def test_mixture_of_policies_gives_each_its_share():
    pair, cfg = make_pair(TANK), S.SurrogateConfig(noise=0.0)
    mem, act = S._behaviour(TANK, {"random": 0.5, "rule": 0.5}, cfg, 8)(pair.twin)
    _, obs = jax.vmap(pair.plant.reset)(jax.random.split(KEY, 8))
    u = act(mem, obs, jnp.ones(8, bool), KEY)[0]
    rule = pg.baselines(TANK)["rule"].apply(None, (), obs, jnp.ones(8, bool), KEY)[0]
    same_as_rule = np.isclose(np.asarray(jax.vmap(pair.twin.decode)(u)["valve"]), np.asarray(rule["valve"]))
    assert same_as_rule[4:].all() and not same_as_rule[:4].any()


def test_window_repeats_the_first_reading_of_the_episode():
    pair = make_pair(TANK)
    task = S._Task(pair)
    rec = S._record(task, "plant", S._behaviour(TANK, "random", S.SurrogateConfig(), 4), 4, 210, KEY)
    i, n = np.argwhere(np.asarray(rec.start) > 0)[0]                                      # first step of a second episode
    w = S._window(rec, i, n, 3)
    assert same(w.obs, np.tile(rec.obs[i, n], (3, 1))) and not np.any(w.act)
    w = S._window(rec, i + 1, n, 3)
    assert same(w.obs[-1], rec.obs[i + 1, n]) and same(w.act[-1], rec.act[i, n]) and not np.any(w.act[0])


# ---- the plant stays sealed ----------------------------------------------------------------------------------
class _Decoy(Wrapper):
    """The plant with other hidden numbers in its state wherever they do not change the readings of the recorded steps."""

    def step(self, state, action, key, params):
        s, o, r, d, info = self.env.step(state, action, key, params)
        return s, o, r, d, dict(info, level=jnp.float32(1e6), secret=s)


def test_fit_sees_the_public_stream_only(monkeypatch):
    base = fitted(TANK, "plant", "residual")
    original = S.make_pair

    def other(name, **kw):
        pair = original(name, **kw)
        env = make(name)
        return pair._replace(plant=Plant(ContinuousAction(_Decoy(env)), env.sample_params))
    monkeypatch.setattr(S, "make_pair", other)
    assert same(pg.fit_surrogate(TANK, data="plant", kind="residual", **FIT)[0].params, base.params)
    names = {n.id for n in ast.walk(ast.parse(inspect.getsource(S))) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(ast.parse(inspect.getsource(S))) if isinstance(n, ast.Attribute)}
    assert not names & {"scored_step", "_scored", "_payload_do_not_touch", "unwrap_state", "privileged", "unwrapped", "_sample", "_venv"}
    pair = original(TANK)
    assert isinstance(pair.plant.reset(KEY)[0], Sealed)


@pytest.mark.parametrize("algo", ["sac", "cem"])
def test_actions_do_not_depend_on_rewards_or_info_of_the_plant(algo):
    sur = fitted(TANK, "twin", "mlp") if algo == "cem" else fitted(TANK, "plant", "residual")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        policy, _ = pg.learn(TANK, algo, model=sur, **({} if algo == "cem" else {"steps": 128}), **SIZE[algo])
    env = make(TANK)
    assert_feedback_ignored(env, lambda e: rollout(e, env.default_params(), policy, KEY, 5, 2)[0].action)


# ---- trust, range, check ----------------------------------------------------------------------------------------
def test_trust_ends_the_episode_and_charges_the_rest():
    sur, _ = pg.fit_surrogate(PENDULUM, data="twin", trust=1e-9, **FIT)                      # nothing is trusted
    pair = make_pair(PENDULUM)
    env = S.SurrogateEnv(sur, pair)
    p = env.sample_params(KEY)
    _, _, r, done, info = env.step(env.reset(KEY, p)[0], jnp.zeros(1), KEY, p)
    worst, g = float(sur.scales["reward_min"]), pair.gamma
    assert bool(done) and not bool(info["truncated"])
    assert math.isclose(float(r), worst * (1 - g ** 200) / (1 - g), rel_tol=1e-3)
    sur.trust = 1e9                                                                            # everything is
    assert not bool(env.step(env.reset(KEY, p)[0], jnp.zeros(1), KEY, p)[3])


def test_failures_come_as_often_as_the_network_predicts():
    def step(params, state, action, key):
        return state, jnp.zeros(3), 0.0, jnp.log(0.1 / 0.9)
    env = S.SurrogateEnv(pg.Surrogate(PENDULUM, step, {"none": jnp.zeros(1)}), make_pair(PENDULUM))
    p = env.sample_params(KEY)
    s, _ = env.reset(KEY, p)
    done = jax.vmap(lambda k: env.step(s, jnp.zeros(1), k, p)[3])(jax.random.split(KEY, 4000))
    assert abs(float(done.mean()) - 0.1) < 0.02


def test_a_policy_outside_the_data_is_reported():
    sur, _ = pg.fit_surrogate(PENDULUM, data="twin", **FIT)
    pair = sur.attach(make_pair(PENDULUM), "ppo")
    sur.scales["data_max"] = sur.scales["data_max"].at[2].set(-5.0)                           # as if no such speed had been recorded
    with pytest.warns(UserWarning, match="leaves the range"):
        out = sur.range_check(pg.baselines(PENDULUM)["random"], pair, episodes=4, steps=20)
    assert out["share_outside"] > 0.05 and out["steps"] == 80                             # none of them ends early: the data have no such end


def test_check_compares_with_the_twin_and_counts_plant_steps():
    r = pg.check_surrogate(TANK, fitted(TANK, "plant", "residual"), episodes=4, horizons=(1, 5))
    assert (r["plant_steps"], r["twin_steps"]) == (2 * 4 * 200, 0)
    for where in ("inside", "outside"):
        assert set(r[where]) == {"surrogate", "twin", "no change"}
        x = r[where]["surrogate"][5]
        assert x["starts"] == x["failures"] + x["clean"] == 64 and 0 <= x["missed"] <= x["failures"]
    assert "no change" in str(r)
    r = pg.check_surrogate(TANK, fitted(TANK, "twin", "mlp"), episodes=4, horizons=(1,))
    assert (r["plant_steps"], r["twin_steps"]) == (0, 1600) and "twin" not in r["inside"]


def test_the_twin_as_its_own_surrogate_has_no_error():
    """The check itself: a surrogate that is the simulator must come out with zero error and no missed failure."""
    pair = make_pair(PENDULUM)

    def step(params, state, action, key):
        s, o, r, d, info = pair.twin.env.step(state.env_state, action, key, state.params)
        return TwinState(s, state.params), o, r, False
    r = pg.check_surrogate(PENDULUM, pg.Surrogate(PENDULUM, step, {"none": jnp.zeros(1)}), against="twin", episodes=4)
    assert r["inside"]["surrogate"][20]["error"] < 1e-3 and r["outside"]["surrogate"][20]["error"] < 1e-3
    assert r["inside"]["no change"][20]["error"] > 0.1


def test_check_leaves_out_episodes_the_simulator_cannot_do(monkeypatch):
    sur, record = fitted(TANK, "twin", "mlp"), S._record

    def broken(*a, **kw):
        rec = record(*a, **kw)
        return rec._replace(reward=rec.reward.at[3, 1].set(jnp.nan))
    monkeypatch.setattr(S, "_record", broken)
    r = pg.check_surrogate(TANK, sur, episodes=4, horizons=(1,))
    assert r["outside"]["surrogate"][1]["starts"] == 48
    assert r["outside_dropped"] == 1 and np.isfinite(r["outside"]["surrogate"][1]["reward_error"]) and "left out: 2" in str(r)


def test_planner_uses_every_member_for_every_candidate():
    sur = fitted(TANK, "twin", "mlp")
    pair = sur.attach(make_pair(TANK), "cem")
    est = planners._state_source(pair, planners.Config())[0]
    _, obs = pair.plant.reset(KEY)
    states = est.ensemble(est.start(KEY, obs)[0], KEY, 4)
    assert np.asarray(states.member).tolist() == [0, 1, 0, 1]


def test_collection_resets_policy_memory():
    def act(_, carry, obs, first, key):
        return carry, carry + 1
    policy = pg.Policy(act, lambda n: jnp.zeros((n, 1)))
    mem, choose = S._behaviour(PENDULUM, policy, S.SurrogateConfig(noise=0), 2)(make_pair(PENDULUM).twin)
    _, mem = choose(mem, None, jnp.ones(2, bool), KEY)
    u, _ = choose(mem, None, jnp.array([True, False]), jax.random.PRNGKey(1))
    np.testing.assert_allclose(u[:, 0], [0, 0.5])


def test_validation_extremes_do_not_set_training_scales(monkeypatch):
    def record(*args, **kwargs):
        o = jnp.zeros((4, 4, 3))
        flags = jnp.zeros((4, 4), bool)
        return S.Data(o, jnp.zeros((4, 4, 1)), jnp.tile(jnp.arange(4.0), (4, 1)), flags,
                      flags, jnp.zeros((4, 4, 0), bool), o, jnp.zeros((4, 4), jnp.int32))
    monkeypatch.setattr(S, "_record", record)
    monkeypatch.setattr(jax.random, "permutation", lambda k, n: jnp.arange(n))
    sur, _ = pg.fit_surrogate(PENDULUM, steps=16, unroll=1, members=1, hidden=(4,), iterations=1, batch=2)
    assert float(sur.scales["reward_min"]) == 1.0
    assert float(sur.scales["reward_mean"]) == 2.0


def test_residual_runs_at_nominal_and_preserves_time():
    sur = fitted(PENDULUM, "plant", "residual")
    pair = make_pair(PENDULUM)
    env = S.SurrogateEnv(sur, pair)
    p = env.sample_params(KEY)
    assert same(p.twin, planners.nominal_params(pair))
    state = env.reset(KEY, p)[0]
    new = env.step(state, jnp.zeros(1), KEY, p)[0]
    assert new.inner[0].env_state.t == new.t == 1


def test_nonfinite_sensor_is_visible_to_data_checks():
    task = S._Task(make_pair(PENDULUM))
    assert not jnp.isfinite(task.flat(jnp.array([1.0, 0.0, jnp.nan]))).all()


def test_check_draws_failures_and_freezes_predictions():
    def step(params, state, action, key):
        return state, jnp.zeros(3), 1.0, jnp.float32(0.0)  # probability 1/2
    sur = pg.Surrogate(PENDULUM, step, {"w": 1.0})
    report = pg.check_surrogate(PENDULUM, sur, episodes=8, horizons=(1, 20))
    rows = report["inside"]["surrogate"]
    assert 30 < rows[1]["false_alarms"] < 100
    assert rows[20]["false_alarms"] > 120


def test_loading_like_checks_more_than_shapes(tmp_path):
    weights = {"a": 1.0, "b": 2.0}
    path = tmp_path / "weights.npz"
    pg.Surrogate(PENDULUM, _pendulum_step, weights).save(path)
    with pytest.raises(ValueError, match="history"):
        pg.Surrogate.load(path, like=pg.Surrogate(PENDULUM, _pendulum_step, weights, history=2))


def test_range_tracks_the_member_actually_used():
    def step(theta, s, a, key):
        return s, jnp.array([1.0, 0.0, theta]), 0.0, False
    sur = pg.Surrogate(PENDULUM, step, 0.0)
    sur.params = jnp.array([0.0, 5.0])
    sur.scales = dict(step_std=jnp.ones(3), data_min=-jnp.ones(3), data_max=jnp.ones(3), spread_q99=10.0)
    assert not sur.outside((), jnp.zeros(1), KEY, 0)[0]
    assert sur.outside((), jnp.zeros(1), KEY, 1)[0]

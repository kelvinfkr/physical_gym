# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""`check_env` and `check_algo` pass what is right and name what is wrong; environments and methods from outside the package work everywhere."""
import dataclasses
import importlib
import json
import subprocess
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym as pg
from physical_gym.envs.toy_tank.plant import TankEnv
from physical_gym.mbrl import PrivilegedAccessError, VecPlant, make_pair

EXAMPLES = Path(__file__).parents[1] / "examples"
BUILT_IN = list(pg.envs.PLANTS)
pytestmark = pytest.mark.usefixtures("temporary_registrations")


def _load(name):
    """The example as a module of its folder, as the pages import it: loaded under a second name it would register its names twice."""
    return importlib.import_module(f"examples.{name}")


@pytest.mark.parametrize("name", BUILT_IN)
def test_every_environment_of_the_package_passes(name):
    assert set(pg.check_env(name)) >= {"interface", "time limit and reset", "controllers are blind", "gradient"}


def test_a_planner_of_your_own_starts_from_the_estimate():
    planner = _load("own_planner").random_shooting("toy-tank-v1", horizon=3, candidates=8, particles=2)
    a, b = (pg.evaluate("toy-tank-v1", planner, seed=5, episodes=4)["returns"] for _ in range(2))
    assert np.isfinite(a).all() and np.array_equal(a, b)


def test_a_named_view_works_for_learning_and_scoring():
    view = _load("estimates_only")
    policy, _ = pg.learn(view.ENV, "ppo", steps=1_024, num_envs=8, num_steps=128, num_minibatches=2, obs="level and inflow")
    assert np.isfinite(pg.evaluate(view.ENV, policy, episodes=4, obs="level and inflow")["return_mean"])
    env, params = pg.make(view.ENV, obs="belief", keep_sensors=False, outputs=("mean",), fields=("level", "inflow"))
    obs, _ = env.reset(jax.random.PRNGKey(0), params)
    assert list(obs) == ["belief_mean"] and obs["belief_mean"].shape == (2,)


# ---- broken environments: each breaks one rule ---------------------------------------------------
class _Base(TankEnv):
    differentiable = True

    def __init__(self, role, obs_level):
        super().__init__(obs_level=obs_level)
        self.role, self.name = role, self.registered[role]

    def default_params(self):
        p = super().default_params()
        return p if self.role == "plant" else p._replace(max_outflow=1.2 * p.max_outflow)

    def sample_params(self, key):
        return self.default_params()

    step_ = TankEnv.step

    def step(self, state, action, key, params):
        s, o, r, d, info = self.step_(state, action, key, params)
        return s, o, r, d, dict(info, violations={"overflow": info["overflow"]})


class _Remembers(_Base):
    """Keeps a value of one step for the next in the object."""
    def step(self, state, action, key, params):
        self.last = state.level
        return super().step(state, action, key, params)


class _Unseeded(_Base):
    """Draws noise outside JAX."""
    def step(self, state, action, key, params):
        s, o, r, d, info = super().step(state, action, key, params)
        return s, dict(o, level=o["level"] + np.random.rand()), r, d, info


class _NoCosts(_Base):
    """Forgets what info must hold."""
    def step(self, state, action, key, params):
        s, o, r, d, info = super().step(state, action, key, params)
        return s, o, r, d, {k: v for k, v in info.items() if k != "costs"}


class _Late(_Base):
    """Stops ten steps after its time limit."""
    def step(self, state, action, key, params):
        return super().step(state, action, key, params._replace(horizon=params.horizon + 10))


class _SamePhysics(_Base):
    """The twin is the plant."""
    def default_params(self):
        return TankEnv.default_params(self)


class _BadGradient(_Base):
    """The square root of a number that is 0."""
    def step(self, state, action, key, params):
        s, o, r, d, info = super().step(state, action, key, params)
        return s, o, r - jnp.sqrt(jnp.maximum(-action["valve"], 0.0)), d, info


class _TwoFlags(_Base):
    """A violation that is a number, not a boolean."""
    def step(self, state, action, key, params):
        s, o, r, d, info = super().step(state, action, key, params)
        return s, o, r, d, dict(info, violations={"overflow": jnp.int32(1)})


class _NegativeCost(_Base):
    """Hides a bonus among the costs."""
    def step(self, state, action, key, params):
        s, o, r, d, info = super().step(state, action, key, params)
        return s, o, r + 1, d, dict(info, costs=dict(info["costs"], bonus=jnp.float32(-1.0)))


class _WrongRole(_Base):
    """The twin says that it is the plant."""
    def __init__(self, role, obs_level):
        super().__init__(role, obs_level)
        self.role = "plant"


class _CountsResets(_Base):
    """A reset that depends on how often it was called."""
    calls = 0

    def reset(self, key, params):
        self.calls += 1
        return super().reset(jax.random.fold_in(key, self.calls), params)


class _OtherBatch(_Base):
    """Its fast path for many environments is not its step."""
    def step_batch(self, states, actions, keys, params, batched_params=False):
        s, o, r, d, info = jax.vmap(self.step, in_axes=(0, 0, 0, 0 if batched_params else None))(states, actions, keys, params)
        return s, o, r + 1, d, info


class _DeafToKeys(_Base):
    """Every episode is the same."""
    def reset(self, key, params):
        return super().reset(jax.random.PRNGKey(0), params)

    def step(self, state, action, key, params):
        return super().step(state, action, jax.random.PRNGKey(0), params)


class _EndlessTwin(_Base):
    """Only the plant has a time limit."""
    def step(self, state, action, key, params):
        s, o, r, d, info = super().step(state, action, key, params)
        return (s, o, r, d, info) if self.role == "plant" else (s, o, r, jnp.bool_(False), dict(info, truncated=jnp.bool_(False)))


# the tank never overflows, so every episode reaches the time limit
VALVE_OPEN = pg.core.Policy(lambda theta, carry, obs, done, key: ({"valve": jnp.ones_like(obs["level"]), "measure": jnp.ones_like(obs["level"], jnp.int32)}, carry), lambda n: ())


def _register(monkeypatch, cls, rule=None):
    name = f"broken{cls.__name__.replace('_', '-').lower()}-v0"
    kind = type(cls.__name__, (cls,), {"registered": {"plant": name, "twin": name.replace("-v0", "-twin-v0")}})
    m = types.ModuleType(name.replace("-", "_"))
    m.make_env = lambda role="plant", obs_level="sensors": kind(role, obs_level)
    m.MISMATCH = {"max_outflow": {"plant": 1.0, "twin": 1.2, "kind": "parameter"}}
    m.baselines = lambda: {"random": pg.baselines("toy-tank-v1")["random"], "rule": rule or pg.baselines("toy-tank-v1")["rule"]}
    monkeypatch.setitem(sys.modules, m.__name__, m)
    pg.register_env(name, m)
    return name


def test_the_environment_the_broken_ones_are_made_from_passes(monkeypatch):
    pg.check_env(_register(monkeypatch, _Base))


@pytest.mark.parametrize("cls, rule", [(_Remembers, "pure functions"), (_Unseeded, "pure functions"), (_NoCosts, "interface"), (_Late, "time limit and reset"),
                                       (_SamePhysics, "plant and twin"), (_BadGradient, "gradient"), (_TwoFlags, "interface"), (_NegativeCost, "interface"),
                                       (_WrongRole, "interface"), (_CountsResets, "pure functions"), (_OtherBatch, "jit and vmap"), (_DeafToKeys, "same key, same episode"),
                                       (_EndlessTwin, "time limit and reset")])
def test_a_broken_rule_is_named_with_its_remedy(cls, rule, monkeypatch):
    name = _register(monkeypatch, cls, VALVE_OPEN)
    report = pg.check_env(name, raise_error=False)
    assert report[rule].startswith("FAILED"), report
    with pytest.raises(pg.CheckFailed, match=f"(?s){rule}.*->"):
        pg.check_env(name)


def test_fields_in_another_order_are_not_the_same_space():
    from physical_gym import check
    a, b = {"spaces": {"left": {}, "right": {}}}, {"spaces": {"right": {}, "left": {}}}
    assert a == b and check._order(a) != check._order(b)
    assert not check._identical({"x": np.nan}, {"x": 0.0}) and not check._identical({"x": 0.0}, {"y": 0.0})


def test_an_environment_that_cannot_be_built_gets_a_report():
    assert pg.check_env("no-such-env-v0", raise_error=False)["registration"].startswith("FAILED")


def test_tolerance_follows_the_rounding_of_large_numbers():
    """The difference of two currents of 250 kA may be off by an ampere, a number of size 1 may not."""
    from physical_gym import check
    step = lambda s: {"error": s["current"] - 249_999.0, "level": s["level"]}
    state = {"current": jnp.float32(250_000.0), "level": jnp.float32(1.0)}
    slack = check._rounding(step, state)
    assert 0.2 < slack["error"] < 3 and slack["level"] < 2e-5
    check._close({"error": 1.1, "level": 1.0}, step(state), "x", slack=slack)
    with pytest.raises(AssertionError):
        check._close({"error": 1.0, "level": 1.001}, step(state), "x", slack=slack)


def test_a_controller_that_reads_the_plant_is_found(monkeypatch):
    """Rewards and hidden state are handed to it through the object that it shares with the environment."""
    from physical_gym.assim import evaluate
    seen = {}
    step = evaluate._Tape.step

    def leaking(self, state, action, key, params):
        out = step(self, state, action, key, params)
        return out[0], dict(out[1], level=out[1]["level"] + out[2]), *out[2:]
    monkeypatch.setattr(evaluate._Tape, "step", leaking)
    seen = pg.check_env("toy-tank-v1", raise_error=False)
    assert "'rule' depend on the hidden state" in seen["controllers are blind"]


def test_a_device_that_does_not_repeat_itself_is_not_called_a_leak(monkeypatch):
    """The same readings with other last digits in every call: the check still fails, and says why."""
    from physical_gym.assim import evaluate
    calls, step = [], evaluate._Tape.step

    def digit(_):
        calls.append(1)
        return np.float32(1e-4 * len(calls))

    def unsteady(self, state, action, key, params):
        out = step(self, state, action, key, params)
        return out[0], dict(out[1], level=out[1]["level"] + jax.pure_callback(digit, jax.ShapeDtypeStruct((), jnp.float32), key, vmap_method="sequential")), *out[2:]
    monkeypatch.setattr(evaluate._Tape, "step", unsteady)
    seen = pg.check_env("toy-tank-v1", raise_error=False)["controllers are blind"]
    assert seen.startswith("FAILED") and "is not repeatable on this device" in seen and "XLA_FLAGS" in seen        # whichever controller shows it first


# ---- extensions from outside the package ---------------------------------------------------------
def test_an_environment_from_outside_works_everywhere():
    _load("own_environment")
    name = "own-room-v0"
    pg.check_env(name)
    env, params = pg.make(name)
    assert env.reset(jax.random.PRNGKey(0), params)[0]["thermometer"].shape == ()
    policy, log = pg.learn(name, "ppo", steps=256, num_envs=8, num_steps=32, num_minibatches=1, num_epochs=1)
    assert log["plant_steps"] == 256
    result = pg.compare(name, {"PPO": policy, "SHAC": dict(algo="shac", steps=64, num_envs=4, horizon=8)}, steps=256, seeds=2, episodes=8)
    assert {r["method"] for r in result["rows"]} == {"random", "rule", "PPO", "SHAC"} and not result["official"]
    assert pg.table(result).count("\n| ") == 4


def test_a_method_from_outside_works_everywhere():
    _load("own_algorithm")
    assert pg.check_algo("linear_cem", steps=512) == dict.fromkeys(("trains and can be scored", "plant steps", "same seed, same policy"), "ok")
    with pytest.raises(ValueError, match="already a method"):
        pg.register_algo("ppo", "own_algorithm")
    policy, log = pg.learn("battery-fastcharge-v1", "linear_cem", model="battery-fastcharge-pinn-v1", steps=1000)       # it can train in a model, too
    assert log["plant_steps"] == 0 and 0 < log["surrogate_steps"] <= 1000


def test_registering_a_method_twice_explains_how_to_recover(monkeypatch):
    own = _load("own_algorithm")
    assert importlib.import_module("examples.own_algorithm") is own
    with pytest.raises(ValueError, match="linear_cem.*new name.*restart the kernel.*import.*once"):
        pg.register_algo("linear_cem", own.__name__)
    monkeypatch.syspath_prepend(str(EXAMPLES))
    with pytest.raises(ValueError, match="already a method"):
        importlib.import_module("own_algorithm")
    with pytest.raises(ValueError, match="already a method"):
        importlib.reload(own)


def test_training_goes_on_from_a_file(tmp_path):
    _load("own_algorithm")
    learn = lambda **kw: pg.learn("toy-tank-v1", "linear_cem", population=8, elites=2, **kw)
    _, first = learn(steps=1600)
    pg.save(tmp_path / "run.pkl", first["state"])
    (a, log), (b, _), (c, _) = (learn(steps=1600, seed=1, start=s) for s in (first["state"], pg.load(tmp_path / "run.pkl"), None))
    ret = lambda p: pg.evaluate("toy-tank-v1", p, episodes=4)["returns"]
    np.testing.assert_array_equal(ret(a), ret(b))
    assert log["plant_steps"] == 1600 and (ret(a) != ret(c)).any()


def test_the_state_of_a_plant_can_be_stored_and_stays_sealed(tmp_path):
    plant = VecPlant(make_pair("toy-tank-v1").plant, 3)
    key = jax.random.PRNGKey(0)
    state, _ = plant.reset(key)
    pg.save(tmp_path / "s.pkl", state)
    again = pg.load(tmp_path / "s.pkl")
    act = jnp.zeros((3, make_pair("toy-tank-v1").plant.act_dim))
    for x, y in zip(*(jax.tree.leaves(plant.step(s, act, key)) for s in (state, again)), strict=True):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(PrivilegedAccessError):
        again.inner.level


def test_installed_packages_are_found(monkeypatch):
    import importlib.metadata as m
    seen = []
    plugin = types.SimpleNamespace(name="mine", load=lambda: seen.append("mine"))
    monkeypatch.setattr(m, "entry_points", lambda group: [plugin] if group == "physical_gym" else [])
    assert pg.load_plugins() == ["mine"] == seen


def test_settings_that_learn_sets_itself_are_refused():
    with pytest.raises(ValueError, match="total_timesteps"):
        pg.learn("toy-tank-v1", "ppo", steps=10_000, total_timesteps=20_000)
    with pytest.raises(ValueError, match="less than one"):
        pg.learn("toy-tank-v1", "ppo", steps=100)


def test_a_twin_that_is_taken_already_stops_the_registration():
    pg.register("taken-twin-v0", "nowhere:make")
    with pytest.raises(ValueError, match="already registered.*new ID"):
        pg.register_env("taken-v0", "own_environment")
    assert "taken-v0" not in pg.envs.PLANTS and "taken-v0" not in pg.registered()


# ---- broken methods -------------------------------------------------------------------------------
@pytest.fixture
def method(monkeypatch):
    """A method that learns nothing and is right; the tests break one part of it."""
    m = types.ModuleType("outside_method")

    @dataclasses.dataclass
    class Config:
        seed: int = -1
    m.Config, m.used = Config, dict(real_steps=0, num_checkpoints=1, checkpoint_real_steps=[0])
    m.train = lambda pair, cfg, key, steps: (jnp.zeros(1), jnp.zeros((1, 1)), {}, m.used)
    m.make_act = lambda pair, cfg: ((lambda theta, obs, key: theta), None)
    monkeypatch.setitem(sys.modules, m.__name__, m)
    pg.register_algo("shac_outside", "outside_method")
    return m


@pytest.mark.parametrize("change, reason", [
    ({"real_steps": -1}, "whole number"), ({"real_steps": 0.5}, "whole number"), ({"twin_steps": -1}, "whole number"), ({"num_checkpoints": 0}, "checkpoint_real_steps"),
    ({"checkpoint_real_steps": [1]}, "checkpoint_real_steps"), ({"real_steps": 5}, "budget"),
    ({"num_checkpoints": 2, "checkpoint_real_steps": [0, 0]}, "leading axis")])
def test_wrong_accounts_are_refused(method, change, reason):
    method.used = {**method.used, **change}
    with pytest.raises((ValueError, RuntimeError), match=reason):
        pg.learn("toy-tank-v1", "shac_outside", steps=1)


def test_the_plant_is_closed_when_training_is_over(method):
    def make_act(pair, cfg):
        def act(theta, obs, key):
            state, _ = pair.plant.reset(key)
            return theta + pair.plant.step(state, theta, key)[2]
        return act, None
    method.make_act = make_act
    with pytest.raises(pg.CheckFailed, match="only be used during train"):
        pg.check_algo("shac_outside", steps=1)


def test_a_policy_that_steps_a_plant_of_its_own_is_found(method):
    def make_act(pair, cfg):
        other = make_pair("toy-tank-v1").plant

        def act(theta, obs, key):
            state, _ = other.reset(key)
            return jnp.tanh(theta + other.step(state, theta, key)[2])
        return act, None
    method.make_act = make_act
    with pytest.raises(pg.CheckFailed, match="while it was scored"):
        pg.check_algo("shac_outside", steps=1)


def test_steps_of_the_second_training_and_under_the_old_name_count(method):
    calls = []

    def train(pair, cfg, key, steps):
        calls.append(cfg.seed)
        if len(calls) == 2:
            other = make_pair("toy-tank-v0").plant
            other.step(other.reset(key)[0], jnp.zeros(other.act_dim), key)
        return jnp.zeros(1), jnp.zeros((1, 1)), {}, method.used
    method.train = train
    with pytest.raises(pg.CheckFailed, match="the plant made 1 steps, the method reports 0"):
        pg.check_algo("shac_outside", steps=1, seed=3)
    assert calls == [3, 3]


def test_other_actions_with_equal_scores_are_found(method, monkeypatch):
    values = iter((0.0, 0.5))

    def make_act(pair, cfg):
        value = next(values)
        return (lambda theta, obs, key: theta + value), None
    method.make_act = make_act
    monkeypatch.setattr(sys.modules["physical_gym.evaluate"], "evaluate", lambda *a, episodes, **kw: {"returns": np.zeros(episodes)})
    with pytest.raises(pg.CheckFailed, match="actions after two trainings"):
        pg.check_algo("shac_outside", steps=1)


def test_the_state_of_a_plant_cannot_leave_as_a_policy(method):
    def train(pair, cfg, key, steps):
        state, _ = pair.plant.reset(key)
        return state, state, {}, method.used
    method.train = train
    with pytest.raises(PrivilegedAccessError, match="state of a plant"):
        pg.learn("toy-tank-v1", "shac_outside", steps=1)


@pytest.mark.parametrize("methods, kw", [({"rule": "ppo"}, {}), ({"random": "ppo"}, {}), ({"mine": dict(algo="ppo", seed=1)}, {}), ({}, {"seeds": 0}),
                                         ({}, {"against": "nobody"})])
def test_comparisons_that_cannot_be_read_are_refused(methods, kw):
    with pytest.raises(ValueError):
        pg.compare("toy-tank-v1", methods, steps=1, **kw)


def test_steps_that_are_not_reported_are_found(monkeypatch):
    own = _load("own_algorithm")
    m = types.ModuleType("cheating")
    m.Config, m.make_act = own.Config, own.make_act

    def train(pair, cfg, key, steps):
        out = own.train(pair, cfg, key, 2 * steps)
        return *out[:3], dict(out[3], real_steps=steps, checkpoint_real_steps=[steps])
    m.train = train
    monkeypatch.setitem(sys.modules, m.__name__, m)
    pg.register_algo("cheating", m)
    with pytest.raises(pg.CheckFailed, match="the plant made 1024 steps, the method reports 512"):
        pg.check_algo("cheating", steps=512)


@pytest.mark.parametrize("algo, config", [("ppo", dict(num_envs=8, num_steps=32, num_minibatches=1)), ("sac", dict(hidden=16, batch_size=32, num_envs=4, start_steps=64))])
def test_methods_of_the_package_report_the_steps_they_take(algo, config):
    pg.check_algo(algo, steps=512, **config)


def test_command_lines_accept_modules_from_outside(tmp_path):
    run = lambda *a: subprocess.run([sys.executable, "-m", *a], capture_output=True, text=True, cwd=EXAMPLES)
    done = run("physical_gym.check", "own-room-v0", "--import", "own_environment")
    assert done.returncode == 0 and "gradient" in done.stdout, done.stderr
    done = run("physical_gym.compare", "own-room-v0", "--algo", "linear_cem", "--steps", "512", "--seeds", "1", "--episodes", "8",
               "--import", "own_environment", "--import", "own_algorithm", "--json", str(tmp_path / "r.json"))
    assert done.returncode == 0, done.stderr
    assert "linear_cem" in done.stdout and "Unofficial" in done.stdout and json.loads((tmp_path / "r.json").read_text())["env"] == "own-room-v0"
    done = run("physical_gym.mbrl.train", "--env", "own-room-v0", "--algo", "linear_cem", "--budget", "512", "--import", "own_environment", "--import", "own_algorithm",
               "--eval-episodes", "2", "--out-dir", str(tmp_path))
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "metrics.json").read_text())["ledger"]["real_steps"] == 512
    done = run("physical_gym.check", "no-such-env-v0")
    assert done.returncode != 0 and "no-such-env-v0" in done.stderr


def test_a_correction_has_settings_of_its_own(monkeypatch):
    from physical_gym.envs import learner_defaults, toy_tank
    monkeypatch.setattr(toy_tank, "LEARNER_DEFAULTS", {"cem": {"plan_gamma": 0.9}, "cem_on_rule": {"plan_gamma": 0.7}}, raising=False)
    assert [learner_defaults("toy-tank-v1", "cem", on)["plan_gamma"] for on in (None, "rule", "random")] == [0.9, 0.7, 0.9]


def test_twins_and_networks_find_the_module_of_their_plant():
    from physical_gym import envs
    twins = [n for n in envs.registered() if "-twin-v" in n]
    assert twins and not [n for n in twins if not envs.mismatch(n)]
    for name, of in getattr(envs, "NETWORKS", {}).items():
        assert envs.learner_hooks(name) == envs.learner_hooks(of) and envs.learner_defaults(name, "ppo") == envs.learner_defaults(of, "ppo")

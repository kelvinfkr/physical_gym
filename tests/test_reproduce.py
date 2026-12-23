# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Run these tests from the repository root."""
import importlib
import json
import os
import pickle
import pkgutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import reproduce
from reproduce import _flags, _rows, choose, score, search, train


@pytest.fixture(autouse=True)
def preserve_flags(monkeypatch):
    monkeypatch.setenv("XLA_FLAGS", os.environ.get("XLA_FLAGS", ""))


def test_imports():
    subprocess.run([sys.executable, "-c", "import sys, physical_gym; assert 'reproduce' not in sys.modules"], check=True)
    subprocess.run([sys.executable, "-c", "import sys; from reproduce import train, score, search, choose; "
                    "assert 'jax' not in sys.modules"], check=True)
    for module in pkgutil.walk_packages(reproduce.__path__, "reproduce."):
        importlib.import_module(module.name)


def table(tmp_path, env, name):
    config = dict(num_envs=1, hidden=8, batch_size=4, buffer_size=32, action_repeat=2,
                  price=1.0, shaping="potential", gamma="alternative")
    row = dict(row=name, obs="sensors", budget=0 if name.endswith("_in_pinn") else 64, kind="learner", config=config,
               policies=[dict(sha256="0123", seeds=[101, 102])])
    path = tmp_path / "rows.json"
    path.write_text(json.dumps(dict(env=env, rows=[row])))
    return ["--rows", str(path), "--env", env]


def test_unknown_row(tmp_path, capsys):
    args = table(tmp_path, "battery-fastcharge-v1", "td3")
    with pytest.raises(SystemExit):
        train.main([*args, "--row", "missing", "--out", str(tmp_path)])
    assert "unknown row 'missing'" in capsys.readouterr().err


@pytest.mark.parametrize("env,name", [
    ("battery-fastcharge-v1", "td3"),
    ("loon-balloon-v2", "td3"),
    pytest.param("rocket-landing-v1", "residual", marks=pytest.mark.skipif(
        os.environ.get("RUN_SLOW") != "1", reason="long episode")),
])
def test_train_score(tmp_path, capsys, env, name):
    from physical_gym.leaderboard.long_runs import digests

    args = [*table(tmp_path, env, name), "--row", name]
    path = train.main([*args, "--seeds", "101", "--steps", "32", "--out", str(tmp_path)])
    log = capsys.readouterr().out
    assert "plant_steps 32 twin_steps 0 model_steps 0" in log
    assert path.name == f"{env}__{name}__sensors__64__32__101.policies.pkl"
    path = path.rename(tmp_path / "renamed.pkl")
    saved = score.saved_policy(path, env)
    assert saved["steps_requested"] == 32 and saved["steps_trained"] == [32]
    assert saved["stop_condition"] == [False]
    assert (saved["env"], saved["policy"], saved["obs"], saved["budget"]) == (env, name, "sensors", 64)
    digest, = digests(saved["params"], 1)
    assert f"Seed 101 SHA-256 {digest}  No comparison. This run used fewer steps." in log
    assert saved["seeds"] == [101]
    assert saved["config"]["action_repeat"] == 2
    against = "rule" if env.startswith("battery-") else str(path)
    episodes = score.main([*args, "--policy", str(path), "--episodes", "2", "--against", against])
    log = capsys.readouterr().out
    assert "Mean paired return difference" in log and "95% interval" in log
    assert "requested 32 steps and trained for 32" in log and "registered allowance of 64" in log
    if against == str(path):
        assert "95% interval [0.0, 0.0]" in log
    assert episodes["return"].shape == (1, 2)
    assert np.isfinite(episodes["return"]).all()


def test_optics_limit(monkeypatch):
    from reproduce.exam.leaderboard import tasks
    from reproduce.exam.leaderboard.tuning.ao import common, learn
    from reproduce.exam.runs import envs      # noqa: F401  # reads load_task when it is first imported: before the replacement below

    sensors = SimpleNamespace(name="adaptive-optics-v1", pair=SimpleNamespace(plant=None),
                              baselines={"rule": 6, "rule_more_tuning": 5})
    monkeypatch.setattr(tasks, "load_task", lambda name: sensors)
    monkeypatch.setattr(learn, "instance_keys", lambda seed, n: np.arange(n))
    monkeypatch.setattr(common, "rollout", lambda plant, rule, keys: dict(stroke_frame=keys < rule, sensor_frame=keys < 1))

    def candidate(count, reward):
        return {"setting": {"n": count}, "return": reward, "violated_episodes": [count, 2560],
                "violation_episode_rate": round(count / 2560, 5)}

    rows = [candidate(26, 10), candidate(25, 8), candidate(20, 6)]
    monkeypatch.setattr(learn, "_stage", lambda *args: rows)
    result = learn.choose(sensors, ("ppo", None), {"rows": rows, "steps": 100})
    assert result["met_limit"] and result["limit"] == 5 / 512
    assert result["best"] == {"n": 25}


def test_choice_at_limit():
    from fractions import Fraction

    from reproduce.exam.runs.confirm import pick

    def candidate(reward, count):
        return {"return": reward, "violated_episodes": [count, 2560], "nonfinite_gradient_runs": 0}

    at_limit = candidate(8.0, 25)
    over = candidate(10.0, 26)
    below = candidate(6.0, 20)
    assert pick([below, over, at_limit], Fraction(5, 512)) is at_limit
    assert pick([over, at_limit, below], Fraction(0)) is below


@pytest.mark.parametrize("command", ["train", "score", "search", "choose"])
def test_command_flags(command, tmp_path, monkeypatch):
    from reproduce._rows import arguments

    args = table(tmp_path, "battery-fastcharge-v1", "td3")
    args += ["--row", "td3", "--policy" if command == "score" else "--out", str(tmp_path)]
    monkeypatch.setenv("JAX_PLATFORMS", "cuda")
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=2 --xla_cpu_enable_fast_math=false")
    monkeypatch.setattr(_flags, "_accepted", lambda flags: True)
    arguments(command, args)
    assert os.environ["XLA_FLAGS"].split() == [
        _flags.DEFAULTS[0], _flags.DEFAULTS[2], "--xla_gpu_autotune_level=2", "--xla_cpu_enable_fast_math=false"]


def test_row_flags(monkeypatch, capsys):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("XLA_FLAGS", "--xla_cpu_enable_fast_math=false")
    row = dict(devices=["GPU"], jax="1", xla_flags=["--xla_gpu_autotune_level=0 --xla_no_such_option=true",
               "--xla_cpu_enable_fast_math=true --xla_force_host_platform_device_count=1"])
    _flags.configure(row)
    assert os.environ["XLA_FLAGS"].split() == ["--xla_force_host_platform_device_count=1", "--xla_cpu_enable_fast_math=false"]
    assert train.report(row, "CPU", "2") == ["card", "JAX version", "XLA_FLAGS"]
    assert "--xla_no_such_option=true" in capsys.readouterr().err


@pytest.mark.parametrize("env,name,budget", [
    ("adaptive-optics-modal14-v1", "shac", 0),
    ("battery-fastcharge-v1", "sysid_mpc", 100),
])
def test_policy_hashes(tmp_path, monkeypatch, capsys, env, name, budget):
    import jax
    from physical_gym.leaderboard.long_runs import digests
    from reproduce.exam.leaderboard import run
    from reproduce.exam.leaderboard.learners import Trained

    seeds = [103, 101, 102]
    if name == "sysid_mpc":
        from reproduce.exam.mbrl.control.battery import BatteryPrior
        params = BatteryPrior(*(np.array(seeds, np.float32) + i for i in range(len(BatteryPrior._fields))))
        config = dict(grid=(20, 3))
    else:
        params = {"a": np.array(seeds, np.float32)[:, None], "b": (np.arange(3, dtype=np.int32),)}
        config = dict(hidden=(16, 16))
    hashes = digests(params, len(seeds))
    row = dict(row=name, obs="sensors", budget=budget, kind="learner", config=config,
               policies=[dict(sha256="unused", seeds=seeds[:2]), dict(seeds=seeds[2:])])
    if name == "sysid_mpc":
        row["policies"][0]["params_sha256"] = [hashes[0], hashes[2]]
    else:
        row["params_sha256"] = [hashes[0], hashes[2], None]
    table_path = tmp_path / "rows.json"
    table_path.write_text(json.dumps(dict(env=env, rows=[row])))
    args = ["--rows", str(table_path), "--env", env, "--row", name, "--out", str(tmp_path)]
    batches = []

    def train_group(task, learner, config, steps, group):
        batches.append(group)
        runs = [Trained(None, jax.tree.map(lambda x: x[seeds.index(s)], params), 0, {}) for s in group]
        return runs, run.settings_from_json(config)

    monkeypatch.setattr(run, "run_learner", train_group)
    learner = SimpleNamespace(name=name, uses_plant=bool(budget), twin_steps=100, defaults=dict(num_envs=2, horizon=4))
    monkeypatch.setattr(train, "load", lambda env, row: (None, learner))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    path = train.main(args)
    assert batches == [[103, 101], [102]]
    assert path.name == f"{env}__{name}__sensors__{budget}.policies.pkl"
    assert not path.with_suffix(".json").exists()
    log = capsys.readouterr().out
    for seed, digest, result in zip(seeds, hashes, ["matches the row", "differs from the row", "the row lists no hash"]):
        assert f"Seed {seed} SHA-256 {digest}  {result}" in log
    saved = score.saved_policy(path, env)
    assert saved["config"] == config and saved["seeds"] == seeds
    assert jax.tree.structure(saved["params"]) == jax.tree.structure(params)
    for actual, expected in zip(jax.tree.leaves(saved["params"]), jax.tree.leaves(params)):
        assert isinstance(actual, np.ndarray) and actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)

    other = tmp_path / "other.pkl"
    other.write_bytes(pickle.dumps(dict(saved, policy="shac_20m", obs="belief", budget=100, config={})))
    relabelled = score.saved_policy(other, env)
    assert relabelled["policy"] == "shac_20m"
    assert digests(relabelled["params"], len(seeds)) == hashes
    with pytest.raises(SystemExit, match="belongs to"):
        score.saved_policy(other, "rocket-landing-v1")

    single = train.main([*args, "--seeds", "101"])
    assert single.name == f"{env}__{name}__sensors__{budget}__100__101.policies.pkl"
    log = capsys.readouterr().out
    assert f"Seed 101 SHA-256 {hashes[1]}  differs from the row" in log
    assert "side by side" in log and "last digits" in log


@pytest.mark.parametrize("env,planner", [("battery-fastcharge-v1", "mppi_on_twin_rule_in_pinn"),
                                         ("tokamak-v2", "mppi_on_lqg_in_pinn")])
def test_network_rows(env, planner):
    from reproduce.exam.leaderboard.learners import benchmark_learners
    from reproduce.exam.runs.learners import SPACES

    methods = benchmark_learners(env)
    assert methods[planner].plans and not methods[planner].uses_plant
    for name in ("ppo_in_pinn", "sac_in_pinn", "shac_in_pinn"):
        assert name in SPACES and not methods[name].uses_plant
        assert methods[name].twin_steps == (1_000_000 if name == "sac_in_pinn" else 4_000_000)
        assert name + "_20m" not in methods


def test_network_rows_exist_wherever_there_is_a_network():
    from reproduce.exam.leaderboard.learners import benchmark_learners
    from reproduce.exam.leaderboard.run import task_for
    from reproduce.exam.runs.pinn import PUBLIC, network_env

    for env in PUBLIC:
        assert "ppo_in_pinn" in benchmark_learners(env)
        twin = task_for(env, "ppo_in_twin", "sensors").pair.twin
        while "env" in twin.__dict__:
            twin = twin.env
        network = network_env(env, twin)
        assert "-pinn-" in network.name
        network.default_params()
    assert not any("_in_pinn" in n for n in benchmark_learners("adaptive-optics-modal14-v1"))


def test_longer_rows_keep_their_own_names():
    from reproduce.exam.leaderboard.learners import benchmark_learners

    rocket = benchmark_learners("rocket-landing-v1")
    assert {"ppo+falling_rate", "ppo+falling_rate_2b", "ppo+all_seeds", "shac_20m+searched_at_length"} <= rocket.keys()


@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="network training")
def test_network_round_trip(tmp_path, capsys):
    args = [*table(tmp_path, "battery-fastcharge-v1", "sac_in_pinn"), "--row", "sac_in_pinn"]
    path = train.main([*args, "--seeds", "101", "--steps", "32", "--out", str(tmp_path)])
    assert "plant_steps 0 twin_steps 0 model_steps 32" in capsys.readouterr().out
    ep = score.main([*args, "--policy", str(path), "--episodes", "2"])
    assert np.isfinite(ep["return"]).all()


def test_paired_episodes(tmp_path, monkeypatch, capsys):
    from physical_gym.leaderboard.stats import diff_ci

    args = table(tmp_path, "battery-fastcharge-v1", "td3")
    first, second = tmp_path / "one.pkl", tmp_path / "two.pkl"
    second.touch()
    returns = {first: np.array([[1, 2, 3], [6, 4, 5]]), second: np.array([[2, 0, 1]])}
    keys_used = []

    def play(env, row, path, keys, **kwargs):
        keys_used.append(keys)
        return {"return": returns[path], "violation_steps": np.zeros_like(returns[path])}

    monkeypatch.setattr(score, "play", play)
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    score.main([*args, "--row", "td3", "--policy", str(first), "--against", str(second), "--episodes", "3"])
    assert len(keys_used) == 2 and keys_used[0] is keys_used[1]
    expected = diff_ci(returns[first], returns[second])
    log = capsys.readouterr().out
    assert f") {expected['mean']}" in log and f"95% interval {expected['ci']}" in log


@pytest.mark.parametrize("name", ["oracle", "oracle_mpc"])
def test_true_state(tmp_path, name):
    path = tmp_path / "table.json"
    row = dict(row=name, obs="sensors", budget=0, kind="controller")
    path.write_text(json.dumps(dict(env="battery-fastcharge-v1", rows=[row])))
    with pytest.raises(SystemExit, match="--obs full"):
        score.main(["--env", "battery-fastcharge-v1", "--row", name, "--rows", str(path)])
    _rows.check_row(dict(row, obs="full"))


@pytest.mark.parametrize("name", ["wiener", "grad_mpc", "rule"])
def test_controller_by_name(monkeypatch, tmp_path, name):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / name
    path.touch()
    controller = dict(row=name, kind="controller", obs="sensors", budget=0, config={"value": 42})
    row, keys = {"obs": "belief"}, object()
    monkeypatch.setattr(score, "play", lambda env, r, p, k, **kw: (r, p, k))
    result = score.reference("env", row, name, keys, [controller])
    assert result[0] is controller and result[1] is None and result[2] is keys
    assert score.reference("env", row, "./" + name, keys, [controller]) == (row, path.relative_to(tmp_path), keys)


def test_hashes_by_seed():
    seeds = [103, 101, 102]
    batch = dict(seeds=seeds[:2], params_sha256=["a", None])
    row = dict(policies=[batch, dict(seeds=[102], params_sha256=["c"])], params_sha256=[None, "b", None])
    assert train.row_hashes(row, seeds) == {103: "a", 101: "b", 102: "c"}
    for hashes in (["x", None, None], ["a", None, None], [], [None, None]):
        with pytest.raises(SystemExit):
            train.row_hashes(dict(row, params_sha256=hashes), seeds)
    with pytest.raises(SystemExit, match="length"):
        train.row_hashes({"policies": [dict(batch, params_sha256=["a"])]}, seeds)
    with pytest.raises(SystemExit, match="Duplicate"):
        _rows.batches({"policies": [batch, dict(seeds=[103])]})


def test_output_guards(tmp_path, monkeypatch):
    for value in ("../row", "a/b", "a\\b", ".", "", "a__b", 42):
        with pytest.raises(SystemExit):
            _rows.check_name(value)
    target = tmp_path / "previous"
    target.write_bytes(b"good")
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(SystemExit, match="symlink"):
        _rows.publish(link, b"new")
    assert link.is_symlink() and target.read_bytes() == b"good"

    def interrupt(temp, dest):
        assert temp.parent == dest.parent and temp.read_bytes() == b"new"
        raise OSError

    monkeypatch.setattr(type(target), "replace", interrupt)
    with pytest.raises(OSError):
        _rows.publish(target, b"new")
    assert target.read_bytes() == b"good" and set(tmp_path.iterdir()) == {target, link}


@pytest.fixture
def fake_jax(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    jax = SimpleNamespace(config=SimpleNamespace(update=lambda *args: None), __version__="1",
                          devices=lambda: [SimpleNamespace(device_kind="CPU")], numpy=np,
                          tree=SimpleNamespace(map=lambda f, *args: f(*args)))
    monkeypatch.setitem(sys.modules, "jax", jax)
    protocol = dict(twin_score_episodes=32, tune_seed=7001)
    monkeypatch.setitem(sys.modules, "physical_gym.leaderboard.protocol", SimpleNamespace(PROTOCOL=protocol))
    run = SimpleNamespace(optics=lambda *args: None)
    monkeypatch.setitem(sys.modules, "reproduce.exam.leaderboard.run", run)
    return run


@pytest.mark.parametrize("name,minimum", [("ppo", 16), ("sysid_mpc", 50), ("ppo_dr", 72), ("shac_in_pinn", 96)])
def test_short_training(fake_jax, tmp_path, monkeypatch, capsys, name, minimum):
    plant = name in ("ppo", "sysid_mpc")
    config = dict(num_envs=8, action_repeat=2) if plant else dict(num_envs=8, num_steps=64, horizon=4, twin_steps=5000)
    if name in ("shac_in_pinn", "sysid_mpc"):
        config["iterations"] = 200
    row = dict(row=name, kind="learner", obs="sensors", config=config, budget=1000 if plant else 0,
               policies=[dict(seeds=[1, 2])])
    path = tmp_path / "table.json"
    path.write_text(json.dumps(dict(env="env", rows=[row])))
    out = tmp_path / "new"
    args = ["--env", "env", "--row", name, "--rows", str(path), "--out", str(out), "--steps"]
    learner = SimpleNamespace(name=name, defaults={}, uses_plant=plant, twin_steps=1000)
    task = SimpleNamespace(pair=SimpleNamespace(episode_steps=2))
    monkeypatch.setattr(train, "load", lambda *args: (task, learner))
    calls = []

    def fit(task, learner, cfg, steps, group):
        calls.append((cfg, steps, group))
        runs = [SimpleNamespace(policy_params=np.array([s]), plant_steps=minimum if plant else 0,
                                twin_steps=minimum if name == "ppo_dr" else 0,
                                model_steps=minimum if name == "shac_in_pinn" else 0,
                                extra={"finite_gradients": 0.95} if s == 1 else {"skipped_updates": 0.005}) for s in group]
        return runs, cfg

    fake_jax.run_learner = fit
    hashes = SimpleNamespace(digests=lambda params, n: ["a"] * n)
    monkeypatch.setitem(sys.modules, "physical_gym.leaderboard.long_runs", hashes)
    with pytest.raises(SystemExit, match=f"--steps {minimum} "):
        train.main([*args, str(minimum - 1)])
    assert not calls and not out.exists()
    policy = train.main([*args, str(minimum + 1)])
    cfg, steps, group = calls[0]
    assert steps == minimum + 1 and group == [1, 2]
    if not plant:
        assert "twin_steps" not in cfg and "iterations" not in cfg
    else:
        assert cfg == config
    assert train.training_config(name, config, 1000, 1000) is config
    saved = score.saved_policy(policy, "env")
    actual = minimum if plant else minimum - 64
    assert saved["steps_trained"] == [actual, actual] and saved["stop_condition"] == [True, False]
    score.report_steps(saved, 1000)
    log = capsys.readouterr().out
    assert "WARNING" in log and f"requested {minimum + 1} steps and trained for {actual}" in log
    assert "registered allowance of 1000" in log
    policy.write_bytes(b"previous")

    def bad_axis(*args):
        raise SystemExit("invalid seed axis")

    hashes.digests = bad_axis
    with pytest.raises(SystemExit, match="seed axis"):
        train.main([*args, str(minimum + 1)])
    assert policy.read_bytes() == b"previous"


def test_the_battery_calibration_has_an_allowance_of_its_own():
    import jax
    from reproduce.exam.mbrl.control import battery
    from reproduce.exam.mbrl.control.battery_sysid import explore

    env = "battery-fastcharge-v1"
    args, row = _rows.arguments("train", ["--env", env, "--row", "sysid_mpc", "--out", "unused"])
    assert row["budget"] == 100_000
    task, learner = _rows.load(env, row)
    steps = _rows.allowance(row, learner)
    assert steps == _rows.CALIBRATION == 1000
    assert explore(task.pair, battery._load(), jax.random.PRNGKey(101), steps)[1] == _rows.CALIBRATION_USED == row["trial_steps"] == 996
    _, _, spec = search.prepare(env, row)              # the registered row can be searched again
    assert spec["trial_steps"] == steps and spec["kind"] == "battery"


def test_search_replay(fake_jax, tmp_path, monkeypatch):
    from reproduce.exam import runs

    name = "ppo_dr_20m+limit+potential"
    args = [*table(tmp_path, "test", name), "--row", name, "--out", str(tmp_path)]
    path = tmp_path / f"test__{name}__sensors__64.search.json"
    row = json.loads((tmp_path / "rows.json").read_text())["rows"][0]
    base = SimpleNamespace(name="ppo_dr", defaults={"shaping": "none"})
    variant = SimpleNamespace(name=name, uses_plant=False, twin_steps=20_000_000)
    methods = SimpleNamespace(VARIANTS={"+limit+potential": {"shaping": "potential"}},
                              benchmark_learners=lambda env: {"ppo_dr": base})
    monkeypatch.setitem(sys.modules, "reproduce.exam.leaderboard.learners", methods)
    monkeypatch.setattr(search, "load", lambda env, row: (None, variant))
    monkeypatch.setattr(runs, "envs", SimpleNamespace(ENVS={"short": "test"}), raising=False)
    monkeypatch.setattr(search, "ranges", lambda env, method: ({"shaping": ("choice", "none", "potential")}, [{}]))

    def trial(i, n):
        return dict(setting={"shaping": "potential" if i % 2 else "none"}, returns=[i] * n, nonfinite_gradient_runs=0)

    def sweep(task, learner, space, env, steps):
        assert learner is base and env == "short" and steps == 20_000_000
        return dict(head=dict(env=env, algo=learner.name, obs="sensors", trial_steps=steps),
                    round1={str(i): trial(i, 2) for i in range(24)}, round2={str(i): trial(i, 4) for i in range(12)})

    def confirm(task, learner, st, env):
        assert learner is base and env == "short"
        assert len(st["round1"]) == 12 and len(st["round2"]) == 6
        assert all(r["setting"]["shaping"] == "potential" for r in st["round1"].values())
        return dict(best={}, limit=0, met_limit=True)

    tune = SimpleNamespace(search=sweep, TUNE_EPISODES=128)
    monkeypatch.setattr(runs, "tune", tune, raising=False)
    monkeypatch.setattr(runs, "confirm", SimpleNamespace(choose=confirm), raising=False)
    search.main(args)
    choose.main(args)
    tune.TUNE_EPISODES = 64
    with pytest.raises(SystemExit, match="inputs"):
        choose.main(args)
    tune.TUNE_EPISODES = 128
    for change in (dict(config={}), dict(trial_steps=4), dict(policies=[dict(seeds=[3])]), dict(budget=1)):
        with pytest.raises(SystemExit, match="different"):
            choose.read_search(path, "test", dict(row, **change))
    st = json.loads(path.read_text())
    assert st["inputs"]["draws"] == [0, sum(map(ord, "ppo_dr"))]
    st["round2"] = {}
    assert not search.valid_records(st, st["inputs"], "sensors")
    path.write_text(json.dumps(st))
    with pytest.raises(SystemExit, match="changed"):
        choose.main(args)
    search.main(args)

    def fail(*args):
        with pytest.raises(SystemExit, match="incomplete"):
            choose.read_search(path, "test", row)
        raise RuntimeError

    tune.search = fail
    with pytest.raises(RuntimeError):
        search.main(args)
    with pytest.raises(SystemExit, match="incomplete"):
        choose.main(args)


def test_search_suffixes():
    assert search.parent("ppo_dr_20m") == "ppo_dr"
    assert search.parent("ppo+limit") == "ppo"
    with pytest.raises(SystemExit, match="longer search.*first 36"):
        search.parent("ppo+best_of_72")
    with pytest.raises(SystemExit, match="no search condition"):
        search.parent("ppo+unknown")


def test_special_search_records():
    optics = dict(kind="optics", trial_steps=200)
    rows = [{"setting": {"stack": 1}, "return": 1, "returns": [1] * n} for n in [2] * 24 + [4] * 12]
    assert search.valid_records(dict(rows=rows, steps=200), optics, "sensors")
    rows[-1]["returns"].pop()
    assert not search.valid_records(dict(rows=rows, steps=200), optics, "sensors")

    battery = dict(kind="battery", trial_steps=1000)
    cfg = dict(grid=[20, 3], replan=5, iterations=2, scenarios=8, margin=0.001, width=0.001, T_margin=0)
    st = dict(rows=[{"setting": cfg, "return": 0}] * 36, calibration_steps=996)
    assert search.valid_records(st, battery, "sensors")
    st["rows"].pop()
    assert not search.valid_records(st, battery, "sensors")


def test_fixed_refinement(monkeypatch):
    from reproduce.exam.runs import tune

    def trials(task, learner, space, settings, n, steps, first):
        return [dict(setting=c, returns=[float(c.get("deterministic", False))] * n,
                     nonfinite_gradient_runs=0) for c in settings]

    monkeypatch.setattr(tune, "trials", trials)
    space, start = search.ranges("tokamak", "shac_on_lqg")
    assert sum(bool(s.get("deterministic")) for s in start) == 3
    task = SimpleNamespace(obs="sensors", gamma={"default": 0.9, "alternative": 0.99})
    learner = SimpleNamespace(name="shac_on_lqg", defaults={"deterministic": False}, uses_plant=False)
    st = tune.search(task, learner, space, "tokamak", 5000)
    assert len(st["round2"]) == 12
    assert all(r["setting"]["deterministic"] for r in st["round2"].values())


LONG = dict(row="ppo", kind="learner", obs="sensors", budget="long", long=dict(steps=1992294400), policies=[dict(seeds=[201])],
            config=dict(hidden_dim=512, init_log_std=0.0, action_repeat=5, history=1, lr=4.51e-4, anneal_lr=False, gae_lambda=0.95, clip_eps=1.2, num_epochs=2, ent_coef=0.0, gamma=0.9995))


def test_long_rows_are_selected_by_name_and_cut_into_whole_pieces(tmp_path):
    from reproduce import long_rocket
    path = tmp_path / "rows.json"
    path.write_text(json.dumps(dict(env="rocket-landing-v1", rows=[LONG])))
    argv = ["--rows", str(path), "--env", "rocket-landing-v1", "--row", "ppo", "--budget", "long", "--out", str(tmp_path)]
    _, row = _rows.arguments("train", argv)
    assert _rows.allowance(row, None) == 19 * long_rocket.unit(row)
    falling = dict(LONG, config=dict(LONG["config"], anneal_lr=True))
    assert 796917760 == 19 * long_rocket.unit(falling)
    with pytest.raises(SystemExit):
        _rows.arguments("search", argv)


@pytest.mark.parametrize("path", sorted((Path(_rows.__file__).parent / "rows").glob("*.json")), ids=lambda p: p.stem)
def test_every_row_has_a_controller_or_a_trainer(path):
    import physical_gym as pg
    from reproduce.exam.leaderboard.learners import benchmark_learners
    table = json.loads(path.read_text())
    learners = benchmark_learners(table["env"])
    known = {*learners, *pg.baselines(table["env"]), "idle", "random", "rule_margin", "rule_within_limit", "oracle", "oracle_mpc"}      # the last four: tuning/battery and score.py
    assert not [r["row"] for r in table["rows"] if r["row"] not in (learners if r["kind"] == "learner" else known)]

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The scoring of the leaderboard, and the way back from the score of every episode to the tables."""
import json
import os
import shutil
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.leaderboard import evaluate, files, protocol as P, stats, summary
from physical_gym.mbrl import make_pair

ENV, SEEDS = "tokamak-v2", P.PROTOCOL["train_seeds"]
SCORES = {"rule": -1300.0, "rule_over_cap": -1200.0, "lqg": -900.0, "twin_mpc": -800.0, "ppo": -1000.0}
NONE = {"tuning": 0, "training": 0}
SEARCH = {"tried_in_all": {"settings": 40, "runs": 80}, "outside_rule": [], "ranges_from": [{"source": "own_earlier_trials", "when": "2026-01-01", "how": "narrower range of learning rates"}]}
OPPONENTS = {"sensors": "twin_mpc", "belief": "twin_mpc"}


def _result(policy, seal="cd" * 32):
    """An invented result, stored as the evaluation stores them."""
    rng = np.random.default_rng(list(SCORES).index(policy))
    budget = 100_000 if policy == "ppo" else 0
    seeds, n = SEEDS if budget else [0], P.n_instances(ENV)
    returns = np.round((SCORES[policy] + 50 * np.sin(np.arange(n)) + rng.normal(0, 5, (len(seeds), n))).astype(np.float32).astype(float), 6)
    steps = np.zeros(returns.shape, int)
    steps[:, :5] = 3                                          # every policy breaks a limit in the same five episodes
    e = {"return": returns, "length": np.full(returns.shape, 2000), "violation_steps": steps, "success": (steps == 0).astype(int),
         "terminated": np.zeros(returns.shape, int), "violation_steps_by_kind": {"coil_current": steps}}
    s = stats.summarize(*(e[k] for k in ("return", "violation_steps", "length", "success", "terminated")), 2000)
    s |= {"violation_per_episode": {"coil_current": float(steps.mean())}, "metrics": {}, "costs_per_episode": {}}
    return {"env": ENV, "policy": policy, "obs": "sensors", "official": True, "opponents": OPPONENTS, "date": "2026-01-01", "protocol_sha256": P.PROTOCOL_SHA256,
            "eval_set_sha256": seal, "paper_set": "test", "horizon": 2000, "train_seeds": seeds, "plant_steps": {**NONE, "training": budget, "budget": budget},
            "twin_steps": NONE, "model_steps": NONE, "tier": "T0", "label": policy, "config": {}, "registered_settings": {"lr": 0.001} if budget else {},
            "policies": [{"sha256": "ab" * 32, "seeds": seeds}] if budget else None, "wall_s": {"training_all_seeds": 1.0}, "summary": s,
            "search": SEARCH if budget else {}, "success_definition": "environment", "device": "test", "episodes": e}


@pytest.fixture(scope="module")
def board(tmp_path_factory):
    """A folder ``leaderboard`` with invented scores."""
    d, rows, planned = tmp_path_factory.mktemp("leaderboard"), [], []
    for policy in SCORES:
        r = _result(policy)
        cell = {"env": ENV, "policy": policy, "obs": "sensors", "budget": r["plant_steps"]["budget"]}
        files.write(files.result_path(d / "results", ENV, policy, cell["budget"], "sensors"), r)
        rows.append({**cell, "config": r["registered_settings"], "policies": r["policies"], "design_access": "plant_model"})
        planned.append(cell)
    lost = {"env": ENV, "policy": "sac", "obs": "sensors", "budget": 100_000}
    for name, text in {"evaluation_set.json": {"name": "test", "sha256": "cd" * 32}, "planned_rows.json": {"rows": [*planned, lost]}, "opponents.json": {"opponents": {ENV: OPPONENTS}},
                       "registered_rows.json": {"rows": rows, "not_run": [{**lost, "reason": "not finished"}]}, "headroom.json": {}}.items():
        (d / name).write_text(json.dumps(text))
    return d


def _recompute(board, *args):
    p = subprocess.run([sys.executable, "-m", "physical_gym.leaderboard.recompute", *map(str, args)], capture_output=True, encoding="utf-8",
                       env={**os.environ, "PHYSICAL_GYM_LEADERBOARD": str(board), "JAX_PLATFORMS": "cpu"})
    return p.returncode, p.stdout + p.stderr


def test_tables_follow_from_the_episodes_and_every_change_is_found(board, tmp_path):
    code, text = _recompute(board, "--out", tmp_path)
    assert code == 0 and "all numbers, first places and marks agree" in text, text
    page = json.loads((tmp_path / "SUMMARY.json").read_text())
    cells = {c["method"]: c for c in page["cells"] if c["env"] == ENV and c["budget"] == 100_000 and c["obs"] == "sensors"}
    assert cells["twin_mpc"]["shares_first"] and not cells["ppo"]["shares_first"] and cells["ppo"]["minus_baseline"]["ci"][1] < 0
    assert cells["ppo"]["beats_rule"] and cells["ppo"]["beats_classics"] is False and cells["sac"]["reason"] == "not finished"
    assert cells["ppo"]["over_because"] == "ac" and not cells["lqg"]["over_because"] and page["marks"]["c"]      # 40 settings, and a range drawn up after its own trials
    assert "PPO" in (tmp_path / "PAPER_TABLES.en.md").read_text(encoding="utf-8") and (tmp_path / "PAPER_TABLES.zh.md").exists()
    table = board / "LEADERBOARD.json"
    table.write_text(json.dumps(page))
    assert _recompute(board)[0] == 0

    def spoiled(path, change, says):
        old = path.read_bytes()
        change(path)
        code, text = _recompute(board)
        path.write_bytes(old)
        assert code and says in text, text

    def one_episode(path):
        with np.load(path) as z:
            x = dict(z)
        x["return"][3, 7] += 1.0
        np.savez_compressed(path, **x)

    def edit(old, new):
        def change(path):
            text = path.read_text()
            assert old in text
            path.write_text(text.replace(old, new, 1))
        return change
    ppo = files.result_path(board / "results", ENV, "ppo", 100_000, "sensors")
    spoiled(ppo.with_suffix(".npz"), one_episode, "ppo sensors 100000: .return_per_seed[3]")
    spoiled(board / "registered_rows.json", edit('"lr": 0.001', '"lr": 0.002'), "ppo sensors 100000: settings.lr")
    spoiled(board / "registered_rows.json", edit("abab", "cdab"), "other policies than the registered ones")
    spoiled(board / "registered_rows.json", edit('"not finished"', '""'), "no score or reason")
    spoiled(ppo, edit('"settings": 40', '"settings": -1'), "invalid counts")
    spoiled(table, edit('"shares_first": true', '"shares_first": false'), "shares_first")
    spoiled(ppo, edit(P.PROTOCOL_SHA256, "0" * 64), "not an official result of the current protocol")


def test_rows_that_are_still_being_scored_are_no_error(board, tmp_path):
    d = tmp_path / "leaderboard"
    shutil.copytree(board, d)
    _recompute(d, "--out", tmp_path / "all")
    row, ppo, table = f"{ENV} ppo sensors 100000", files.result_path(d / "results", ENV, "ppo", 100_000, "sensors"), d / "LEADERBOARD.json"
    for f in (ppo, ppo.with_suffix(".npz")):
        f.unlink()
    table.unlink(missing_ok=True)
    code, text = _recompute(d)
    assert code and "ppo" in text                                                               # a row without a score and without a word about it
    page = json.loads((tmp_path / "all/SUMMARY.json").read_text())
    table.write_text(json.dumps({**page, "still_to_play": [row]}))
    _recompute(d, "--out", tmp_path / "part")                                                   # the marks without this row
    page = json.loads((tmp_path / "part/SUMMARY.json").read_text())
    assert page["still_to_play"] == [row] and row in (tmp_path / "part/PAPER_TABLES.en.md").read_text(encoding="utf-8")
    for c in page["cells"]:
        if (c["env"], c["method"], c["obs"], c["budget"]) == (ENV, "ppo", "sensors", 100_000):
            c["reason"] = "still being played"
    table.write_text(json.dumps(page))
    code, text = _recompute(d)
    assert code == 0 and "1 rows are still being scored and come with the next version" in text, text
    table.write_text(json.dumps({**page, "still_to_play": [row, f"{ENV} lqg sensors 0"]}))
    code, text = _recompute(d)
    assert code and "lqg sensors 0: said to be still being scored" in text


def test_without_results_the_command_says_so(tmp_path):
    code, text = _recompute(tmp_path)
    assert code == 2 and "No official results" in text


@pytest.mark.skipif(not files.RESULTS.is_dir(), reason="no official results yet")
def test_the_published_tables_follow_from_the_published_episodes():
    code, text = _recompute(files.DATA)
    assert code == 0, text


def test_episodes_survive_storing(tmp_path):
    r = _result("ppo")
    files.write(tmp_path / "a.json", r)
    again = files.read(tmp_path / "a.json")
    assert again["summary"] == r["summary"]
    for k in ("return", "length", "violation_steps"):
        np.testing.assert_array_equal(again["episodes"][k], r["episodes"][k])


def test_intervals_resample_seeds_and_instances():
    lo, hi = stats.mean_ci(np.repeat([[0.0], [1.0], [2.0], [3.0], [4.0]], 50, 1))["ci"]          # all variance lies between the seeds
    assert lo < 1.2 and hi > 2.8
    hard = np.random.default_rng(1).normal(0, 100, 64)                                            # a pair shares the difficulty of its instances
    d = stats.diff_ci(np.tile(hard + 1.0, (5, 1)), hard[None])
    np.testing.assert_allclose([d["mean"], *d["ci"]], 1.0, atol=1e-9)
    assert stats.worst_ci(np.arange(100.0)[None])["mean"] == 2.0


def test_the_limit_on_violations_is_that_of_the_most_careful_rule():
    rate = {"rule": 0.05, "rule_over_cap": 0.02}
    at = lambda p, o: {"summary": {"violation_episode_rate": {"mean": rate[p]}}} if p in rate else None      # noqa: E731
    assert summary.violation_limit(at, ENV) == 0.02


def test_scored_episodes_are_whole_and_repeat():
    pair = make_pair("toy-tank-v1")
    keys = P.instance_keys(P.PROTOCOL["dev_seed"], 16)
    policy = lambda key, obs: jnp.ones((16, pair.plant.act_dim))                                  # noqa: E731
    e, again = (evaluate.run_episodes(pair.plant, policy, None, keys, pair.episode_steps, pair.violations) for _ in range(2))
    assert e["return"].shape == (1, 16) and np.isfinite(e["return"]).all() and (e["length"] >= 1).all()
    assert (e["violation_steps"] <= e["length"]).all()
    jax.tree.map(np.testing.assert_array_equal, e, again)


def test_an_episode_that_uses_the_whole_time_did_not_end_early():
    s = stats.summarize([[1.0, 2.0, 3.0]], [[0, 0, 0]], [[330, 200, 330]], [[0, 1, 0]], [[1, 1, 0]], 330)
    assert np.isclose(s["early_termination_rate"]["mean"], 1 / 3)


def test_the_comparison_with_the_published_table_goes_both_ways():
    from copy import deepcopy

    from physical_gym.leaderboard.recompute import published
    cell = {"env": ENV, "method": "ppo", "obs": "sensors", "budget": 100_000, "status": "run", "any_budget": False, "return": {"mean": -5.0}, "normalized_return": None}
    page = {"main_budget": 100_000, "protocol": {"instances": {ENV: 256, "unused-v1": 128}}, "comparisons": [{"env": ENV, "budget": 100_000, "violation_limit": 0.0}],
            "cells": [cell, {**cell, "method": "rule", "any_budget": True}, {**cell, "method": "rule", "budget": 1000, "any_budget": True}],
            "long_runs": [{"env": ENV, "return": {"mean": -1.0}}], "commit": "a", "aggregate": [1], "normalization": []}
    table = {**deepcopy(page), "commit": "b", "aggregate": [], "protocol": {"instances": {ENV: 256}}, "cells": [deepcopy(c) for c in page["cells"][:2]]}
    assert published(page, table) == []
    for change in (lambda d: d["cells"].pop(0), lambda d: d["cells"].pop(1), lambda d: d["cells"][0]["return"].update(mean=-4.0), lambda d: d["cells"][0].pop("return"),
                   lambda d: d["long_runs"][0]["return"].update(mean=0.0), lambda d: d["comparisons"][0].update(violation_limit=0.1)):
        wrong = deepcopy(table)
        change(wrong)
        assert len(published(page, wrong)) == 1

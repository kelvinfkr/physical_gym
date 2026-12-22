# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import physical_gym as pg

ROOT = Path(__file__).resolve().parents[1]


def _script(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


render, reproduce = _script("leaderboard/render.py"), _script("scripts/reproduce_row.py")
STEPS = {"tuning": 0, "training": 100, "total": 100}
CELL = {"env": "e-v1", "obs": "sensors", "budget": 1000, "ranked": True, "status": "run", "official": True, "current_protocol": True,
        "over_tuning_cap": False, "any_budget": False, "instances": 128, "plant_steps": STEPS, "twin_steps": STEPS, "metrics": {}}


def _cell(method, mean, base=None, **kw):
    v = lambda x: {"mean": x, "ci": [x - 1, x + 1]}
    return {**CELL, "method": method, "return": v(mean), "worst_5pct_return": v(mean - 5), "minus_baseline": None if base is None else v(mean - base),
            "per_seed": [{"seed": i, "return": mean + d} for i, d in enumerate((-0.5, 0.0, 0.5))], **kw}


def _file(path, cells, **top):
    method = lambda m, g: {"id": m, "label": m.upper(), "group": g, "variant_of": None}
    d = {"schema": render.SCHEMA, "protocol": {"version": render.PROTOCOL, "interval_level": 0.95, "training_seeds": 3}, "development": False,
         "main_budget": 1000, "table_budgets": [1000], "groups": [{"id": "a", "title": "Classical"}, {"id": "b", "title": "Learning"}],
         "methods": [method("rule", "a"), method("ppo", "b"), method("sac", "b"), method("tdmpc2", "b")], "cells": cells,
         "comparisons": [{"env": "e-v1", "budget": 1000, "baseline": {"method": "rule"}}],
         "environments": [{"id": "e-v1", "title": "Example", "role": "main", "note": None}], **top}
    path.write_text(json.dumps(d))
    return path


CELLS = [_cell("rule", -10.0), _cell("ppo", -12.0, -10.0), _cell("sac", -9.0, -10.0, shares_first=True), _cell("sac", -8.0, -10.0, obs="belief"),
         {**CELL, "method": "tdmpc2", "status": "not run", "reason": "search not finished"}]


def test_table_sorts_within_groups_and_says_what_was_not_run(tmp_path):
    d = render.load(_file(tmp_path / "a.json", CELLS))
    lines = render.table(d, "e-v1", 1000, True).splitlines()
    assert [x.split("|")[1].strip() for x in lines[2:]] == ["*Classical*", "RULE", "*Learning*", "**SAC**", "PPO", "TDMPC2"]
    assert "**−9.00 [−10.00, −8.00]**" in lines[5] and "−8.00 [−9.00, −7.00]" in lines[5]          # sensors in bold, the reconstructed state beside it
    assert "not run: search not finished" in lines[7]
    assert len({x.count("|") for x in lines}) == 1
    text = render.full(d, {"e-v1": {"sac": {}}})
    assert render.command("e-v1", "sac") in text and render.command("e-v1", "ppo") not in text


def test_unofficial_or_outdated_results_are_refused(tmp_path):
    for cells, top in ((CELLS, {"development": True}), (CELLS, {"protocol": {"version": 2}}), ([{**CELLS[0], "official": False}], {}),
                       ([{**CELLS[0], "current_protocol": False}], {})):
        with pytest.raises(ValueError):
            render.load(_file(tmp_path / "a.json", cells, **top))


def test_tables_are_up_to_date():
    for name, block in render.blocks().items():
        text = (ROOT / name).read_text(encoding="utf-8")
        assert render.fill(text, block) == text


def test_a_run_is_compared_with_the_published_seeds(tmp_path):
    d = render.load(_file(tmp_path / "a.json", CELLS))
    ours, against, error = reproduce.published(d, "e-v1", "sac", "sensors")
    assert against == "rule" and np.allclose(ours, [0.5, 1.0, 1.5]) and np.isclose(error, 2 / 3.92)
    noise = np.random.default_rng(0).normal(size=1000)
    assert reproduce.compare(1.0 + noise - noise.mean(), ours, 0.0)["inside_range"]
    near = reproduce.compare(1.52 + noise - noise.mean(), ours, 0.0)
    assert near["agrees"] and not near["inside_range"]
    assert not reproduce.compare(3.0 + noise, ours, 0.0)["agrees"]


@pytest.mark.skipif(not render.SETTINGS.exists(), reason="no official results yet")
def test_every_row_has_settings_that_the_package_accepts():
    import dataclasses

    from physical_gym.mbrl import planners, shac
    from physical_gym.mbrl.train import load_algo
    from physical_gym.train import PPOConfig
    special = {"ppo": PPOConfig, "ppo_twin": PPOConfig, "shac": shac.SHACConfig, "cem": planners.Config, "mppi": planners.Config}
    for env, rows in json.loads(render.SETTINGS.read_text()).items():
        for name, s in rows.items():
            if "baseline" in s:
                assert s["baseline"] in pg.baselines(env), name
                continue
            Config = special.get(s["algo"]) or load_algo(s["algo"])[1]
            assert set(s["config"]) - {"gamma"} <= {f.name for f in dataclasses.fields(Config)}, name
            assert "on" not in s or s["on"] in pg.baselines(env), name

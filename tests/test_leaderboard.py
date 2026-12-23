# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


render = _script("leaderboard/render.py")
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
         "methods": [method("rule", "a"), method("cem", "a"), method("ppo", "b"), method("sac", "b"), method("tdmpc2", "b")], "cells": cells,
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


def test_a_row_that_is_still_being_scored_says_so(tmp_path, monkeypatch):
    d = render.load(_file(tmp_path / "a.json", [*CELLS[:-1], {**CELL, "method": "tdmpc2", "status": "not run"}], still_to_play=["e-v1 tdmpc2 sensors 1000"]))
    short, words = render.table(d, "e-v1", 1000, False), {render.WAITS: "later"}
    assert f"| TDMPC2 | {render.WAITS} |" in short and "| TDMPC2 | later |" in render.table(d, "e-v1", 1000, False, words)
    del d["still_to_play"]
    assert "TDMPC2" not in render.table(d, "e-v1", 1000, False)


def test_seeds_that_do_not_finish(tmp_path):
    n = {"count": 3, "of": 10}
    assert [render.unfinished({"env": e, "failed_seeds": n}) for e in ("rocket-landing-v1", "loon-balloon-v2", "adaptive-optics-v1")] == ["3 of 10", "—", "—"]
    assert render.unfinished({"env": "rocket-landing-v1", "failed_seeds": None}) == ""


def test_commands_under_each_table(tmp_path, monkeypatch):
    cells = [dict(CELLS[0], any_budget=True), _cell("cem", -11.0, any_budget=True), *CELLS[1:], dict(CELLS[0], any_budget=True, budget=2000), _cell("ppo", -9.0, budget=2000)]
    comparisons = [{"env": "e-v1", "budget": b, "baseline": {"method": "rule"}} for b in (1000, 2000)]
    monkeypatch.setattr(render, "RESULTS", _file(tmp_path / "a.json", cells, table_budgets=[1000, 2000], comparisons=comparisons))
    monkeypatch.setattr(render, "ROWS", tmp_path)
    kinds = {"rule": "controller", "cem": "planner", "ppo": "learner", "sac": "learner"}
    entries = [{"row": c["method"], "obs": c["obs"], "budget": 0 if c["any_budget"] else c["budget"], "kind": kinds[c["method"]]}
               for c in cells if c["status"] == "run" and not (c["method"] == "rule" and c["budget"] == 2000)]
    (tmp_path / "e-v1.json").write_text(json.dumps({"env": "e-v1", "rows": entries}))
    blocks = render.blocks()
    main, later = blocks[render.FULL].split("### At most 2,000")
    train, score = "python -m reproduce.train --env e-v1 --row", "python -m reproduce.score --env e-v1 --row"
    for text in [main, *(blocks[name] for name in render.SHORT)]:
        assert text.count(score) == 1 and f"{score} ROW" in text and "`rule`, `cem`" in text
        assert f"{train} ROW --obs sensors --budget 1000 --out runs/" in text and "`sac`, `ppo`" in text
        assert f"{train} sac --obs belief --budget 1000" in text and "tdmpc2" not in text
        assert "--budget 2000" not in text
    assert f"{train} ppo --obs sensors --budget 2000" in later and f"{score} rule" in later
    assert "--budget 1000" not in later and "--row sac" not in later


def test_unofficial_or_outdated_results_are_refused(tmp_path):
    for cells, top in ((CELLS, {"development": True}), (CELLS, {"protocol": {"version": 2}}), ([{**CELLS[0], "official": False}], {}),
                       ([{**CELLS[0], "current_protocol": False}], {})):
        with pytest.raises(ValueError):
            render.load(_file(tmp_path / "a.json", cells, **top))


def test_tables_are_up_to_date():
    for name, block in render.blocks().items():
        text = (ROOT / name).read_text(encoding="utf-8")
        assert render.fill(text, block) == text


def test_small_rates_and_missing_steps_are_not_printed_as_zero():
    rate = lambda x: render.share({"violation_episode_rate": {"mean": x}})
    assert [rate(x) for x in (0.0, 2 / 10240, 0.001, 0.02)] == ["0.0%", "<0.05%", "0.1%", "2.0%"]
    assert [render.count(None), render.count(5000), render.count(5000, True)] == ["not recorded", "5,000", "≥ 5,000"]

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("render", ROOT / "leaderboard/render.py")
render = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render)
CELL = {"env": "battery-fastcharge-v1", "method": "rule", "obs": "sensors", "budget": 1000, "ranked": True, "status": "run", "official": True,
        "current_protocol": True, "return": {"mean": -1.5, "ci": [-2.0, -1.0]}}


def _write(path, cells, **top):
    path.write_text(json.dumps({"schema": render.SCHEMA, "protocol": {"version": render.PROTOCOL}, "development": False,
                                "main_budget": 1000, "cells": cells, **top}))
    return path


def test_missing_results_are_shown_as_not_run(tmp_path):
    assert render.table(tmp_path / "none.json").count("not run") == len(render.ENVS) * len(render.METHODS)


def test_a_result_fills_exactly_one_cell(tmp_path):
    table = render.table(_write(tmp_path / "a.json", [CELL, {**CELL, "budget": 100}, {**CELL, "obs": "belief"},
                                                      {**CELL, "method": "ppo", "status": "not run"}]))
    assert table.count("not run") == len(render.ENVS) * len(render.METHODS) - 1
    assert "-1.50 [-2.00, -1.00]" in table


def test_unofficial_or_outdated_results_are_refused(tmp_path):
    for cells, top in (([CELL], {"development": True}), ([CELL], {"protocol": {"version": 2}}), ([{**CELL, "official": False}], {}),
                       ([{**CELL, "current_protocol": False}], {})):
        with pytest.raises(ValueError):
            render.table(_write(tmp_path / "a.json", cells, **top))


def test_readme_tables_are_up_to_date():
    for name in render.TARGETS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert render.fill(text, render.table(render.RESULTS)) == text

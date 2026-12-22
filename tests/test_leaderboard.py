import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("render", ROOT / "leaderboard/render.py")
render = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render)


def test_missing_results_are_shown_as_not_run(tmp_path):
    table = render.table(tmp_path)
    assert table.count("not run") == len(render.ENVS) * len(render.METHODS)


def test_a_result_file_fills_exactly_one_cell(tmp_path):
    row = {"env": "battery-fastcharge-v0", "method": "rule", "return_mean": -1.5, "return_ci95": [-2.0, -1.0],
           "worst_5pct": -3.0, "violation_rate": 0.01, "plant_steps": 0, "train_seeds": 1, "eval_seeds": "1000-1039",
           "command": "x", "version": "0"}
    (tmp_path / "a.json").write_text(json.dumps(row))
    table = render.table(tmp_path)
    assert table.count("not run") == len(render.ENVS) * len(render.METHODS) - 1
    assert "-1.50 [-2.00, -1.00]" in table


def test_readme_tables_are_up_to_date():
    for name in render.TARGETS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert render.fill(text, render.table(ROOT / "leaderboard/results")) == text

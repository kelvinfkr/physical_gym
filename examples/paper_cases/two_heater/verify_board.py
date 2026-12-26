"""Check the layout and four simulated temperatures used by board.py.

Run python verify_board.py from the case directory. This check uses the stored
reference inputs and ordinary Python, without loading Blender or a source PDF.
"""
import ast
import csv
import json
import math
from pathlib import Path

from power_laws import advance, names, scaled

BASE = Path(__file__).resolve().parent
REF = BASE / "reference"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def near(a, b, description):
    check(math.isclose(a, b, abs_tol=1e-9, rel_tol=0),
          f"{description} differs: {a} versus {b}")


def assignment(nodes, name):
    """Look up the literal data in the rendering script without importing bpy."""
    return next(n.value for n in nodes if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == name)


def layout(tree):
    model = read_json(REF / "model.json")
    src = read_json(BASE / "features.json")
    reading = read_json(BASE / "hypothesis.json")
    check(reading["top_row_left_to_right"] == ["Q2", "Q1"]
          and reading["lower_row_left_to_right"] == ["T2", "T1"],
          "Unexpected board orientation")
    graph = model["graph"]
    check(graph["pairs"] == {"Q2": "T2", "Q1": "T1"}, "Check sensor pairing")
    scale = 2.54 / (sum(src["pitch_px"]) / len(src["pitch_px"]))
    near(scale, graph["mm_per_pixel"], "Scale")
    pads = src["heater_centres_px"]
    loop = next(n for n in reversed(tree.body) if isinstance(n, ast.For)
                and getattr(n.target, "id", "") == "idx")
    spacing = ast.literal_eval(assignment(loop.body, "x").left.right)
    offset = ast.literal_eval(assignment(loop.body, "yy").right)
    near(spacing, graph["spacing_mm"], "Heater separation")
    near(spacing, math.dist(*pads) * scale, "Horizontal pad separation")
    for i, (q, t) in enumerate(zip(pads, src["sensor_centres_px"])):
        check(q[0] == t[0] and q[1] < t[1], "Check sensor coordinates")
        near(offset, graph["offset_mm"][i], "Sensor offset")
        near(offset, math.dist(q, t) * scale, "Vertical pad separation")
    header = next(n for n in reversed(tree.body) if isinstance(n, ast.For)
                  and isinstance(n.target, ast.Tuple) and [v.id for v in n.target.elts] == ["y", "c"])
    counts = [count for y, count in ast.literal_eval(header.iter)]
    check(counts == src["header_counts"], "Header counts differ")
    print(f"Heater separation {spacing:.4f} mm, sensor offset {offset:.4f} mm")


def replay(tree):
    temps = ast.literal_eval(assignment(tree.body, "temps"))
    check(set(temps) == {20, 60}, "Expected two temperature snapshots")
    meta = read_json(REF / "power_laws.json")
    check(names[0] == "linear", "Unexpected power law order")
    with (REF / "feedback40_trajectories.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["policy"] == "feedback" and r["model"] == "linear"]
    check([int(row["t_s"]) for row in rows] == list(range(61)),
          "Expected one second per archived step")
    x = tuple(a + 273.15 for a in meta["common_state_C"])
    for t, row in enumerate(rows):
        near(x[3] - 273.15, float(row["T2_C"]), f"T2 at {t} s")
        if t in temps:
            check(len(temps[t]) == 4, "Expected four temperatures")
            for name, a, b in zip(("Q1", "Q2", "T1", "T2"), x, temps[t]):
                near(a - 273.15, b, f"{name} at {t} s")
            print(f"Linear case at {t} s, Q1 Q2 T1 T2 in degrees Celsius", temps[t])
        if t < 60:
            v = float(row["Q2_next_pct"])
            check(v == (80 if t < 20 else 100), "Unexpected Q2 command")
            p = scaled(meta["fit_parameters"], v, 0)
            x = advance(x, [5., v], 20.38 + 273.15, p, 1.)


if __name__ == "__main__":
    script = ast.parse((BASE / "board.py").read_text(encoding="utf-8"))
    layout(script)
    replay(script)

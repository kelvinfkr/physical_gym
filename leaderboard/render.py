"""Write the leaderboard table into the README files from leaderboard/results/*.json.

    python leaderboard/render.py

One JSON file per (environment, method). A cell without a file reads "not run"; nothing is typed by hand.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("README.md", "README.zh.md", "leaderboard/README.md")
BEGIN, END = "<!-- leaderboard:begin -->", "<!-- leaderboard:end -->"
ENVS = ("battery-fastcharge-v0", "loon-balloon-v0", "rocket-landing-v0", "adaptive-optics-v0", "tokamak-shape-v0")
METHODS = {"random": "random", "rule": "tuned rule", "twin_mpc": "twin MPC", "ppo": "PPO (model-free)",
           "model_based_rl": "model-based RL"}
REQUIRED = {"env", "method", "return_mean", "return_ci95", "worst_5pct", "violation_rate", "plant_steps",
            "train_seeds", "eval_seeds", "command", "version"}


def load(results: Path) -> dict:
    cells = {}
    for path in sorted(results.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        missing = REQUIRED - set(row)
        key = (row.get("env"), row.get("method"))
        if missing or key[0] not in ENVS or key[1] not in METHODS or key in cells:
            raise ValueError(f"{path.name}: missing {sorted(missing)}, or unknown or repeated {key}")
        cells[key] = row
    return cells


def table(results: Path) -> str:
    cells = load(results)
    lines = ["| Environment | " + " | ".join(METHODS.values()) + " |", "|---" * (len(METHODS) + 1) + "|"]
    for env in ENVS:
        row = []
        for m in METHODS:
            c = cells.get((env, m))
            row.append("not run" if c is None else
                       f"{c['return_mean']:.2f} [{c['return_ci95'][0]:.2f}, {c['return_ci95'][1]:.2f}]")
        lines.append(f"| `{env}` | " + " | ".join(row) + " |")
    return "\n".join(lines)


def fill(text: str, block: str) -> str:
    head, rest = text.split(BEGIN)
    return f"{head}{BEGIN}\n{block}\n{END}{rest.split(END)[1]}"


if __name__ == "__main__":
    for name in TARGETS:
        path = ROOT / name
        path.write_text(fill(path.read_text(encoding="utf-8"), table(ROOT / "leaderboard/results")), encoding="utf-8")

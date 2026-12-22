"""Write the leaderboard table into the README files from leaderboard/LEADERBOARD.json.

    python leaderboard/render.py

LEADERBOARD.json is written by the evaluation program. A cell without a result reads "not run"; nothing is typed by hand.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "leaderboard/LEADERBOARD.json"
TARGETS = ("README.md", "README.zh.md", "leaderboard/README.md")
BEGIN, END = "<!-- leaderboard:begin -->", "<!-- leaderboard:end -->"
SCHEMA, PROTOCOL = "physical_gym.leaderboard.summary/1", 3
ENVS = ("battery-fastcharge-v1", "loon-balloon-v0", "rocket-landing-v0", "adaptive-optics-modal14-v1", "tokamak-v2")
METHODS = {"random": "random", "rule": "tuned rule", "twin_mpc": "MPC on the twin", "ppo": "PPO", "sac": "SAC", "shac": "SHAC",
           "mbpo": "MBPO", "tdmpc2": "TD-MPC2", "dreamer": "DreamerV3", "oracle_mpc": "knows the true state (not ranked)"}
"""The short table of the README files. LEADERBOARD.json has every method."""


def load(path: Path) -> dict:
    """{(environment, method): cell} at the largest budget, for the observation that ranks."""
    if not path.exists():
        return {}
    d = json.loads(path.read_text(encoding="utf-8"))
    if d["schema"] != SCHEMA or d["protocol"]["version"] != PROTOCOL or d["development"]:
        raise ValueError(f"{path.name}: not an official summary of protocol {PROTOCOL}")
    cells = {}
    for c in d["cells"]:
        if c["budget"] != d["main_budget"] or c["status"] != "run":
            continue
        if not c["official"] or not c["current_protocol"]:
            raise ValueError(f"{path.name}: {c['env']} {c['method']} is not an official result of the current protocol")
        if c["obs"] == ("sensors" if c["ranked"] else "full"):
            cells[c["env"], "oracle_mpc" if c["method"] == "oracle" else c["method"]] = c      # the battery has a bound of its own
    return cells


def table(path: Path) -> str:
    cells = load(path)
    lines = ["| Environment | " + " | ".join(METHODS.values()) + " |", "|---" * (len(METHODS) + 1) + "|"]
    for env in ENVS:
        row = []
        for m in METHODS:
            r = cells[env, m]["return"] if (env, m) in cells else None
            row.append("not run" if r is None else f"{r['mean']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]")
        lines.append(f"| `{env}` | " + " | ".join(row) + " |")
    return "\n".join(lines)


def fill(text: str, block: str) -> str:
    head, rest = text.split(BEGIN)
    return f"{head}{BEGIN}\n{block}\n{END}{rest.split(END)[1]}"


if __name__ == "__main__":
    for name in TARGETS:
        path = ROOT / name
        path.write_text(fill(path.read_text(encoding="utf-8"), table(RESULTS)), encoding="utf-8")

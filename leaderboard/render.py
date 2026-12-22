# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Write the tables of the leaderboard from leaderboard/LEADERBOARD.json, and the commands of its rows from leaderboard/settings.json.

    python leaderboard/render.py

LEADERBOARD.json is written by the evaluation program. A row without a result reads "not run", with the reason if there is one; nothing is typed by hand.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS, SETTINGS = ROOT / "leaderboard/LEADERBOARD.json", ROOT / "leaderboard/settings.json"
SHORT = ("README.md", "README.zh.md")
FULL = "leaderboard/README.md"
BEGIN, END = "<!-- leaderboard:begin -->", "<!-- leaderboard:end -->"
SCHEMA, PROTOCOL = "physical_gym.leaderboard.summary/1", 3
NONE = "*No official results yet.*"
WORDS = re.compile(r"<!-- leaderboard words: (.*?) -->", re.S)          # "English = translation; ..." in a README of another language


def load(path: Path) -> dict:
    """The file, or {} without one. Refuses anything that is not an official result of the current protocol."""
    if not path.exists():
        return {}
    d = json.loads(path.read_text(encoding="utf-8"))
    if d["schema"] != SCHEMA or d["protocol"]["version"] != PROTOCOL or d["development"]:
        raise ValueError(f"{path.name}: not an official summary of protocol {PROTOCOL}")
    for c in d["cells"]:
        if c["status"] == "run" and not (c["official"] and c["current_protocol"]):
            raise ValueError(f"{path.name}: {c['env']} {c['method']} is not an official result of the current protocol")
    return d


def number(x: float, like: float | None = None) -> str:
    """Decimals chosen by the size of `like` (default: x itself), so that a value and its interval are printed alike."""
    size = abs(x if like is None else like)
    return f"{x:.{0 if size >= 1000 else 1 if size >= 100 else 2 if size >= 1 else 4}f}".replace("-", "−")


def interval(v: dict | None) -> str:
    if v is None:
        return ""
    like = max(map(abs, (v["mean"], *v["ci"])))
    return f"{number(v['mean'], like)} [{number(v['ci'][0], like)}, {number(v['ci'][1], like)}]"


def count(n: int | None) -> str:
    return "not declared" if n is None else f"{n:,}"


def rows(d: dict, env: str, budget: int):
    """(group title, [(method, cell on the ranked observation, cell on the reconstructed state)]), best first, rows without a result last."""
    cells = {(c["method"], c["obs"]): c for c in d["cells"] if c["env"] == env and c["budget"] == budget and c["status"] != "not applicable"}
    for g in d["groups"]:
        found = []
        for m in d["methods"]:
            if m["group"] != g["id"] or m["variant_of"]:
                continue
            c = cells.get((m["id"], "sensors")) or cells.get((m["id"], "full"))
            if c:
                found.append((m, c, cells.get((m["id"], "belief"))))
        found.sort(key=lambda x: (x[1]["status"] != "run", -x[1]["return"]["mean"] if x[1]["status"] == "run" else 0))
        if found:
            yield g["title"], found


def table(d: dict, env: str, budget: int, full: bool, words: dict | None = None) -> str:
    w = lambda x: (words or {}).get(x, x)
    label = {m["id"]: m["label"] for m in d["methods"]}
    against = next(c["baseline"]["method"] for c in d["comparisons"] if c["env"] == env and c["budget"] == budget)
    metrics = {}
    for c in d["cells"]:
        if full and c["env"] == env and c["status"] == "run":
            metrics |= c.get("metrics") or {}
    head = [w("Method"), w("Return"), f"{w('Minus')} {label[against]}"]
    head += ["Worst 5%", *(f"{m.get('label', k)}" + (f", {m['unit']}" if m.get("unit") else "") for k, m in metrics.items())] if full else []
    head += [w("Return on the reconstructed state"), w("Plant steps: training")] + (["Plant steps: tuning", "Twin steps: training"] if full else [])
    out = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for title, found in rows(d, env, budget):
        out.append(f"| *{title}* |" + " |" * (len(head) - 1))
        for m, c, b in found:
            if c["status"] != "run":
                line = [m["label"], w("not run") + (f": {c['reason']}" if c.get("reason") else "")]
            else:
                best = "**" if c.get("shares_first") else ""
                line = [best + m["label"] + best + (" ‡" if c["over_tuning_cap"] else "") + (f" ({w('added')} {c['added']})" if c.get("added") else ""), best + interval(c["return"]) + best, interval(c["minus_baseline"])]
                line += [interval(c["worst_5pct_return"]), *(interval((c.get("metrics") or {}).get(k)) for k in metrics)] if full else []
                line += [interval(b["return"]) if b and b["status"] == "run" else "", count(c["plant_steps"]["training"])]
                line += [count(c["plant_steps"]["tuning"]), count(c["twin_steps"]["training"])] if full else []
            out.append("| " + " | ".join(line + [""] * (len(head) - len(line))) + " |")
    return "\n".join(out)


def scored(d: dict) -> list[dict]:
    done = {c["env"] for c in d.get("cells", []) if c["status"] == "run"}
    return [e for e in d.get("environments", []) if e["id"] in done]


def legend(d: dict, env: str) -> str:
    c = next(c for c in d["cells"] if c["env"] == env and c["status"] == "run")
    p = d["protocol"]
    return (f"Mean with {p['interval_level']:.0%} interval over {p['training_seeds']} training seeds and {c['instances']} evaluation episodes, the same for every method. "
            "**Bold**: shares the first place. ‡: this method, or the controller it builds on, was tuned with more than the ceiling allows.")


def short(d: dict, words: dict | None = None) -> str:
    """The table of the README: the environments that rank methods, at the main budget."""
    return "\n\n".join(f"### {e['title']} (`{e['id']}`)\n\n{table(d, e['id'], d['main_budget'], False, words)}" + ("" if words else f"\n\n{legend(d, e['id'])}")
                       for e in scored(d) if e["role"] == "main") or NONE


def command(env: str, method: str) -> str:
    return f"python scripts/reproduce_row.py --env {env} --row {method}"


def full(d: dict, settings: dict) -> str:
    out = []
    for e in scored(d):
        out.append(f"## {e['title']} (`{e['id']}`)" + (f"\n\n{e['note']}" if e.get("note") else ""))
        for budget in d["table_budgets"]:
            if budget == d["main_budget"] or any(c["env"] == e["id"] and c["budget"] == budget and c["status"] == "run" and not c["any_budget"] for c in d["cells"]):
                out.append(f"### At most {budget:,} plant steps of training\n\n{table(d, e['id'], budget, True)}")
        out.append(legend(d, e["id"]))
        have = settings.get(e["id"], {})
        ran = [m for _, found in rows(d, e["id"], d["main_budget"]) for m, c, _ in found if c["status"] == "run" and m["id"] in have]
        if ran:
            out.append("### Run a row yourself\n\nEach command trains the method once with the settings of the table, scores it on fresh episodes, and compares it with our "
                       "training seeds.\n\n| Method | Command |\n|---|---|\n" + "\n".join(f"| {m['label']} | `{command(e['id'], m['id'])}` |" for m in ran))
    return "\n\n".join(out) or NONE


def fill(text: str, block: str) -> str:
    head, rest = text.split(BEGIN)
    return f"{head}{BEGIN}\n{block}\n{END}{rest.split(END)[1]}"


def words(name: str) -> dict[str, str]:
    m = WORDS.search((ROOT / name).read_text(encoding="utf-8"))
    return dict(re.split(r"\s*=\s*", pair.strip()) for pair in m.group(1).split(";")) if m else {}


def blocks() -> dict[str, str]:
    d, settings = load(RESULTS), json.loads(SETTINGS.read_text(encoding="utf-8")) if SETTINGS.exists() else {}
    return {FULL: full(d, settings), **{name: short(d, words(name)) for name in SHORT}}


if __name__ == "__main__":
    for name, block in blocks().items():
        path = ROOT / name
        path.write_text(fill(path.read_text(encoding="utf-8"), block), encoding="utf-8")

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Write the tables of the leaderboard from leaderboard/LEADERBOARD.json, and the commands under each table from reproduce/rows/.

    python leaderboard/render.py

LEADERBOARD.json is written by the evaluation program. A row without a result reads "not run", with the reason if there is one; nothing is typed by hand.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS, ROWS = ROOT / "leaderboard/LEADERBOARD.json", ROOT / "reproduce/rows"
SHORT = ("README.md", "README.zh.md")
FULL = "leaderboard/README.md"
BEGIN, END = "<!-- leaderboard:begin -->", "<!-- leaderboard:end -->"
SCHEMA, PROTOCOL = "physical_gym.leaderboard.summary/1", 4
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


PLANNERS = ("`cem` is iCEM: it applies the first action of the best candidate of its last iteration, MPPI the first action of the weighted mean of its plans. "
            "Around a controller, that action is scaled and added to the controller's own. ")


WAITS = "still being scored, comes with the next version"
WAITS_NOTE = "Some rows are still being scored and come with the next version. First places and marks count the rows that have a score."
UNFINISHED = "Seeds that finish fewer than half of the episodes"
NO_FINISH = ("adaptive-optics-", "loon-balloon-")          # these tasks have no sign that tells when they are done


def waits(d: dict, c: dict) -> bool:
    return any(f"{c['env']} {c['method']} {c['obs']} {b}" in d.get("still_to_play", ()) for b in (0, c["budget"]))


def unfinished(c: dict) -> str:
    n = c.get("failed_seeds")
    return "—" if c["env"].startswith(NO_FINISH) else f"{n['count']} of {n['of']}" if n else ""


def share(c: dict) -> str:
    v = c.get("violation_episode_rate")
    return "" if v is None else ("<0.05%" if 0 < v["mean"] < 0.0005 else f"{v['mean']:.1%}") + (" †" if c.get("exceeds_violation_limit") else "")


def count(n: int | None, at_least: bool = False) -> str:
    return "not recorded" if n is None else ("≥ " if at_least else "") + f"{n:,}"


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
    head = [w("Method"), w("Return"), f"{w('Minus')} {label[against]}", w("Episodes with a violation")]
    head += ["Worst 5%", UNFINISHED, *(f"{m.get('label', k)}" + (f", {m['unit']}" if m.get("unit") else "") for k, m in metrics.items())] if full else []
    head += [w("Return on the reconstructed state"), w("Plant steps: training")] + (["Plant steps: tuning", "Twin steps: training"] if full else [])
    out = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for title, found in rows(d, env, budget):
        if not full:                                                 # the front pages show what was run or is being scored, leaderboard/README.md everything
            found = [x for x in found if x[1]["status"] == "run" or waits(d, x[1])]
        if not found:
            continue
        out.append(f"| *{w(title)}* |" + " |" * (len(head) - 1))
        for m, c, b in found:
            if c["status"] != "run":
                line = [m["label"], w(WAITS) if waits(d, c) else w("not run") + (f": {c['reason'].replace('not run: ', '', 1)}" if c.get("reason") else "")]
            else:
                best = "**" if c.get("shares_first") else ""
                line = [best + m["label"] + best + (" ‡" if c["over_tuning_cap"] else "") + (f" ({w('added')} {c['added']})" if c.get("added") else ""), best + interval(c["return"]) + best, interval(c["minus_baseline"])]
                line.append(share(c))
                line += [interval(c["worst_5pct_return"]), unfinished(c), *(interval((c.get("metrics") or {}).get(k)) for k in metrics)] if full else []
                line += [interval(b["return"]) if b and b["status"] == "run" else "", count(c["plant_steps"]["training"])]
                line += [count(c["plant_steps"]["tuning"], bool(c.get("runs_without_steps"))), count(c["twin_steps"]["training"])] if full else []
            out.append("| " + " | ".join(line + [""] * (len(head) - len(line))) + " |")
    return "\n".join(out)


def long(d: dict, env: str) -> str:
    """Rows trained for longer than any budget of the tables."""
    label = {m["id"]: m["label"] for m in d["methods"]}
    found = sorted((c for c in d.get("long_runs", []) if c["env"] == env), key=lambda c: -c["return"]["mean"])
    out = ["| Row | Method | Steps per seed | Seeds | Return | Episodes with a violation |", "|---" * 6 + "|"]
    out += [f"| `{c['method']}` | {label.get(c['method'], c['method'])} | {count(c['steps'])} | {c['seeds']} | {interval(c['return'])} | {share(c)} |" for c in found]
    notes = [f"`{c['method']}`: {c['remark']}" for c in found if c.get("remark")]
    line = f"`python -m reproduce.train --env {env} --row ROW --obs sensors --budget long --out runs/` trains one of them."
    return "\n\n".join(["\n".join(out), *notes, line]) if found else ""


def scored(d: dict) -> list[dict]:
    done = {c["env"] for c in d.get("cells", []) if c["status"] == "run"}
    return [e for e in d.get("environments", []) if e["id"] in done]


def legend(d: dict, env: str, whole: bool = False) -> str:
    c = next(c for c in d["cells"] if c["env"] == env and c["status"] == "run")
    p = d["protocol"]
    return (f"Mean with {p['interval_level']:.0%} interval over {p['training_seeds']} training seeds and {c['instances']} evaluation episodes, the same for every method. "
            "**Bold**: shares the first place. †: violates in more episodes than the version of the rule that violates least, so it cannot take the first place. "
            + (PLANNERS if any(c["env"] == env and c["status"] == "run" and c["method"].startswith(("cem", "mppi")) for c in d["cells"]) else "") + "‡: this method, or the controller it builds on, was tuned with more than the ceiling allows."
            + (" ≥: the steps of some runs of the search were not recorded." if whole and any(c["env"] == env and c["status"] == "run" and c.get("runs_without_steps") for c in d["cells"]) else ""))


def commands(d: dict, env: str, budget: int, entries: list[dict]) -> str:
    """Group rows that take the same command. A zero budget applies at every table budget."""
    have = {(r["row"], r["obs"], r["budget"]): r["kind"] for r in entries}
    counts = Counter(r["row"] for r in entries)
    groups = {}
    for _, found in rows(d, env, budget):
        for m, c, belief in found:
            for cell in (c, belief):
                if not cell or cell["status"] != "run":
                    continue
                name, obs = m["id"], cell["obs"]
                steps = 0 if cell["any_budget"] else budget
                kind = have[name, obs, steps]
                action = "train" if kind == "learner" else "score"
                flags = f" --obs {obs} --budget {steps}" if counts[name] > 1 else ""
                groups.setdefault((action, flags), []).append(name)
    lines = []
    for (action, flags), names in groups.items():
        row = names[0] if len(names) == 1 else "ROW"
        choices = "" if len(names) == 1 else " (`ROW` = " + ", ".join(f"`{name}`" for name in names) + ")"
        out = " --out runs/" if action == "train" else ""
        lines.append(f"- `python -m reproduce.{action} --env {env} --row {row}{flags}{out}`{choices}")
    return "\n".join(lines)


def short(d: dict, settings: dict, words: dict | None = None) -> str:
    """The table of the README: the environments that rank methods, at the main budget."""
    out = []
    for e in scored(d):
        if e["role"] == "main":
            env, budget = e["id"], d["main_budget"]
            title = (words or {}).get(e["title"], e["title"])
            out.append(f"<details><summary><b>{title}</b> (<code>{env}</code>)</summary>\n\n{table(d, env, budget, False, words)}")
            if note := e.get("note_zh" if words else "note"):
                out.append(note)
            out.append(commands(d, env, budget, settings[env]))
            if any(x.startswith(env + " ") for x in d.get("still_to_play", ())):
                out.append((words or {}).get(WAITS_NOTE, WAITS_NOTE))
            if not words:
                out.append(legend(d, env))
            out.append("</details>")
    return "\n\n".join(filter(None, out)) or NONE


def full(d: dict, settings: dict) -> str:
    out = []
    for e in scored(d):
        out.append(f"## {e['title']} (`{e['id']}`)" + (f"\n\n{e['note']}" if e.get("note") else ""))
        for budget in d["table_budgets"]:
            if budget == d["main_budget"] or any(c["env"] == e["id"] and c["budget"] == budget and c["status"] == "run" and not c["any_budget"] for c in d["cells"]):
                out.append(f"### At most {budget:,} plant steps of training\n\n{table(d, e['id'], budget, True)}")
                out.append(commands(d, e["id"], budget, settings[e["id"]]))
        if runs := long(d, e["id"]):
            out.append(f"### Long runs, not ranked\n\n{runs}")
        out.append(legend(d, e["id"], True))
    if left := d.get("still_to_play"):
        out.append(f"## Rows still being scored\n\n{WAITS_NOTE}\n\n" + "\n".join(f"- `{env}`: `{name}`, {obs}" + (", long run" if b == "long" else "") for env, name, obs, b in map(str.split, left)))
    return "\n\n".join(filter(None, out)) or NONE


def fill(text: str, block: str) -> str:
    head, rest = text.split(BEGIN)
    return f"{head}{BEGIN}\n{block}\n{END}{rest.split(END)[1]}"


def words(name: str) -> dict[str, str]:
    m = WORDS.search((ROOT / name).read_text(encoding="utf-8"))
    return dict(re.split(r"\s*=\s*", pair.strip()) for pair in m.group(1).split(";")) if m else {}


def blocks() -> dict[str, str]:
    d = load(RESULTS)
    settings = {e["id"]: json.loads((ROWS / f"{e['id']}.json").read_text(encoding="utf-8"))["rows"] for e in scored(d)}
    return {FULL: full(d, settings), **{name: short(d, settings, words(name)) for name in SHORT}}


if __name__ == "__main__":
    for name, block in blocks().items():
        path = ROOT / name
        path.write_text(fill(path.read_text(encoding="utf-8"), block), encoding="utf-8")

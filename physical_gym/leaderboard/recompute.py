# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Every table of the leaderboard from the score of every episode, without training.

    python -m physical_gym.leaderboard.recompute                 # in a clone of the repository
    python -m physical_gym.leaderboard.recompute --out DIR       # also writes the summary and the tables there

1. Every result belongs to a row that was registered beforehand, with its settings, policies, seeds and budget; every planned row has a result or a reason.
2. The numbers of every result follow from its episodes: means, intervals, violations, successes.
3. The published table follows from the results: differences, first places, marks.

Ends with an error and names what does not fit.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import multiprocessing
import os
import tempfile
from pathlib import Path

import numpy as np

from . import design, long_runs, opponents, protocol as P, rows, sealed, searches, summary, tables
from .files import CELLS, DATA, METRICS, REGISTERED, RESULTS, ROWS
from .stats import physical_metrics, summarize


def differs(a, b, at: str = "") -> list[str]:
    """Where two structures of JSON are not the same. Numbers are stored with six decimals, so they may differ in the last one."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in {**a, **b} for x in (differs(a[k], b[k], f"{at}.{k}") if k in a and k in b else [f"{at}.{k}: only in one of them"])]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return [x for i, (p, q) in enumerate(zip(a, b)) for x in differs(p, q, f"{at}[{i}]")] if len(a) == len(b) else [f"{at}: {len(a)} and {len(b)} entries"]
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-6, abs_tol=2e-6):
            return []
    return [] if a == b else [f"{at}: {a!r} and {b!r}"]


def from_episodes(r: dict) -> list[str]:
    """The summary of a result against the one that its episodes give."""
    e, name = r["episodes"], " ".join(map(str, (r["env"], r["policy"], r["obs"], r["plant_steps"]["budget"])))
    shape = (len(r["train_seeds"]), P.n_instances(r["env"]))
    if wrong := [k for k, v in e.items() if not isinstance(v, dict) and np.shape(v) != shape]:
        return [f"{name}: {', '.join(wrong)} do not hold {shape[0]} x {shape[1]} episodes"]
    kinds = e.get("violation_steps_by_kind", {})
    new = summarize(*(e[k] for k in ("return", "violation_steps", "length", "success", "terminated")), r["horizon"])
    new["violation_per_episode"] = {k: float(np.mean(v)) for k, v in kinds.items()}
    new["metrics"] = physical_metrics(METRICS.get(r["env"], {}), e["length"], kinds)
    old = {k: v for k, v in r["summary"].items() if k != "costs_per_episode"}                # the costs of single episodes are not stored
    return [f"{name}: {x}" for x in differs(new, old)]


@contextlib.contextmanager
def processes(n: int):
    """Workers with one thread each: the intervals draw 10,000 resamples for each number."""
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    before = {k: os.environ.get(k) for k in (*names, "JAX_PLATFORMS")}
    os.environ.update(dict.fromkeys(names, "1"), JAX_PLATFORMS="cpu")          # the workers read them when they start
    try:
        with multiprocessing.get_context("spawn").Pool(n) as pool:
            yield pool
    finally:
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)


def written(waiting: list[str], *args, **kw) -> str:
    """``summary.write`` without asking for the rows in ``waiting``; returns the reason if it stops, because an exit would end the worker without an answer."""
    registered = rows.Registration()
    for *name, budget in map(str.split, waiting):
        key = (*name, budget if budget == "long" else int(budget))
        registered.planned.discard(key), registered.required.discard(key)
    try:
        summary.write(*args, registration=registered, **kw)
    except SystemExit as e:
        return str(e) or "the summary was not written"
    return ""


def registration(results: dict[tuple, dict]) -> list[str]:
    """What was done against what had been announced."""
    planned, listed = json.loads(ROWS.read_text(encoding="utf-8"))["rows"], sealed.load()
    have, out = {sealed.key(r): r for r in listed["rows"]}, []
    reasons, known = {sealed.key(r) for r in listed["not_run"] if r["reason"]}, {sealed.key(r) for r in planned}
    out += [f"{k}: planned, but neither registered nor listed with a reason" for k in map(sealed.key, planned) if k not in have and k not in reasons]
    out += [f"{k}: not in the list of planned rows" for k in have if k not in known]
    for k, r in results.items():
        name = " ".join(map(str, k))
        if (row := have.get(k)) is None:
            out.append(f"{name}: scored without a registration")
            continue
        out += [f"{name}: settings{x}" for x in differs(row.get("config") or {}, r.get("registered_settings") or {})]
        if [w["sha256"] for w in row.get("policies") or []] != [w["sha256"] for w in r.get("policies") or []]:
            out.append(f"{name}: other policies than the registered ones")
        if k[3] != "long" and summary.learned(r):
            if list(r["train_seeds"]) != P.PROTOCOL["train_seeds"]:
                out.append(f"{name}: not the training seeds of the protocol")
            if (r["plant_steps"]["training"] or 0) > k[3]:
                out.append(f"{name}: trained longer than the table allows")
        if why := design.problem(row, bool(r["plant_steps"]["training"] or row.get("plant_steps_beforehand") or row.get("plant_steps_confirmation"))):
            out.append(f"{name}: {why}")
        if why := searches.problem({**row, **(r.get("search") or {})}, controller=not summary.learned(r)):
            out.append(f"{name}: {why}")
    return out


def published(page: dict, table: dict) -> list[str]:
    """The table of the repository against the recomputed one, both ways. The repository leaves out what follows from no episode: cells without a result that no table lists,
    rows that are the same at every budget where no table repeats them, environments without a result, the numbers on the scale between rule and reference (`normalized_return`, `aggregate`), and the build commit."""
    key, waiting = lambda c: (c["env"], c["method"], c["obs"], c["budget"]), set(table.get("still_to_play", ()))
    name = lambda k: " ".join(map(str, k))
    scored = {c["env"] for c in page["cells"] if c["status"] == "run"}
    new, old = ({key(c): c for c in d["cells"]} for d in (page, table))
    out = [] if len(old) == len(table["cells"]) else ["a cell is listed twice"]
    out += [f"{name(k)}: has a result, but the table does not list it" for k, c in new.items()
            if c["status"] == "run" and k not in old and (k[3] == table["main_budget"] or not c["any_budget"])]
    for k, c in old.items():
        if k not in new:
            out.append(f"{name(k)}: not among the results")
            continue
        skip = {"added", "normalized_return"}
        if c["status"] != "run" and waiting & {f"{c['env']} {c['method']} {c['obs']} {b}" for b in (0, c["budget"])}:
            skip.add("reason")                                          # the table may say why the score is not there yet
        out += [f"{name(k)}: {x}" for x in differs(*({a: b for a, b in d.items() if a not in skip} for d in (c, new[k])))]

    def rest(d):
        """Everything beside the cells, for the environments that have a result."""
        d = {k: v for k, v in d.items() if k not in ("cells", "commit", "aggregate", "normalization")}
        d["protocol"] = {**d["protocol"], "instances": {e: n for e, n in d["protocol"]["instances"].items() if e in scored}}
        d["comparisons"] = {f"{c['env']} {c['budget']}": c for c in d["comparisons"] if c["env"] in scored}
        return d
    return out + differs(rest(table), rest(page))


def recompute(out: Path, results: Path = RESULTS) -> tuple[dict, list[str]]:
    """(the summary, everything that does not fit). Writes the summary and the tables in both languages into ``out``."""
    envs, long = rows.load(results, True), long_runs.load([results], True, True)
    published_table = json.loads(table.read_text(encoding="utf-8")) if (table := DATA / "LEADERBOARD.json").exists() and results == RESULTS else None
    later = [] if published_table and len(published_table["table_budgets"]) == 1 else None          # a table of the first stage alone names the rows that are played later
    if later is not None:
        envs = {e: {k: r for k, r in res.items() if sealed.STAGES[k[2]] == "first"} for e, res in envs.items()}
    for env, res in envs.items():
        opponents.check_unchanged(env, res.values())
    every = {(e, *k): r for e, res in envs.items() for k, r in res.items()}
    longer = {(e, p, o, "long"): r for e, res in long.items() for (p, o), r in res.items()}
    wrong = registration({**every, **longer})
    missing = [*rows.unscored(envs, long, later), *(later or [])]
    waiting = sorted((published_table or {}).get("still_to_play", []))                             # the table says itself that their scores follow
    wrong += [f"registered, no result yet: {x}" for x in missing if x not in waiting and x not in (later or [])]
    wrong += [f"{x}: said to be still being scored, but it has a result or was never registered" for x in waiting if x not in missing]
    out.mkdir(parents=True, exist_ok=True)
    to = out / "SUMMARY.json"
    with processes(min(16, len(every) + len(longer) + 1, max(2, (os.cpu_count() or 2) // 2))) as pool:
        summing = pool.apply_async(written, (waiting, to, envs, rows.TITLES, rows.ROWS, rows.GROUPS, rows.ONLY, False, None, rows.SIDE, rows.PENDING_NOTE, rows.NOT_CONNECTED), {"long": long, "paper": True, "later": later})
        wrong += [x for found in pool.imap(from_episodes, [*every.values(), *longer.values()]) for x in found]
        if why := summing.get():
            raise SystemExit(why)
    page = json.loads(to.read_text(encoding="utf-8"))
    if waiting:
        page["still_to_play"] = waiting
        to.write_text(json.dumps(page, allow_nan=False, indent=1) + "\n", encoding="utf-8")
    tables.write(to)
    if published_table:
        wrong += published(page, published_table)
    return page, wrong


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, help="folder for the summary and the tables")
    a = ap.parse_args(argv)
    if missing := [f.name for f in (RESULTS, REGISTERED, ROWS, CELLS) if not f.exists()]:
        print(f"No official results in {DATA}: {', '.join(missing)} not found. They come with the first official evaluation; outside a clone set PHYSICAL_GYM_LEADERBOARD to its folder leaderboard.")
        return 2
    with tempfile.TemporaryDirectory() as d:
        page, wrong = recompute(a.out or Path(d))
    n = sum(c["status"] == "run" for c in page["cells"])
    for x in wrong[:40] + ([f"and {len(wrong) - 40} more"] if len(wrong) > 40 else []):
        print("!", x)
    print(f"{n} cells recomputed from {sum(1 for _ in RESULTS.rglob('*.npz'))} files of episodes: " + (f"{len(wrong)} points do not fit" if wrong else "all numbers, first places and marks agree"))
    if left := page.get("still_to_play"):
        print(f"{len(left)} rows are still being scored and come with the next version: {', '.join(left)}")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())

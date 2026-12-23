# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""What a row says about the search of its settings, and when it is marked ‡.

A registered row whose settings were searched states three things beside its counts:

``tried_in_all``   {"settings", "runs"}: everything this method was tried with on this version of the environment, for this kind of observation and table,
                   whether or not the row was chosen from it. A setting that was run again counts once as a setting, its runs count every time. ``runs`` is null if they were not all counted.
``outside_rule``   list of the choices the search offered beyond the published rule, for example ["discounts 0.9, 0.94 and 0.97"]; empty if none.
``ranges_from``    list of what the ranges of the search drew on, empty for nothing: {"source": one of SOURCES, "when", "how"}. ``unknown``: nobody recorded where they came from, which is not the same as nothing.

Optional: ``tried_on_earlier_versions`` {"runs", "runs_at_least"}, trainings on versions of the environment before the one in the table. They are no part of the counts above and give no
mark by themselves; the tables show them. ``runs`` is null if they were not all counted.
Here and in each entry of ``ranges_from``, ``plant_steps`` records the steps of those trials and ``estimate`` says whether that number is approximate. Neither affects the counts of the search.
``runs_estimated`` true if part of the runs left no record and their number is an estimate. ``search_ran_on``: the id of the earlier version on which the whole list was searched, if only the final
training was made on the version in the table; the runs count as the row's own. ``left_out``: list of {"settings", "runs", "what", "what_zh"}, runs with settings of this search on this version that
were made for another purpose and are in none of the counts.

``settings_tried`` counts different settings that took effect in the list. ``search_runs`` counts every training in it (null if they were not all counted, with ``search_runs_at_least``).
``runs_without_steps`` counts trainings missing from the step sums. ``plant_steps_of_list`` gives the steps of the list alone if it was the start of a longer search.
The list counts for itself unless it was drawn up after seeing scores of this method that are not in it.

A row is marked if its tuning went beyond the published rule or departed from it. The letters say how, see REASONS.
"""
from __future__ import annotations

from . import protocol as P

SOURCES = ("own_earlier_trials", "other_methods", "earlier_version", "unknown")
FIELDS = ("tried_in_all", "outside_rule", "ranges_from")
OPTIONAL = ("search_runs_at_least", "runs_without_steps", "tried_on_earlier_versions", "runs_estimated", "search_ran_on", "left_out")
REASONS = {"a": "more than {settings} different settings", "b": "more than {runs} training runs",
           "c": "choices outside the published rule, or a list of settings drawn up after seeing scores of the same method that are not in it",
           "d": "plant steps may exceed the ceiling, or longer training runs than allowed", "e": "corrects or starts from a controller that was tuned beyond the rule"}


def stated(entry: dict | None) -> dict:
    """The fields above, for the result file."""
    return {k: entry[k] for k in (*FIELDS, "plant_steps_of_list", *OPTIONAL) if k in (entry or {})}


def _count(counts: dict, key: str, unknown=False) -> bool:
    exact, least = counts.get(key), counts.get(f"{key}_at_least", 0)
    return type(least) is int and least >= 0 and (unknown and exact is None or type(exact) is int and exact >= least)


def runs_at_least(search: dict, search_runs: int | None, *, all_runs=False) -> int:
    """The trainings of the list are also a lower bound for the whole search."""
    every = (search.get("tried_in_all") or {}) if all_runs else {}
    return max(search_runs or 0, search.get("search_runs_at_least") or 0, search.get("runs_without_steps") or 0, every.get("runs") or 0, every.get("runs_at_least") or 0)


def valid_steps(item: dict) -> bool:
    """A missing count is left out. A flag is never a step count."""
    return isinstance(item, dict) and type(n := item.get("plant_steps", 0)) is int and n >= 0 and isinstance(item.get("estimate", False), bool)


def earlier_problem(old: dict) -> str | None:
    if not isinstance(old, dict) or "runs" not in old or old["runs"] is None and not old.get("runs_at_least"):
        return "tried_on_earlier_versions needs the runs, or null and runs_at_least"
    if not valid_steps(old):
        return "tried_on_earlier_versions needs whole plant_steps and a boolean estimate"
    if not _count(old, "runs", unknown=True) or not all(type(v) is int and v >= 0 for k, v in old.items() if k not in ("runs", "estimate")):
        return "tried_on_earlier_versions needs whole numbers and runs_at_least cannot exceed runs"
    return None


def problem(row: dict, trained: bool = False, controller: bool = False) -> str | None:
    """What is missing or contradicts itself in a registered row; None for a row without a search. A controller states its settings; the rest stands in its tuning costs."""
    whole = lambda v: type(v) is int and v >= 0
    settings = row.get("settings_tried", 0)
    if not whole(settings) or not _count(row, "search_runs", unknown=True):
        return "settings_tried, search_runs and search_runs_at_least must be whole numbers and the lower bound cannot exceed the count (null for uncounted runs)"
    missing = row.get("runs_without_steps", 0)
    if not whole(missing) or row.get("search_runs") is not None and missing > row["search_runs"]:
        return "runs_without_steps must be a nonnegative whole number no greater than search_runs"
    runs = runs_at_least(row, row.get("search_runs"))
    if not settings and runs:
        return "positive search_runs need positive settings_tried"
    if trained and settings and row.get("search_runs") == 0:
        return "a trained method with settings_tried cannot have zero search_runs"
    steps, total = row.get("plant_steps_of_list", 0), row.get("plant_steps_beforehand", 0)
    if not whole(steps) or total is not None and (not whole(total) or steps > total):
        return "plant_steps_of_list must be a whole number between 0 and plant_steps_beforehand"
    if why := earlier_problem(row.get("tried_on_earlier_versions", {"runs": 0})):
        return why
    left = row.get("left_out", [])
    if not isinstance(left, list) or not all(isinstance(x, dict) and _count(x, "settings") and _count(x, "runs") and x.get("what") and x.get("what_zh") for x in left):
        return "left_out lists settings, runs, what and what_zh"
    if trained and any(x["settings"] and not x["runs"] for x in left):
        return "left_out lists settings but no training runs"
    if (controller or not settings) and not any(k in row for k in FIELDS):
        return None
    if lacking := [k for k in FIELDS if k not in row]:
        return f"does not state {', '.join(lacking)}"
    every, outside, ranges = (row[k] for k in FIELDS)
    if not isinstance(every, dict) or not _count(every, "settings") or "runs" not in every or not _count(every, "runs", unknown=True):
        return "tried_in_all needs whole numbers for settings and runs (null for runs that nobody counted)"
    if every["settings"] < settings or every["runs"] is not None and every["runs"] < runs:
        return "tried_in_all is less than the search of the row itself"
    if trained and every["settings"] and every["runs"] == 0:
        return "tried_in_all lists settings but no training runs"
    if not isinstance(row.get("runs_estimated", False), bool) or "search_ran_on" in row and (row["search_ran_on"] not in P.PROTOCOL["instances_of"].values() or row["search_ran_on"] == row["env"]):
        return "runs_estimated is true or false, search_ran_on the id of an earlier version"
    if not isinstance(outside, list) or not all(isinstance(x, str) and x.strip() for x in outside):
        return "outside_rule is a list of words"
    if not isinstance(ranges, list) or not all(isinstance(x, dict) and x.get("source") in SOURCES and all(isinstance(x.get(k), str) and x[k].strip() for k in ("when", "how")) for x in ranges):
        return f"ranges_from lists source ({', '.join(SOURCES)}), when and how"
    if not all(map(valid_steps, ranges)):
        return "ranges_from needs whole plant_steps and a boolean estimate"
    return None


def marks(r: dict, learned: bool) -> str:
    """The letters of REASONS that hold for a result, "" for a row that kept to the rule."""
    base, cap, s, said = r.get("base") or {}, P.PROTOCOL["tuning_cap"], r["plant_steps"], r.get("search") or {}
    every, budget = said.get("tried_in_all") or {}, s.get("budget") if isinstance(s.get("budget"), int) else 0
    peeked = any(x["source"] == "own_earlier_trials" for x in said.get("ranges_from") or [])
    settings = max(s.get("settings_tried_beforehand") or 0, r.get("tuning", {}).get("trials") or 0, every.get("settings") or 0 if peeked else 0)
    runs = runs_at_least(said, s.get("search_runs"), all_runs=peeked)
    trial = s.get("trial_steps_beforehand") or 0
    recorded = s.get("beforehand") if said.get("plant_steps_of_list") is None or peeked else said["plant_steps_of_list"]
    steps = (s["tuning"] or 0) + (recorded or 0) + said.get("runs_without_steps", 0) * trial
    longest = max(cap["trial_steps"], budget)
    if learned and not budget and trial > longest:
        longest = max(longest, -(-max(r["twin_steps"]["training"], (r.get("model_steps") or {}).get("training") or 0) // 1_000_000) * 1_000_000)      # the allowance in the twin or in the network: whole millions, a run can end one batch short
    found = {"a": settings > cap["settings"], "b": runs > cap["runs"], "c": bool(said.get("outside_rule")) or peeked,
             "d": steps > P.tuning_cap(r["horizon"], budget) or learned and trial > longest,
             "e": bool(base.get("over_cap")) or (base.get("trials") or 0) > cap["settings"] or (base.get("plant_steps") or 0) > P.tuning_cap(r["horizon"], 0)}
    return "".join(k for k, v in found.items() if v)


def stricter(r: dict) -> bool:
    """Would the row be marked if every range that drew on scores outside the list counted, whoever's they were? The reading that was set aside, see ``protocol.CHANGES``. Runs that were left out count here as well."""
    said = r.get("search") or {}
    return bool(said.get("ranges_from") or said.get("left_out"))


def reasons(letters: str = "abcde") -> dict:
    return {k: REASONS[k].format(**P.PROTOCOL["tuning_cap"]) for k in letters}

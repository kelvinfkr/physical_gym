# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Confirm the best settings on fresh instances."""
import json

from ._rows import arguments, check_path, write_json
from .search import digest, parent, prepare, registration, valid_records


def read_search(path, env, row):
    check_path(path)
    try:
        st = json.loads(path.read_text())
    except (OSError, ValueError):
        raise SystemExit("Run reproduce.search to create a readable search file for this row.") from None
    if not isinstance(st, dict) or st.get("complete") is not True:
        raise SystemExit("The search is incomplete or still running.")
    if st.get("registered") != registration(env, row):
        raise SystemExit("The search belongs to a different row, trial length, configuration or seed list.")
    checksum = st.pop("sha256", None)
    if checksum != digest(st):
        raise SystemExit("The search inputs or trial records have changed since the search finished.")
    return checksum, st


def eligible(st, spec):
    condition = spec["condition"]
    if not condition:
        return st
    for key in ("round1", "round2"):
        st[key] = {i: r for i, r in st[key].items() if all(
            r["setting"].get(k, spec["defaults"].get(k)) == v for k, v in condition.items())}
    if not any(not r.get("refused") for key in ("round1", "round2") for r in st[key].values()):
        raise SystemExit("No completed setting meets this row's suffix condition.")
    return st


def main(argv=None):
    args, row = arguments("choose", argv)
    parent(args.row)
    search = args.out / f"{args.stem}.search.json"
    path = args.out / f"{args.stem}.chosen.json"
    check_path(path)
    checksum, st = read_search(search, args.env, row)
    task, learner, spec = prepare(args.env, row)
    if st.get("inputs") != json.loads(json.dumps(spec)) or not valid_records(st, spec, row["obs"]):
        raise SystemExit("The search inputs or completed trials do not match this row.")
    for key in ("inputs", "registered", "complete"):
        del st[key]
    if spec["kind"] == "optics":
        from .exam.leaderboard.tuning.ao import learn
        result = learn.choose(task, spec["entry"], st)
    elif spec["kind"] == "battery":
        from .exam.mbrl.control import search_battery
        result = search_battery.choose(task, st)
    else:
        from .exam.runs import confirm
        result = confirm.choose(task, learner, eligible(st, spec), spec["env"])
    if read_search(search, args.env, row)[0] != checksum:
        raise SystemExit("The search changed during confirmation, so run reproduce.choose again.")
    write_json(path, dict(result, search_sha256=checksum))
    print("chosen", result["best"], "limit", result["limit"], "met", result["met_limit"], path)


if __name__ == "__main__":
    main()

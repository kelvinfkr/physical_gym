# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Read one row of a result table."""
import argparse
import json
import os
from pathlib import Path
import re

from ._flags import configure


def check_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_+.\-]*", value) or "__" in value:
        raise SystemExit(f"Unsafe row or file name component {value!r}.")


def check_row(row):
    check_name(row["row"])
    check_name(row["obs"])
    if row["budget"] != "long" and (type(row["budget"]) is not int or row["budget"] < 0):
        raise SystemExit('The plant budget must be a nonnegative integer or "long".')
    # Keep the two TRUE_STATE names available before importing JAX.
    if row["row"] in ("oracle", "oracle_mpc") and row["obs"] != "full":
        raise SystemExit(f"{row['row']} reads the true state and requires --obs full.")


def check_seeds(seeds):
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds):
        raise SystemExit("Each batch needs a list of nonnegative integer seeds.")
    if len(set(seeds)) != len(seeds):
        raise SystemExit("Duplicate training seeds are not allowed.")


def batches(row):
    groups = [p.get("seeds") for p in row.get("policies") or []]
    for group in groups:
        check_seeds(group)
    if groups:
        check_seeds([s for group in groups for s in group])
    return groups


def check_path(path):
    if path.is_symlink():
        raise SystemExit(f"Refusing to follow a symlink at {path}.")


def publish(path, data):
    """Replace a result only after serialisation and the complete write succeed."""
    check_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}")
    try:
        temp.write_bytes(data)
        check_path(path)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    publish(path, (json.dumps(value, indent=2) + "\n").encode())


def arguments(command, argv, *, before_configure=None):
    descriptions = {"train": "Train the policies of one row and check their SHA-256 hashes.",
                    "score": "Score a policy or controller on development episodes.",
                    "search": "Try settings for one learner.",
                    "choose": "Test the best settings again and choose one under the violation limit."}
    parser = argparse.ArgumentParser(description=descriptions[command])
    parser.add_argument("--env", required=True, help="Environment ID, such as rocket-landing-v1.")
    parser.add_argument("--row", required=True, help="Name of the method in the table.")
    parser.add_argument("--obs", help="Select a row by observation level, such as sensors.")
    parser.add_argument("--budget", type=lambda x: x if x == "long" else int(x),
                        help="Select a row by plant steps. Use 0 for training without the plant and long for the long runs.")
    parser.add_argument("--rows", type=Path, metavar="FILE", help="Read this JSON file instead of the environment's table.")
    if command == "score":
        parser.add_argument("--policy", type=Path, metavar="FILE", help="Trusted policy file from train. Required for a learner.")
        parser.add_argument("--against", metavar="FILE_OR_NAME", help="Compare with another trusted policy file or a controller such as rule.")
        parser.add_argument("--episodes", type=int, default=512, help="Development episodes per training seed. Default is 512.")
    else:
        parser.add_argument("--out", type=Path, required=True, help="Directory for results. Use the same one for search and choose.")
    if command == "train":
        parser.add_argument("--steps", type=int, help="Shorten training to this many steps per seed.")
        parser.add_argument("--seeds", type=int, nargs="+", help="Train these seeds in order. The default is all seeds in the row.")
    args = parser.parse_args(argv)
    check_name(args.env)
    check_name(args.row)
    path = args.rows or Path(__file__).parent / "rows" / f"{args.env}.json"
    check_path(path)
    try:
        table = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        parser.error(f"Cannot read {path}. {e}")
    if table["env"] != args.env:
        parser.error(f"{path} lists rows for {table['env']}. Choose a table for {args.env}.")
    matches = [r for r in table["rows"] if r["row"] == args.row and
               (args.obs is None or r["obs"] == args.obs) and (args.budget is None or r["budget"] == args.budget)]
    if not matches:
        parser.error(f"unknown row {args.row!r} for {args.env}. Check the name, observation level and budget.")
    if len(matches) > 1:
        parser.error(f"Several rows have the name {args.row!r}. Select one with --obs and --budget.")
    row, = matches
    check_row(row)
    if command == "score":
        args.table_rows = table["rows"]
        if args.episodes < 1:
            parser.error("Use at least one episode.")
        if row["kind"] == "learner" and not args.policy:
            parser.error("This row needs a trained policy. Give its file with --policy.")
        if row["kind"] != "learner" and args.policy:
            parser.error("This row has no trained policy. Leave out --policy.")
    else:
        if row["kind"] != "learner":
            parser.error(f"{args.row} is a {row['kind']}. Use reproduce.score.")
        if command != "train" and row["budget"] == "long":
            parser.error("The long runs use one setting. There is no search for them.")
        args.groups = batches(row)
        if command == "train" and args.seeds is not None:
            check_seeds(args.seeds)
        args.stem = f"{args.env}__{args.row}__{row['obs']}__{row['budget']}"
    if before_configure:
        before_configure(args, row)
    configure(row.get("training") or {})
    print(f"{args.env}, {args.row}, {row['obs']}. Plant budget {row['budget']}.", flush=True)
    return args, row


def load(env, row):
    check_row(row)
    from .exam.leaderboard.learners import benchmark_learners
    from .exam.leaderboard.run import task_for
    learner = benchmark_learners(env).get(row["row"])
    if learner is None and row["kind"] != "controller":
        raise SystemExit(f"Unknown method {row['row']!r} for {env}.")
    task = task_for(env, row["row"], row["obs"])
    if task.obs != row["obs"]:
        raise SystemExit(f"{row['row']} requires --obs {task.obs}.")
    return task, learner


CALIBRATION = 1000             # plant steps that one calibration of sysid_mpc may use
CALIBRATION_USED = 996         # and what it uses: six charges side by side, 166 steps each


def allowance(row, learner):
    if row["budget"] == "long":
        return (row.get("long") or {}).get("steps")
    if row["row"] == "sysid_mpc":          # the budget of its table is 100,000 steps
        return min(CALIBRATION, row["budget"])
    if learner.uses_plant:
        return row["budget"]
    return learner.twin_steps

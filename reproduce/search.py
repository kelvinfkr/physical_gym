# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Search the settings of one learner."""
import hashlib
import json
import math
import re

from ._rows import CALIBRATION, CALIBRATION_USED, allowance, arguments, batches, check_path, load, write_json


def parent(name):
    base, plus, variant = name.partition("+")
    if re.fullmatch(r"best_of_\d+", variant):
        raise SystemExit("This choice came from a longer search and only the first 36 settings can be repeated here.")
    if plus and variant not in ("limit", "potential", "limit+potential"):
        raise SystemExit(f"The package defines no search condition for +{variant}.")
    return base.removesuffix("_20m")


def registration(env, row):
    return dict(env=env, row=row["row"], obs=row["obs"], budget=row["budget"],
                trial_steps=row.get("trial_steps"), config=row.get("config", {}), seeds=batches(row))


def ranges(short, name):
    from .exam.runs import envs
    from .exam.runs.learners import SPACES

    if short != "tokamak":
        return envs.space(short, name, SPACES), [envs.FIRST.get((short, name), {})]

    # The frozen helper mutates two registries. Do not accumulate static keys
    # across repeated commands in the same interpreter.
    from .exam.leaderboard.tuning.tokamak import tokrun
    spaces, first = SPACES.copy(), envs.FIRST.copy()
    try:
        tokrun.search_ranges()
        start = tokrun.SHAC_FIRST if name == "shac_on_lqg" else [envs.FIRST.get((short, name), {})]
        return envs.space(short, name, SPACES), start
    finally:
        SPACES.clear()
        SPACES.update(spaces)
        envs.FIRST.clear()
        envs.FIRST.update(first)


def say_how_long(env, row):
    """Say it if the registered search was longer or shorter than this one."""
    name, settings = row["row"], row.get("settings_tried")
    here = 36 if name == "sysid_mpc" or env.startswith("adaptive-optics-") and name != "tdmpc2" else 33
    if settings not in (None, here):
        print(f"{name}: the registered search tried {settings} settings. This one tries {here}, so it can choose another one.")


def prepare(env, row):
    """Resolve the same search inputs for the writer and the reader."""
    name = parent(row["row"])
    import jax
    from physical_gym.leaderboard.protocol import PROTOCOL
    from .exam.leaderboard.learners import VARIANTS, benchmark_learners
    from .exam.leaderboard.run import optics
    from .exam.runs import envs, tune

    jax.config.update("jax_default_matmul_precision", "highest")
    task, learner = load(env, row)
    steps = row.get("trial_steps")
    if name == "sysid_mpc":
        if steps not in (None, CALIBRATION, CALIBRATION_USED):
            raise SystemExit(f"The battery search requires {CALIBRATION} steps per calibration.")
        steps = CALIBRATION
    elif steps is None:
        steps = allowance(row, learner)
    if type(steps) is not int or steps < 1:
        raise SystemExit("The search needs a positive number of steps per trial.")
    _, plus, variant = row["row"].partition("+")
    suffix = plus + variant
    condition = VARIANTS[suffix] if suffix else {}
    spec = dict(method=name, trial_steps=steps, condition=condition, instance_seed=PROTOCOL["tune_seed"])
    entry = optics(env, row["row"])
    if suffix and optics(env, name):
        raise SystemExit(f"The mirror search does not define {suffix} for {name}.")
    if entry:
        spec.update(kind="optics", entry=entry, episodes=64, draws=[[21, 1], [21, 2]],
                    seeds=[[11, 12], [11, 12, 13, 14]])
    elif name == "sysid_mpc":
        spec.update(kind="battery", episodes=256, draws=[4, sum(map(ord, name))], seeds=[11])
    else:
        try:
            if name != row["row"]:
                learner = benchmark_learners(env)[name]
            short = {v: k for k, v in envs.ENVS.items()}[env]
            space, start = ranges(short, name)
        except KeyError:
            raise SystemExit(f"The package defines no search ranges for {name} in {env}.") from None
        if not condition.keys() <= space.keys():
            raise SystemExit(f"The search for {name} in {env} cannot apply {suffix}.")
        spec.update(kind="general", env=short, space=space, start=start, defaults=learner.defaults,
                    episodes=tune.TUNE_EPISODES, draws=[0, sum(map(ord, name))],
                    seeds=dict(root=PROTOCOL["tune_seed"], offsets=[0, 50000], block_size=8, block_stride=100, per_setting=[2, 4]))
    return task, learner, spec


def valid_records(st, spec, obs):
    """Check the frozen records used by each chooser, including every seed."""
    def number(x):
        return type(x) in (float, int) and math.isfinite(x)

    def trial(r, n):
        return (isinstance(r["setting"], dict) and isinstance(r["returns"], list)
                and len(r["returns"]) == n and all(map(number, r["returns"])))

    try:
        steps = spec["trial_steps"]
        if spec["kind"] == "general":
            head = st["head"]
            if (head["env"], head["algo"], head["obs"], head["trial_steps"]) != (spec["env"], spec["method"], obs, steps):
                return False
            for key, size, n in (("round1", 24, 2), ("round2", 12, 4)):
                records = st[key]
                if not isinstance(records, dict) or set(records) != set(map(str, range(size))):
                    return False
                if not all(trial(r, n) and type(r["nonfinite_gradient_runs"]) is int
                           and 0 <= r["nonfinite_gradient_runs"] <= n for r in records.values()):
                    return False
            return True
        rows = st["rows"]
        if not isinstance(rows, list) or len(rows) != 36 or not all(number(r["return"]) for r in rows):
            return False
        if spec["kind"] == "optics":
            return (st["steps"] == steps and sum(trial(r, 2) for r in rows) == 24
                    and sum(trial(r, 4) for r in rows) == 12)
        return (st["calibration_steps"] == CALIBRATION_USED and
                all({"grid", "replan", "iterations", "scenarios", "margin", "width", "T_margin"}
                    <= r["setting"].keys() for r in rows))
    except (KeyError, TypeError, AttributeError, OverflowError):
        return False


def digest(data):
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def start(args, row):
    """Invalidate an old result before even the child process that probes XLA."""
    say_how_long(args.env, row)
    parent(args.row)
    args.path = args.out / f"{args.stem}.search.json"
    args.registered = registration(args.env, row)
    write_json(args.path, dict(registered=args.registered, complete=False))
    args.marker = args.path.stat().st_ino


def main(argv=None):
    args, row = arguments("search", argv, before_configure=start)
    task, learner, spec = prepare(args.env, row)
    steps = spec["trial_steps"]
    if spec["kind"] == "optics":
        from .exam.leaderboard.tuning.ao import learn
        st = learn.search(task, spec["entry"], row, steps)
    elif spec["kind"] == "battery":
        from .exam.mbrl.control import search_battery
        st = search_battery.search(task)
    else:
        from .exam.runs import tune
        st = tune.search(task, learner, spec["space"], spec["env"], steps)
    if not valid_records(st, spec, row["obs"]):
        raise SystemExit("The search returned incomplete trial records.")
    check_path(args.path)
    if args.path.stat().st_ino != args.marker:
        raise SystemExit("Another search replaced this search while it was running.")
    data = dict(registered=args.registered, inputs=spec, complete=True, **st)
    write_json(args.path, dict(data, sha256=digest(data)))
    print("search", args.path)


if __name__ == "__main__":
    main()

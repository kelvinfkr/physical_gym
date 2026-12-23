# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Score saved policies or controllers on development episodes."""
import pickle
from pathlib import Path

from ._rows import allowance, arguments, check_path, check_row, check_seeds, load


class BatteryReader(pickle.Unpickler):
    def find_class(self, module, name):
        # Registered calibrations refer to the controller by its original module.
        if name == "BatteryPrior":
            from .exam.mbrl.control.battery import BatteryPrior
            if module == BatteryPrior.__module__.replace("reproduce.exam", "physical_gym", 1):
                return BatteryPrior
        return super().find_class(module, name)


def saved_policy(path, env):
    check_path(path)
    try:
        with path.open("rb") as f:
            saved = BatteryReader(f).load()
    except (OSError, EOFError, pickle.UnpicklingError) as e:
        raise SystemExit(f"Cannot read the policy file {path}. {e}") from None
    fields = {"env", "policy", "obs", "budget", "config", "seeds", "params"}
    if not isinstance(saved, dict) or not fields <= saved.keys():
        raise SystemExit(f"{path} is missing policy data. Use a policy file from train.")
    if saved["env"] != env:
        raise SystemExit(f"{path} belongs to {saved['env']}. Choose a policy for {env}.")
    check_seeds(saved["seeds"])
    for key in ("steps_trained", "stop_condition"):
        if key in saved and (not isinstance(saved[key], list) or len(saved[key]) != len(saved["seeds"])):
            raise SystemExit(f"The policy's {key} must have one entry per seed.")
    return saved


def report_steps(saved, full):
    if "steps_requested" not in saved or "steps_trained" not in saved:
        print("This policy file did not record training lengths.")
        return
    asked = saved["steps_requested"]
    for seed, trained in zip(saved["seeds"], saved["steps_trained"]):
        print(f"Seed {seed} requested {asked} steps and trained for {trained}.")
    if full is not None and (asked != full or any(n != full for n in saved["steps_trained"])):
        print(f"Training lengths differ from the registered allowance of {full} steps.")


def play(env, row, path, keys, *, against=False):
    import jax
    from physical_gym.leaderboard.evaluate import run_episodes
    from .exam.leaderboard.run import _seed, optics, settings_from_json
    from .exam.leaderboard.tasks import constant_policy, uniform_policy
    from .exam.leaderboard.settings import SETTINGS
    from .exam.leaderboard.learners import resolve, sampling_policy
    from .exam.runs import plan_search
    from ._policy import restore

    if path is not None:
        saved = saved_policy(path, env)
        info = dict(row=saved["policy"], obs=saved["obs"], budget=saved["budget"])
        if not against and any(row[k] != v for k, v in info.items()):
            raise SystemExit(f"Choose a policy for {row['row']} with {row['obs']} observations and budget {row['budget']}.")
        row = dict(info, kind="learner", long=row.get("long"))
        print(f"Training seeds for {path}", *saved["seeds"])
    task, learner = load(env, row)
    name, pair = row["row"], task.pair
    seeds, params, raw, block = [0], None, True, 1
    if path is not None:
        report_steps(saved, allowance(row, learner))
        seeds, params = saved["seeds"], saved["params"]
        cfg = resolve({**learner.defaults, **settings_from_json(saved["config"])}, task.gamma)
        policy = restore(task, name, cfg, jax.tree.map(lambda x: x[0], params))
        raw, block = learner.raw, 1 if learner.plans else None
    elif learner is not None and learner.plans and not learner.uses_plant:
        settings = settings_from_json(row.get("config", {}))
        seed = settings.pop("twin_params_seed", None)          # the draw of twin parameters of the optics planners is registered with the settings
        seed = _seed(seeds[0], 0) if seed is None else seed
        cfg = resolve({**learner.defaults, **settings}, task.gamma)
        if name in ("cem", "mppi") and "search" not in cfg and not optics(env, name):
            from .exam.mbrl.planners import Config
            cfg = Config(planner="icem" if name == "cem" else "mppi", **cfg)
            policy, pp = sampling_policy(pair, cfg, seed)
        else:
            run, = learner.train(pair, [cfg], 0, [seed])
            policy, pp = run.policy, run.policy_params
        raw = learner.raw
        params = jax.tree.map(lambda x: x[None], pp)
    elif name in task.baselines:
        policy = task.baselines[name]
    elif name == "rule_margin":
        policy = plan_search.margin_rule(task, row["config"])
    elif name == "idle":
        policy, raw = constant_policy(SETTINGS[env]["idle"], pair.plant.act_dim), False
    elif name == "random":
        policy, raw = uniform_policy(pair.plant.act_dim), False
    else:
        raise SystemExit(f"Unknown controller {name!r} for {env}.")
    return run_episodes(task.raw_plant if raw else pair.plant, policy, params, keys, task.horizon, pair.violations, seeds, block)


def reference(env, row, against, keys, rows=()):
    path = Path(against)
    matches = [r for r in rows if r["row"] == against and r["kind"] != "learner"]
    if not matches and (path.suffix or "/" in against or "\\" in against):
        check_path(path)
        if not path.is_file():
            raise SystemExit(f"Cannot find the policy file {path}.")
        return play(env, row, path, keys, against=True)
    if len(matches) > 1:
        matches = [r for r in matches if r["obs"] == row["obs"]]
        if len(matches) != 1:
            raise SystemExit(f"Ambiguous controller {against!r} in the table.")
    # A small custom table can omit the environment's built-in baselines.
    opponent = matches[0] if matches else dict(row=against, kind="controller", obs="sensors", budget=0)
    check_row(opponent)
    return play(env, opponent, None, keys)


def main(argv=None):
    args, row = arguments("score", argv)
    import jax
    import numpy as np
    from physical_gym.leaderboard.protocol import PROTOCOL, instance_keys
    from physical_gym.leaderboard.stats import diff_ci

    jax.config.update("jax_default_matmul_precision", "highest")
    keys = instance_keys(PROTOCOL["dev_seed"], args.episodes)
    print(f"Playing {args.episodes} development episodes per seed.")
    ep = play(args.env, row, args.policy, keys)
    print("Mean return", float(np.mean(ep["return"])))
    print("Share of episodes with a violation", float(np.mean(ep["violation_steps"] > 0)))
    if args.against:
        ref = reference(args.env, row, args.against, keys, args.table_rows)
        diff = diff_ci(ep["return"], ref["return"])
        print(f"Mean paired return difference ({args.row} minus {args.against}) {diff['mean']}")
        print("95% interval", diff["ci"])
    return ep


if __name__ == "__main__":
    main()

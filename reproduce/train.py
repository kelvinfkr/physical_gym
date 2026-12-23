# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Train the final policy of a result row."""
import math
import os
import pickle
import shlex

from ._flags import DEFAULTS, row_flags
from ._rows import CALIBRATION, CALIBRATION_USED, allowance, arguments, check_path, check_seeds, load, publish


def report(training, card, version):
    devices = training.get("devices") or []
    flags = os.environ["XLA_FLAGS"]
    expected = row_flags(training)
    print(f"Card  {card}    Row  {', '.join(devices) or 'unknown'}")
    print(f"JAX  {version}    Row  {training.get('jax') or 'unknown'}")
    label = "Default" if expected is DEFAULTS else "Row"
    print(f"XLA_FLAGS  {flags or '(none)'}    {label}  {' '.join(expected)}")
    differences = []
    if devices and card not in devices:
        differences.append("card")
    if training.get("jax") and version != training["jax"]:
        differences.append("JAX version")
    changed = set(shlex.split(flags)) ^ set(expected)
    if changed:
        differences.append("XLA_FLAGS")
        print("Different options", *sorted({f.partition("=")[0] for f in changed}))
    if differences:
        print(f"This run differs from the row in {', '.join(differences)}.")
    return differences


def row_hashes(row, seeds):
    expected = {}

    def merge(group, hashes):
        if hashes is None:
            return
        if not isinstance(hashes, list) or len(hashes) != len(group):
            raise SystemExit("The length of params_sha256 must match its seed list.")
        for seed, digest in zip(group, hashes):
            if digest is None:
                continue
            if not isinstance(digest, str) or not digest:
                raise SystemExit(f"Invalid hash for seed {seed}.")
            if seed in expected:
                reason = "Duplicate" if digest == expected[seed] else "Conflicting"
                raise SystemExit(f"{reason} hashes for seed {seed}.")
            expected[seed] = digest

    if seeds:
        check_seeds(seeds)
    merge(seeds, row.get("params_sha256"))
    for policy in row.get("policies") or []:
        merge(policy["seeds"], policy.get("params_sha256"))
    return expected


def minimum_steps(name, cfg, mirror=False):
    """Smallest training schedule, before any separate twin scoring episodes."""
    if name == "sysid_mpc":
        return 50
    n, repeat = int(cfg.get("num_envs", 1)), int(cfg.get("action_repeat", 1))
    if n < 1 or repeat < 1:
        raise SystemExit("num_envs and action_repeat must be positive.")
    if name.startswith("shac"):
        iterations = cfg.get("critic_warmup", 0) + 1
        checkpoints = cfg.get("num_checkpoints", 1)
        if iterations > checkpoints:
            iterations = math.ceil(iterations / checkpoints) * checkpoints
        return n * cfg["horizon"] * iterations
    if mirror and name.startswith("ppo"):
        return n * cfg["num_steps"]
    if name.startswith(("ppo_dr", "ppo_recurrent")) or name == "twin_residual":
        # _fit halves the rollout down to eight, then the environment count to one.
        length = 8 if name.startswith("ppo_recurrent") else cfg["num_steps"]
        while length > 8:
            length //= 2
        return max(5, length) if name == "twin_residual" else length * repeat
    if name.startswith("tdmpc2"):
        return 4 * cfg["horizon"] * n * repeat
    if name.startswith("pets") or name.startswith("mbpo") and not cfg.get("model_free"):
        return 2 * n * repeat
    if name.startswith("dreamer"):
        # Small budgets reduce the batch to one environment. One window and
        # one collection cycle must fit before the first gradient step.
        length = cfg.get("batch_length", 32)
        warm = max(length + 1, cfg.get("warmup_steps", 0) // repeat)
        collect = math.ceil(cfg.get("batch_size", 32) * length / cfg["train_ratio"] - 1e-9)
        return (warm + collect) * repeat
    return n * repeat


def training_config(name, config, steps, full):
    if steps == full:
        return config
    short = config.copy()
    if name.startswith(("ppo_dr", "shac")):
        # The frozen wrappers supply the remaining allowance after scoring.
        short.pop("twin_steps", None)
    if name.startswith("shac"):
        short.pop("iterations", None)
    if name == "twin_residual":
        short["twin_steps"] = steps
    return short


def trained_steps(run, learner, reserved):
    if learner.uses_plant:
        return int(run.plant_steps)
    total = run.model_steps if "_in_pinn" in learner.name else run.twin_steps
    return int(total) - reserved


def train_long(row, steps, seeds):
    """The long runs train one seed after the other."""
    from .exam.leaderboard.learners import Trained
    from .long_rocket import train
    runs = []
    for seed in seeds:
        params, flown = train(row, steps, seed)
        runs.append(Trained(None, params, flown, {}))
    return runs, row["config"]


def main(argv=None):
    args, row = arguments("train", argv)
    groups = args.groups
    registered = [s for group in groups for s in group]
    expected = row_hashes(row, registered)
    seeds = args.seeds or registered
    if not seeds:
        raise SystemExit("This row lists no training seeds. Supply --seeds.")
    if seeds != registered:
        groups = [seeds]

    import jax
    import numpy as np
    from physical_gym.leaderboard.long_runs import digests
    from physical_gym.leaderboard.protocol import PROTOCOL
    from .exam.leaderboard.run import optics, run_learner

    jax.config.update("jax_default_matmul_precision", "highest")
    differences = report(row.get("training") or {}, jax.devices()[0].device_kind, jax.__version__)
    task, learner = load(args.env, row)
    full = allowance(row, learner)
    steps = full if args.steps is None else args.steps
    name = args.row.split("+")[0]
    mirror = bool(optics(args.env, args.row))
    reserved = 0
    if not mirror and name.startswith(("ppo_dr", "shac")):
        reserved = PROTOCOL["twin_score_episodes"] * int(task.pair.episode_steps)
    config = training_config(name, row["config"], steps, full)
    if long := row["budget"] == "long":
        from .long_rocket import ENV, unit
        if args.env != ENV or name != "ppo":
            raise SystemExit("There is no long training program for this row.")
        minimum = unit(row)
    else:
        minimum = reserved + minimum_steps(name, {**learner.defaults, **config}, mirror)
    if steps != full and not minimum <= steps < full:
        raise SystemExit(f"Use at least --steps {minimum} for {args.row} and at most {full} steps.")

    stem = args.stem
    if steps != full or seeds != registered:
        stem += f"__{steps}__{'_'.join(map(str, seeds))}"
    path = args.out / f"{stem}.policies.pkl"
    check_path(path)
    per_seed, trained, flagged = [], [], []
    for group in groups:
        print(f"Training for up to {steps} steps per seed. Seeds", *group, flush=True)
        runs, cfg = train_long(row, steps, group) if long else run_learner(task, learner, config, steps, group)
        if len(runs) != len(group):
            raise SystemExit("The trainer did not return one policy per seed.")
        for seed, r in zip(group, runs):
            actual = trained_steps(r, learner, reserved)
            if steps != full and not 0 < actual <= steps - reserved:
                raise SystemExit(f"Seed {seed} trained for {actual} steps outside the requested allowance.")
            if name == "sysid_mpc" and steps == CALIBRATION and actual != CALIBRATION_USED:
                raise SystemExit(f"Seed {seed} calibrated on {actual} steps. The row used {CALIBRATION_USED}.")
            print("Seed", seed, "plant_steps", r.plant_steps, "twin_steps", r.twin_steps, "model_steps", r.model_steps,
                  "steps_trained", actual)
            finite = r.extra.get("finite_gradients", 1.0)
            stop = bool(finite < 1.0)
            if stop:
                print(f"WARNING: Seed {seed} triggered the trainer's stop condition "
                      f"({1 - finite:.2%} non-finite updates). Saving the policy anyway.")
            flagged.append(stop)
            trained.append(actual)
            per_seed.append(r.policy_params)

    stack = jax.numpy.stack if learner.name == "sysid_mpc" else np.stack
    params = jax.tree.map(lambda *x: np.asarray(stack(x)), *per_seed)
    hashes = digests(params, len(seeds))
    saved = dict(env=args.env, policy=args.row, obs=row["obs"], budget=row["budget"],
                 config=cfg, seeds=seeds, params=params, steps_requested=steps,
                 steps_trained=trained, stop_condition=flagged)
    publish(path, pickle.dumps(saved))
    print("Policy saved in", path)
    if differences:
        print("For matching hashes, use the card, JAX version and XLA flags of the row.")
    if len(seeds) < len(registered) and not long:
        print("The row was trained with all its seeds side by side. With fewer seeds the last digits can differ.")
    for seed, digest in zip(seeds, hashes):
        if steps != full:
            result = "No comparison. This run used fewer steps."
        elif not expected.get(seed):
            result = "the row lists no hash"
        elif digest == expected[seed]:
            result = "matches the row"
        else:
            result = "differs from the row"
        print(f"Seed {seed} SHA-256 {digest}  {result}")
    return path


if __name__ == "__main__":
    main()

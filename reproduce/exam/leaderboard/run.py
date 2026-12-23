# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Train a registered setting and keep the final policy of every seed."""
from __future__ import annotations

import numpy as np

from physical_gym.leaderboard.precision import full_precision
from .learners import benchmark_learners, resolve
from .tasks import load_task
from ..runs import envs


def _seed(root: int, i: int) -> int:
    """Training seeds and tuning seeds never meet, and neither meets the evaluation keys."""
    return int(np.random.SeedSequence([root, i]).generate_state(1)[0] >> 1)


def settings_from_json(settings: dict) -> dict:
    """JSON has no tuples, and a setting of the program must be hashable."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in settings.items()}


def method(name):
    return name.split("+")[0].removesuffix("_20m")


def task_for(env, name, obs):
    ln = benchmark_learners(env).get(name)
    if ln and ln.raw and ln.view:
        return ln.view(load_task(env))
    if ln and not ln.raw and (ln.uses_plant or not ln.plans):
        short = {full: s for s, full in envs.ENVS.items()}.get(env)
        if short:
            return envs.load(short, obs, method(name))
    return load_task(env, obs)


def optics(env, name):
    if env.startswith("adaptive-optics-"):
        from .tuning.ao.task import METHODS
        return METHODS.get(name) or METHODS.get(name.split("+best_of_")[0])
    return None


def reward_shift(env, value):
    """Recover the unrounded mean used in training when the row lists six decimals."""
    if value:
        from .tuning.ao.common import rollout, tune_keys
        sensors = load_task(env)
        shift = float(rollout(sensors.pair.plant, sensors.baselines["rule"], tune_keys(64))["ret"].mean()) / 1000
        if round(shift, 6) == value:
            return shift
    return value


@full_precision
def run_learner(task, learner, config, steps, seeds):
    """Return the trained runs and the resolved settings in file order."""
    name = learner.name
    cfg = resolve({**learner.defaults, **settings_from_json(config)}, task.gamma)
    if optics(task.name, name):
        # The mirror programs take the training seeds directly.
        cfg["reward_shift"] = reward_shift(task.name, cfg["reward_shift"])
        runs = learner.train(task.pair, [cfg] * len(seeds), steps, seeds)
    elif name == "sysid_mpc":
        from ..mbrl.control.search_battery import calibrated
        cfg = settings_from_json(config)
        runs = calibrated(task, cfg, steps, seeds)
    else:
        # A different batch size can change the last bits of a reduction.
        size = 5 if name == "tdmpc2" else len(seeds)
        runs = []
        for i in range(0, len(seeds), size):
            group = seeds[i:i + size]
            runs.extend(learner.train(task.pair, [cfg] * len(group), steps, [_seed(s, 0) for s in group]))
    if max(r.plant_steps for r in runs) > (steps if learner.uses_plant else 0):
        raise RuntimeError(f"{name} exceeded its plant budget")
    return runs, cfg

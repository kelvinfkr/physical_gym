# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Battery planners read the environment's own observations.
The oracle reference also sees the true cell state on the same instances."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

from ...learners import Learner, Trained


def _oracle(S, notes) -> Learner:
    task_of = lambda pair: SimpleNamespace(pair=pair, raw_plant=pair.plant)

    def train(pair, configs, steps, seeds):
        made = [S.registered(task_of(pair), "oracle_mpc", c) for c in configs]
        return [Trained(policy, params, 0, {"step": [], "return": [], "episodes": []}) for _, policy, params in made]

    def view(task):
        return dataclasses.replace(task, obs="full", shown=S.program(task_of(task.pair), "oracle_mpc", S.DEFAULTS["oracle_mpc"])[0])
    return Learner("oracle_mpc", "reference", S.LABEL["oracle_mpc"], "projected Newton shooting with the true state and parameters; mbrl/control/oracle_mpc.py", dict(S.DEFAULTS["oracle_mpc"]), notes, [{}],
                   train, uses_plant=False, plans=True, obs=("full",), raw=True, view=view)


def learners(env: str) -> dict[str, Learner]:
    from ....runs import planner_entry
    from ....mbrl.control import entry as control, search_battery as S
    planners = planner_entry.learners(env)
    own = {k: dataclasses.replace(x, raw=True) for k, x in control.learners(env).items()}
    return {**planners, **own, "oracle_mpc": _oracle(S, control.NOTES)}

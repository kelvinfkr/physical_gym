# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Battery controllers and calibration.

``sysid_mpc`` spends plant steps on calibration, one calibration per training seed, and has policies to store. The others learn nothing: the runs of several
seeds are the same controller. ``oracle_mpc`` is not here: it needs a plant that shows its complete state, which no observation level of the
environment does; see ``search_battery.registered``.
"""
from __future__ import annotations

from types import SimpleNamespace

import jax

from ...leaderboard.learners import Learner, Trained
from . import battery

STEPS = 1000               # plant steps of one calibration: what the search and the scores used
REFERENCE = {"ilqr": "ICRA 2014 and IROS 2012", "grad_mpc": "projected Newton shooting"}
NOTES = ["plans in the twin over the charge still to be delivered, from the state reconstructed by the environment's estimator",
         "the integrations inside each decision are not counted as twin steps"]


def _train(algo: str):
    def train(pair, configs, steps, seeds):
        from physical_gym.core.rollout import Policy
        from .battery_sysid import calibrate
        from .search_battery import registered, with_numbers
        task, out = SimpleNamespace(pair=pair, raw_plant=pair.plant), []
        for c, seed in zip(configs, seeds):
            used, extra, prior = 0, {}, None
            if algo == "sysid_mpc":
                with jax.default_matmul_precision("highest"):
                    prior, used, report = calibrate(pair, None, jax.random.PRNGKey(int(seed)), min(int(steps), STEPS))
                prior, extra = with_numbers(prior, c), {"plan": report}
            _, policy, params = registered(task, algo, c, prior)
            out.append(Trained(Policy(_precise(policy.apply), policy.init_carry), params, used, {"step": [], "return": [], "episodes": []}, extra=extra))
        return out
    return train


def _precise(apply):
    def f(*a):
        with jax.default_matmul_precision("highest"):
            return apply(*a)
    return f


def learners(env: str = battery.ENV) -> dict[str, Learner]:
    if env != battery.ENV:
        return {}
    from .search_battery import DEFAULTS, LABEL
    label = {**LABEL, "sysid_mpc+nocal": "The planner of sysid_mpc without its calibration"}
    return {a: Learner(a, "T2", label[a], REFERENCE.get(a, REFERENCE["grad_mpc"]), dict(DEFAULTS[a.removesuffix("+nocal")]), NOTES, [{}], _train(a),
                       uses_plant=a == "sysid_mpc", plans=True, obs=("sensors",)) for a in ("ilqr", "grad_mpc", "sysid_mpc", "sysid_mpc+nocal")}

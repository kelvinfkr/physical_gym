# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
from __future__ import annotations


import jax

from ..leaderboard.learners import Learner, Trained, planner_steps
from . import envs
from .plan_search import LABEL, SECOND_MARGIN, TASK_DEFAULTS, planner_config

PAPER = {"cem": "arXiv:2008.06389; settings in mbrl/planners.py", "mppi": "arXiv:1707.02342; settings in mbrl/planners.py"}
NOTES = ["plans in the twin from the state reconstructed by the environment's estimator",
         "the search inside each decision is not counted as twin steps"]


def _tuples(s: dict) -> dict:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in s.items()}


def _train(env: str, algo: str):
    def train(pair, configs, steps, seeds):
        from physical_gym.core.rollout import Policy
        from ..mbrl.planners import mpc_policy, train as twin_parameters
        out = []
        for c in configs:
            cfg = planner_config(algo, _tuples(c), env)
            policy = mpc_policy(pair, cfg)
            params = twin_parameters(pair, cfg, jax.random.PRNGKey(0), 0)[0]
            out.append(Trained(Policy(policy.apply, policy.init_carry), params, 0, {"step": [], "return": [], "episodes": []},
                               extra={"twin_steps_per_decision": planner_steps(cfg)}))
        return out
    return train


def learners(env: str = "loon-balloon-v2") -> dict[str, Learner]:
    short = {v: k for k, v in envs.ENVS.items()}.get(env, env)
    out = {}
    for algo in TASK_DEFAULTS[short]:
        defaults = dict(TASK_DEFAULTS[short][algo])
        if short in SECOND_MARGIN and "limit_margin" in defaults:
            defaults["limit_margin_2"] = 0.0
        out[algo] = Learner(algo, "T2", LABEL[algo], PAPER[algo.split("_")[0]], defaults, NOTES, [{}], _train(short, algo), uses_plant=False, plans=True, obs=("sensors",))
        if algo.startswith("mppi") and short in ("battery", "tokamak"):
            from .learners import in_pinn
            out[f"{algo}_in_pinn"] = in_pinn(out[algo], f"{algo}_in_pinn")
    return out

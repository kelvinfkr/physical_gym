# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Settings of the sampling planners."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from physical_gym.core.rollout import Policy

SECOND_MARGIN = {"battery": ("uniform", 0.0, 0.05)}
LABEL = {"cem_on_twin_rule": "iCEM correction on top of a rule tuned in the twin", "mppi_on_twin_rule": "MPPI correction on top of a rule tuned in the twin",
         "cem": "iCEM planning in the twin", "mppi": "MPPI planning in the twin", "cem_on_rule": "iCEM correction on top of the rule",
         "mppi_on_rule": "MPPI correction on top of the rule", "rule_margin": "Tuned rule with a searched margin"}
_LOON_DEFAULT = dict(plan=("time", 48, 1), plan_gamma=0.98, search=(256, 5), particles=8, init_std=0.6)
TASK_DEFAULTS = {"loon": {"cem": {**_LOON_DEFAULT, "noise_beta": 2.0}, "mppi": {**_LOON_DEFAULT, "temperature": 1.0}, "cem_on_rule": {**_LOON_DEFAULT, "noise_beta": 2.0, "residual_scale": 0.5},
                          "mppi_on_rule": {**_LOON_DEFAULT, "temperature": 1.0, "residual_scale": 0.5}}}
# Tokamak: corrections of a few hundredths of the voltage limits on the linear-quadratic controller, which also acts inside a plan. The fast
# in-vessel coil pair (last action) stays with that controller. A plan covers 5 to 20 ms in steps of 0.1 ms.
_TOK_DEFAULT = dict(limit_margin=0.02, limit_weight=30.0, plan=("time", 10, 10), search=(96, 5), particles=4, init_std=0.5, residual_scale=0.01)
TASK_DEFAULTS["tokamak"] = {"cem_on_lqg": {**_TOK_DEFAULT, "noise_beta": 2.0}, "mppi_on_lqg": {**_TOK_DEFAULT, "temperature": 1.0}}
LABEL |= {"cem_on_lqg": "iCEM correction on top of the linear-quadratic controller", "mppi_on_lqg": "MPPI correction on top of the linear-quadratic controller"}
_BAT_DEFAULT = dict(limit_margin=0.0, limit_weight=1.0, plan=("progress", 12, 10, 200), search=(200, 5), particles=16, init_std=0.5)
TASK_DEFAULTS["battery"] = {}
for _a, _own0 in (("cem", {"noise_beta": 2.0}), ("mppi", {"temperature": 1.0})):
    TASK_DEFAULTS["battery"][_a] = {**_BAT_DEFAULT, **_own0}
    for _b in ("_on_rule", "_on_twin_rule"):
        TASK_DEFAULTS["battery"][_a + _b] = {**_BAT_DEFAULT, **_own0, "residual_scale": 0.3}
# Tokamak: the charge for losing the plasma counts the steps that are left. Past the end of the shot it would turn into a reward.
FIXED = {"loon": dict(stop_at_limit=True, search_batch=64, base_in_plan="held"), "tokamak": dict(stop_at_limit=True)}


def _scaled_rule(rule, factor):
    """The physical action (zero at -1) times ``factor``. Meaningful where -1 means "nothing", as in the battery task."""
    def apply(pp, c, obs, first, key):
        a, c = rule.apply(pp, c, obs, first, key)
        return jax.tree.map(lambda x: jnp.clip((x + 1.0) * factor - 1.0, -1.0, 1.0), a), c
    return Policy(apply, rule.init_carry)


def margin_rule(task, setting):
    if not task.name.startswith("battery-fastcharge"):
        raise SystemExit("rule_margin is defined for the battery task only")
    return _scaled_rule(task.baselines["rule"], setting["factor"])


def planner_config(algo: str, s: dict, env: str = ""):
    """The planner's ``Config`` for a setting of the search."""
    from ..mbrl.planners import Config
    s = dict(s)
    samples, iterations = s.pop("search")
    if "limit_margin_2" in s:
        s["limit_margin"] = (s["limit_margin"], s.pop("limit_margin_2"))
    kind, horizon, hold, *rollout = s.pop("plan")
    if env == "tokamak":
        s["residual_scale"] = (s["residual_scale"],) * 17 + (0.0,)
    base = next((b for b in ("twin_rule", "rule", "lqg") if algo.endswith("_on_" + b)), "none")
    s.update(plan_over=kind, horizon=horizon, hold=hold, rollout=rollout[0] if rollout else 0)
    return Config(planner="icem" if algo.startswith("cem") else "mppi", samples=samples, elites=max(4, samples // 10), iterations=iterations,
                  base=base, **FIXED.get(env, {}), **s)

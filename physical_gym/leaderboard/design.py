# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""What was known about the plant when a method was designed and tuned, beside what its policy may read while it acts.

The policies are kept from the true state by a test. That says nothing about the search behind them: a charging profile found by gradient
descent through the equations of the plant has used more than its instruments. Every registered row therefore carries ``design_access``, one of ``LEVELS``:

none                 nothing, as for random actions
twin                 the twin alone
readings_and_steps   instruments, rewards and steps of the plant, and possibly the twin
plant_model_in_ranges  as before, and the range of the search or the grid was set after looking at something that had used the model of the plant; the choice within it was not
plant_model          tables, gradients, true parameters or true states of the plant went into the final settings or into a part of the method

A method has at least the level of the controller it corrects or starts from. The registered value may be higher than the one that follows from ``access``, never lower.

The rule that a method has to beat is not chosen by this: a win still means all versions, see ``rules_to_beat`` in the protocol. ``SAME_INFORMATION`` names one more comparison, reported beside
it: the version of the rule with the highest mean return on development episodes among those that did not use the model of the plant; on the balloon and the tokamak every version did, in one part or another. Fixed on 2026-12-23, before any official score.
"""
from __future__ import annotations

LEVELS = ("none", "twin", "readings_and_steps", "plant_model_in_ranges", "plant_model")
ACCESS = {
    "battery-fastcharge-v1": {"rule": "plant_model_in_ranges", "rule_within_limit": "plant_model_in_ranges", "rule_taper_over_cap": "readings_and_steps", "rule_over_cap": "plant_model", "twin_mpc": "plant_model", "twin_mpc_cautious": "plant_model", "twin_rule": "twin"},
    "loon-balloon-v2": {"rule": "plant_model", "rule_over_cap": "plant_model", "rule_forecast_only": "plant_model", "station_seeker": "plant_model", "twin_mpc": "plant_model"},
    "rocket-landing-v1": {"rule": "plant_model", "rule_cem": "plant_model", "rule_over_cap": "plant_model", "rule_twin": "twin", "rule_twin_cem": "twin", "rule_twin_over_cap": "twin", "twin_mpc": "plant_model"},
    "adaptive-optics-v1": {"rule": "readings_and_steps", "rule_more_tuning": "readings_and_steps", "integrator": "readings_and_steps", "wiener": "plant_model_in_ranges", "lqg": "plant_model_in_ranges", "twin_mpc": "plant_model"},
    "tokamak-v2": dict.fromkeys(("rule", "rule_over_cap", "lqg", "twin_mpc"), "plant_model"),
    "tokamak-lsn-v2": dict.fromkeys(("rule", "rule_over_cap", "lqg", "twin_mpc"), "plant_model"),
}
WHY = {
    ("battery-fastcharge-v1", "rule_over_cap"): "gradient descent on 23 knots of the current through the equations of the plant",
    **{("rocket-landing-v1", r): "carries the plant's nominal aerodynamic tables" for r in ("rule", "rule_cem", "rule_over_cap")},
    ("rocket-landing-v1", "twin_mpc"): "settings from the twin alone, but the structure of its state filter was chosen with errors against the true state of the plant, and a study in which single estimates were replaced by that state guided its design",
    **{("battery-fastcharge-v1", r): "the grid was laid by hand after two tuned rules had been seen, one of them found with gradients of the plant" for r in ("rule", "rule_within_limit")},
    **{("loon-balloon-v2", r): "four terms were added to the error model of the state filter after its errors against the true state of the plant had been seen; "
       "a table of climb and descent rates, copied by hand from a print of both simulators, used their true pressure" for r in ("rule", "rule_over_cap")},
    ("loon-balloon-v2", "rule_forecast_only"): "a table of climb and descent rates, copied by hand from a print of both simulators, used their true pressure",
    ("loon-balloon-v2", "station_seeker"): "settings chosen on the output of an earlier state filter whose error levels had been set with the true state of the plant",
    ("loon-balloon-v2", "twin_mpc"): "four terms were added to the error model of the state filter after its errors against the true state of the plant had been seen; its settings were searched again in full on the present filter",
    **{("battery-fastcharge-v1", r): "three quantities were added to the state filter, and a reading of the thermometer at every step, after its errors against the true state of the plant had been seen" for r in ("twin_mpc", "twin_mpc_cautious")},
    ("adaptive-optics-v1", "twin_mpc"): "weights from the twin alone, but the limits of the actuators were moved into the solver after a comparison with a controller that knew the true parameters",
    **{("adaptive-optics-v1", r): "the floor of the noise and the weight on movements entered the search after a reference with the true parameters had been seen" for r in ("wiener", "lqg")},
    **{(e, r): "the structure of the state filter was chosen with its errors against the true state of the plant (64,000 plant steps), its numbers were fitted on the twin alone; " + why
       for e in ("tokamak-v2", "tokamak-lsn-v2") for r, why in {
           "rule": "the structure of the rule was changed after lost shots had been sorted by the true state of the plant, its gains come from the twin",
           "rule_over_cap": "the structure of the rule was changed after lost shots had been sorted by the true state of the plant, its gains come from the twin",
           "lqg": "the range of the weights followed a scan by hand on the plant that also ran on the true state, the weights come from the twin",
           "twin_mpc": "its form was corrected after runs on the true state of the plant, its three parameters come from the twin"}.items()},
}
SAME_INFORMATION = {"battery-fastcharge-v1": "rule_taper_over_cap", "rocket-landing-v1": "rule_twin_over_cap", "adaptive-optics-v1": "rule_more_tuning"}


# State filters whose structure or range of settings goes back to errors against the true state of the plant. Every row that reads such a filter has at least this level:
# the observation ``belief`` and the planners that start from the reconstructed state.
FILTER = {
    "battery-fastcharge-v1": ("plant_model", "three quantities were added to the state filter, and a reading of the thermometer at every step, after its errors against the true state of the plant had been seen"),
    "loon-balloon-v2": ("plant_model", "four terms were added to the error model of the state filter after its errors against the true state of the plant had been seen"),
    "rocket-landing-v1": ("plant_model", "the structure of the state filter was chosen with errors against the true state of the plant"),
    "adaptive-optics-v1": ("plant_model_in_ranges", "the estimator was chosen on the twin alone, but the range of its memory and of its ridge penalty was set after the errors of an earlier version against the true wavefront of the plant had been seen"),
    **dict.fromkeys(("tokamak-v2", "tokamak-lsn-v2"), ("plant_model", "the structure of the state filter was chosen with its errors against the true state of the plant (64,000 plant steps)")),
}
PLANNERS = ("cem", "mppi", "ilqr", "grad_mpc", "sysid_mpc")          # those that start from the reconstructed state, whatever they are built on


def uses_filter(policy: str, obs: str | None = None) -> bool:
    name = policy.split("+")[0]
    return obs == "belief" and name not in ("random", "idle") or name.startswith(PLANNERS)


def why(env: str, policy: str, obs: str | None = None) -> str | None:
    """The reason behind the level of a controller, or of a method that reads the filter."""
    return WHY.get((env, policy.split("+")[0])) or (FILTER[env][1] if env in FILTER and uses_filter(policy, obs) else None)


def highest(*levels: str) -> str:
    return max(levels, key=LEVELS.index)


def access(env: str, policy: str, base: str | None = None, uses_plant: bool = True, obs: str | None = None) -> str | None:
    """The level that follows from the name: that of a controller, or of a learner or planner with its base. None for a controller nobody has looked at."""
    from .files import BUILT_ON
    from .rows import GROUPS, _SAMPLING
    name = policy.split("+")[0]
    if name in ("random", "idle"):
        return "none"
    if name in GROUPS["true_state"][1]:
        return "plant_model"
    known = ACCESS.get(env, {})
    if name in known:
        return known[name]
    learners = [p for g in ("model_free", "model_based", "surrogate", "corrections") for p in GROUPS[g][1]]
    if name not in (*learners, *_SAMPLING, *PLANNERS, *BUILT_ON):
        return None
    below = BUILT_ON.get(name) if base in (None, "none") else base
    own = highest("readings_and_steps" if uses_plant else "twin", *([FILTER[env][0]] if env in FILTER and uses_filter(policy, obs) else []))
    return own if below is None else highest(own, known[below]) if below in known else None


def problem(row: dict, uses_plant: bool) -> str | None:
    """Why the ``design_access`` of a registered row cannot stand."""
    env, stated = row["env"], row.get("design_access")
    if env not in ACCESS:
        return None
    if stated not in LEVELS:
        return f"design_access is {stated!r}, not one of {', '.join(LEVELS)}"
    least = access(env, row["policy"], (row.get("config") or {}).get("base"), uses_plant, row.get("obs"))
    if least is None:
        return "nobody has stated what the controller below it was designed with, see design.ACCESS"
    return f"design_access is {stated}, but its base or its own training used {least}" if LEVELS.index(stated) < LEVELS.index(least) else None

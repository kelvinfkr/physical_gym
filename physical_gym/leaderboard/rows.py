# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The methods and environments of the tables, and the result files behind them."""
from __future__ import annotations

import math
from pathlib import Path

from . import long_runs, opponents, protocol as P, sealed
from .files import read, result_path


def load(results: Path, paper: bool = True) -> dict[str, dict[tuple[str, str, int], dict]]:
    """{env: {(policy, obs, budget): result}}; policies without plant steps have budget 0. Long runs are not among them."""
    envs: dict = {}
    for f in sorted(Path(results).glob("*/*.json")):
        r = read(f)
        if long_runs.is_long(r):
            continue
        if r["protocol_sha256"] != P.PROTOCOL_SHA256 or r["eval_set_sha256"] != sealed.expected(r["env"], paper) or not r["official"]:
            raise SystemExit(f"{f}: not an official result of the current protocol")
        b = r["plant_steps"]["budget"]
        if f != result_path(results, r["env"], r["policy"], b, r["obs"]):
            raise SystemExit(f"{f}: file name does not match its content")
        envs.setdefault(r["env"], {})[r["policy"], r["obs"], b] = r
    return envs

ROWS = {  # policy -> (tier, label); learners not listed here are appended when a result exists
    "random": ("reference", "Random"), "idle": ("reference", "Do nothing"), "rule": ("reference", "Tuned rule"), "rule_twin": ("reference", "Rule tuned on the twin only"),
    "rule_cem": ("reference", "Rule tuned with more settings than allowed"), "rule_twin_cem": ("reference", "Rule tuned on the twin only, with more settings than allowed"),
    **dict.fromkeys(("rule_over_cap", "rule_more_tuning"), ("reference", "Tuned rule, tuned beyond the ceiling")), "rule_twin_over_cap": ("reference", "Rule tuned on the twin only, tuned beyond the ceiling"),
    "rule_taper_over_cap": ("reference", "Tapered charging rule, tuned beyond the ceiling"), "integrator": ("reference", "Leaky integrator"), "rule_forecast_only": ("reference", "Rule on the published forecast, tuned on its own"), "station_seeker": ("reference", "Published station-seeking rule, tuned"),
    "twin_mpc": ("reference", "MPC on the twin"), "twin_mpc_cautious": ("reference", "MPC on the twin with a safety margin"), "lqg": ("T2", "LQG"), "wiener": ("T2", "Fixed Wiener predictor"), "ilqr": ("T2", "iLQR"), "grad_mpc": ("T2", "Gradient MPC in the twin"),
    "cem": ("T2", "iCEM planning in the twin"), "mppi": ("T2", "MPPI planning in the twin"), "sysid_mpc": ("T2", "MPC on the calibrated twin"),
    "ppo": ("T0", "PPO"), "ppo_recurrent": ("T0", "Recurrent PPO"), "sac": ("T0", "SAC"), "td3": ("T0", "TD3"), "dqn": ("T0", "DQN"), "pqn": ("T0", "PQN"),
    "ppo_dr": ("T2", "PPO in the randomised twin, 4 million twin steps"), "ppo_dr_20m": ("T2", "PPO in the randomised twin, 20 million twin steps"), "residual": ("T3", "Residual TD3 on the rule"), "ppo_on_rule": ("T3", "PPO on the rule"), "sac_on_rule": ("T3", "SAC on the rule"), "shac_on_rule": ("T3", "SHAC in the twin on the rule, 4 million twin steps"), "shac_on_rule_20m": ("T3", "SHAC in the twin on the rule, 20 million twin steps"), "mbpo_on_rule": ("T3", "MBPO on the rule"), "tdmpc2_on_rule": ("T3", "TD-MPC2 on the rule"),
    "residual_on_twin_mpc": ("T3", "Residual TD3 on the MPC"), "ppo_on_twin_mpc": ("T3", "PPO on the MPC"), "sac_on_twin_mpc": ("T3", "SAC on the MPC"),
    "shac_on_twin_mpc": ("T3", "SHAC in the twin on the MPC, 4 million twin steps"), "shac_on_twin_mpc_20m": ("T3", "SHAC in the twin on the MPC, 20 million twin steps"),
    "residual_on_lqg": ("T3", "Residual TD3 on LQG"), "ppo_on_lqg": ("T3", "PPO on LQG"), "sac_on_lqg": ("T3", "SAC on LQG"), "ppo_recurrent_on_lqg": ("T3", "Recurrent PPO on LQG"), "ppo_recurrent_on_rule": ("T3", "Recurrent PPO on the rule"), "cem_on_rule": ("T2", "iCEM in the twin around the rule"), "mppi_on_rule": ("T2", "MPPI in the twin around the rule"),
    "cem_on_lqg": ("T2", "iCEM in the twin around LQG"), "mppi_on_lqg": ("T2", "MPPI in the twin around LQG"),
    "shac_on_lqg": ("T3", "SHAC in the twin on LQG, 4 million twin steps"), "shac_on_lqg_20m": ("T3", "SHAC in the twin on LQG, 20 million twin steps"), "dreamer_on_rule": ("T3", "DreamerV3 (small) on the rule"), "pets_on_rule": ("T3", "PETS on the rule"),
    "ppo_dr_on_rule": ("T3", "PPO in the randomised twin on the rule, 4 million twin steps"), "ppo_dr_on_rule_20m": ("T3", "PPO in the randomised twin on the rule, 20 million twin steps"),
    "residual_on_rule_over_cap": ("T3", "Residual TD3 on the rule tuned beyond the ceiling"), "ppo_on_rule_over_cap": ("T3", "PPO on the rule tuned beyond the ceiling"), "sac_on_rule_over_cap": ("T3", "SAC on the rule tuned beyond the ceiling"),
    "cem_on_twin_rule": ("T2", "iCEM in the twin around the rule tuned on the twin"), "mppi_on_twin_rule": ("T2", "MPPI in the twin around the rule tuned on the twin"),
    "shac": ("T2", "SHAC in the twin, 4 million twin steps"), "shac_20m": ("T2", "SHAC in the twin, 20 million twin steps"), "mbpo": ("T1", "MBPO"), "pets": ("T1", "PETS"), "tdmpc2": ("T1", "TD-MPC2"), "dreamer": ("T1", "DreamerV3 (small)"),
    "twin_residual": ("T3", "PPO on the rule in the twin corrected by plant data"),
    "ppo_in_pinn": ("surrogate", "PPO in a physics-informed network"), "sac_in_pinn": ("surrogate", "SAC in a physics-informed network"), "shac_in_pinn": ("surrogate", "SHAC in a physics-informed network"),
    "mppi_in_pinn": ("surrogate", "MPPI planning in a physics-informed network"), "mppi_on_lqg_in_pinn": ("surrogate", "MPPI in a physics-informed network around LQG"),
    "mppi_on_rule_in_pinn": ("surrogate", "MPPI in a physics-informed network around the rule"), "mppi_on_twin_rule_in_pinn": ("surrogate", "MPPI in a physics-informed network around the rule tuned on the twin"),
    "ppo_in_twin": ("T2", "PPO in the twin"), "sac_in_twin": ("T2", "SAC in the twin"),
    "rule_within_limit": ("reference", "Rule within 36 settings that keeps to the same limit on violations"),
    "oracle_mpc": ("reference", "MPC that knows the true state and parameters"),
    "oracle": ("reference", "Best charging profile of each cell, true cell known")}
_LOON, _ROCKET = ("loon-balloon-v1", "loon-balloon-v2"), ("rocket-landing-v0", "rocket-landing-v1")
_AO = ("adaptive-optics-v1", "adaptive-optics-modal14-v1")
ONLY = {"oracle": ("battery-fastcharge-v1",), "rule_within_limit": ("battery-fastcharge-v1",), "rule_over_cap": ("battery-fastcharge-v1", *_ROCKET, *_LOON, "tokamak-v2", "tokamak-lsn-v2"), "rule_taper_over_cap": ("battery-fastcharge-v1",), "twin_mpc_cautious": ("battery-fastcharge-v1",), **dict.fromkeys(("residual_on_lqg", "ppo_on_lqg", "ppo_recurrent_on_lqg", "sac_on_lqg"), ("tokamak-v2",)),
        **dict.fromkeys(("residual_on_rule_over_cap", "ppo_on_rule_over_cap", "sac_on_rule_over_cap"), ("battery-fastcharge-v1", *_LOON)),
        **dict.fromkeys(("residual_on_twin_mpc", "shac_on_twin_mpc", "shac_on_twin_mpc_20m"), _AO), **dict.fromkeys(("ppo_on_twin_mpc", "sac_on_twin_mpc"), ("battery-fastcharge-v1", *_AO)), "rule_more_tuning": _AO, "rule_twin_over_cap": _ROCKET,
        "rule_cem": _ROCKET, "rule_twin_cem": _ROCKET, "integrator": _AO, "wiener": _AO,
        "rule_forecast_only": _LOON, "station_seeker": _LOON,
        **dict.fromkeys(("cem_on_lqg", "mppi_on_lqg"), ("tokamak-v2",)), **dict.fromkeys(("shac_on_lqg", "shac_on_lqg_20m"), ("tokamak-v2", *_AO)), **dict.fromkeys(("dreamer_on_rule", "pets_on_rule"), _AO), **dict.fromkeys(("ppo_dr_on_rule", "ppo_dr_on_rule_20m"), ("battery-fastcharge-v1", *_AO)),
        **dict.fromkeys(("sac_in_pinn", "shac_in_pinn", "sac_in_twin"), ("battery-fastcharge-v1", "tokamak-v2")), **dict.fromkeys(("ppo_in_pinn", "ppo_in_twin"), ("battery-fastcharge-v1", "loon-balloon-v2", "rocket-landing-v1", "adaptive-optics-v1", "tokamak-v2")), **dict.fromkeys(("mppi_in_pinn", "mppi_on_rule_in_pinn", "mppi_on_twin_rule_in_pinn"), ("battery-fastcharge-v1",)), "mppi_on_lqg_in_pinn": ("tokamak-v2",)}
"""References that only some environments have."""
_SAMPLING = ("cem", "mppi", "cem_on_rule", "mppi_on_rule", "cem_on_twin_rule", "mppi_on_twin_rule")
NOT_CONNECTED = dict.fromkeys(_ROCKET, (_SAMPLING, "general sampling planners (iCEM, MPPI) are not connected to this environment: its state filter gives the mean and spread of 16 quantities, "
                                       "from which no complete twin state can be drawn; the planner of the environment stands in the row \"MPC on the twin\""))
"""{environment: (methods, why)} for methods that cannot run there. They have not failed, they have not been tried."""
ONLY |= {p: tuple(e for e in P.EVAL_SETS if p not in NOT_CONNECTED.get(e, ((),))[0]) for p in _SAMPLING}
GROUPS = {  # group -> (title, policies), the row blocks of the summary table
    "reference": ("References", ("random", "idle", "rule", "rule_twin", "rule_cem", "rule_twin_cem", "rule_over_cap", "rule_taper_over_cap", "rule_more_tuning", "rule_twin_over_cap", "integrator", "rule_forecast_only", "station_seeker")),
    "classical": ("Classical control", ("twin_mpc", "twin_mpc_cautious", "lqg", "wiener", "ilqr", "grad_mpc", "cem", "mppi", "sysid_mpc")),
    "model_free": ("Model-free learning", ("ppo", "ppo_recurrent", "sac", "td3", "dqn", "pqn", "ppo_dr", "ppo_dr_20m")),
    "model_based": ("Model-based learning", ("shac", "shac_20m", "mbpo", "pets", "tdmpc2", "dreamer")),
    "surrogate": ("Trained or planned in a physics-informed network, scored on the plant", ("ppo_in_pinn", "sac_in_pinn", "shac_in_pinn", "mppi_in_pinn", "mppi_on_rule_in_pinn", "mppi_on_twin_rule_in_pinn", "mppi_on_lqg_in_pinn", "ppo_in_twin", "sac_in_twin")),
    "corrections": ("Corrections on top of a tuned controller, whose own tuning is counted apart", ("residual", "ppo_on_rule", "ppo_recurrent_on_rule", "sac_on_rule", "twin_residual", "shac_on_rule", "shac_on_rule_20m", "mbpo_on_rule", "tdmpc2_on_rule", "residual_on_rule_over_cap", "ppo_on_rule_over_cap", "sac_on_rule_over_cap", "residual_on_twin_mpc", "ppo_on_twin_mpc", "sac_on_twin_mpc", "shac_on_twin_mpc", "shac_on_twin_mpc_20m", "residual_on_lqg", "ppo_on_lqg", "ppo_recurrent_on_lqg", "sac_on_lqg", "shac_on_lqg", "shac_on_lqg_20m", "dreamer_on_rule", "pets_on_rule", "ppo_dr_on_rule", "ppo_dr_on_rule_20m", "cem_on_rule", "mppi_on_rule", "cem_on_twin_rule", "mppi_on_twin_rule", "cem_on_lqg", "mppi_on_lqg")),
    "shown_only": ("Shown for the reader, not ranked", ("rule_within_limit",)),
    "true_state": ("References with hidden information, not ranked", ("oracle_mpc", "oracle"))}
TITLES = {"battery-fastcharge-v1": "Battery fast charging", "loon-balloon-v2": "Stratospheric balloon", "rocket-landing-v1": "Rocket landing",
          "adaptive-optics-v1": "Adaptive optics, full mirror with 60 electrodes", "tokamak-v2": "Tokamak shape control"}
"""The environments of the leaderboard. Results of any other one are listed as checks of the machinery."""
DEBUG = {"adaptive-optics-modal14-v1": ("Adaptive optics, 14 mirror modes", "Even a controller that knows the true wavefront gains only about 3% over the rule here. "
                                        "Use this version to check that a learner works, not to tell methods apart.", "debug")}
"""Small versions for debugging, with the reason why they do not rank methods. A section of their own, no part of any aggregate."""
CLASSICAL = {"tokamak-lsn-v2": ("Tokamak shape control, diverted plasma", "The plasma of this version has a lower null and is about four times more unstable than that of `tokamak-v2`. "
                                "Only controllers without learning have been scored here; no learner has been tuned for it.", "classical")}
"""Environments with scores of the controllers without learning. Learners read "not run". No part of any aggregate."""
SIDE = {**DEBUG, **CLASSICAL}
PENDING_NOTE = "environment available, baselines still being tuned"
"""Said of an environment of the leaderboard as long as it has no official result."""


class Registration:
    """One plan and one set of entries for the checks, the text and the page."""
    def __init__(self):
        self.plan = (sealed.frozen() or {}).get("plan", [])
        reg = sealed.load()
        self.development = reg.get("development", {})
        self.rows = {sealed.key(r): r for r in reg["rows"]}
        first = sealed.first_registration() or reg
        self.later_rows = first.get("later_rows")
        self.scored_later = self.rows.keys() - {sealed.key(r) for r in first["rows"]}
        self.reasons = {sealed.key(r): r["reason"] for r in reg["not_run"] if isinstance(r.get("reason"), str) and r["reason"].strip()}
        self.reasons_zh = {r["reason"]: r["reason_zh"] for r in reg["not_run"] if isinstance(r.get("reason_zh"), str) and r["reason_zh"].strip()}
        self.planned = {sealed.key(r) for r in self.plan}
        self.opponents = {e: opponents.registered(e) for e in {k[0] for k in self.planned | self.rows.keys()}}
        self.required = {(e, p, P.PROTOCOL["primary_obs"], 0) for e, named in self.opponents.items() for p in (*P.rules_to_beat(e), *named.values())}

    def skipped(self, env):
        rows = [(p, o, b, why) for (e, p, o, b), why in self.reasons.items() if e == env]
        return ["Rows that were planned and not run:", "", *(f"- `{p}`, {o}, {b if b == 'long' else format(b, ',')} plant steps: {why}" for p, o, b, why in rows), ""] if rows else []

    def check_page(self, page, first_stage):
        """A zero-budget score is printed at each budget. Long runs have their own list."""
        covered = set()
        for c in [*page["cells"], *page["long_runs"], *page["not_run"]]:
            k = c["env"], c["method"], c["obs"], 0 if c.get("any_budget") else c.get("budget", "long")
            if c.get("status", "run") == "run":
                mean = (c.get("return") or {}).get("mean")
                if type(mean) in (int, float) and math.isfinite(mean):
                    covered.add(k)
            elif k in self.reasons and k not in self.rows and k not in self.required and c.get("reason") == self.reasons[k]:
                covered.add(k)
        for k in sorted((self.planned | self.required) - covered, key=str):
            if not first_stage or sealed.STAGES.get(k[3]) != "later":
                raise SystemExit(f"{k}: no score or reason on the finished page")


def unscored(envs, long=None, later=None, registration=None) -> list[str]:
    """Rows still owed from the frozen plan, registration and required comparisons. For a first-stage report, collect the later ones separately in ``later``."""
    have = {(e, *k) for e, res in envs.items() for k in res} | {(e, *k, "long") for e, rows in (long or {}).items() for k in rows}
    reg = registration or Registration()
    due = reg.rows.keys() | (reg.planned - reg.reasons.keys()) | reg.required
    missing = []
    for k in sorted(due - have, key=str):
        where = later if later is not None and sealed.STAGES.get(k[3]) == "later" else missing
        where.append(" ".join(map(str, k)))
    if not missing and not reg.planned:
        raise SystemExit("the sealed set has no frozen plan")
    return missing

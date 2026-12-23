# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""One JSON file with every number of the leaderboard, for web pages and papers. Written by ``report``.

``methods``        id, label, tier and group of every method in the order of the table; ``groups`` are its row blocks.
``cells``          one entry per environment, method, observation and budget. ``status`` is "run", "not run" or, for references that
                   exist in some environments only, "not applicable", with a ``reason`` if a method is not connected to the environment; the last two have no numbers. ``official`` is false for scores on development instances: do not mix the two.
                   ``per_seed`` has one entry per training seed; a method without training has one. ``metrics`` are physical quantities of the
                   environment, mean per episode with interval, unit and label; empty if the environment defines none.
                   In development files ``status`` may also be "in progress" (with ``progress``: settings done of all settings) or "being fixed"
                   (with ``reason``). These have no numbers either.
                   ``failed_seeds``: see ``protocol.failed_seed_rule``, null for a method without training. ``trial_steps``: length of a training
                   run of the search that found the setting. ``trained``: the method learns something. ``same_policy``: seeds that ended in exactly the same policy, with the reason. ``search_runs``: training runs of that search, those that failed or were stopped included, null if they were not counted.
                   ``base_plant_steps`` went into the controller that a method starts from or corrects, null if not declared.
                   In sealed results plant and twin steps list search, confirmation and training separately. A null count was not recorded.
                   Only scores registered after the first snapshot have ``scored_later: true``, including in ``long_runs``.
                   If ``runs_without_steps`` is positive, that many trainings lack step records and the search, tuning and total are lower bounds.
                   ``filter_plant_steps``: plant steps whose readings set the error levels of the state filter a method uses, 0 without one,
                   null if not declared. Neither is contained in ``plant_steps``.
                   ``shares_first``: see ``protocol.ties``; false for everything but the ranked observation. ``minus_baseline`` is the paired
                   difference to the baseline named in ``comparisons``, null for the baseline itself; ``minus_rule`` the one to the tuned rule.
                   ``lasted``: median length of the episodes in steps and the number that did not end early; shown for the tokamak, where a policy may lose the plasma; decides nothing.
                   ``violated_episodes``: [episodes with a violation, episodes]; the limit is decided by these numbers and not by the share.
                   ``ranked``: belongs to the ranking on instruments. ``eligible``: can take first place under the limit on violations.
                   ``beats_rule``: comparison with the rule, even for unranked rows. See ``rules_to_beat`` in the protocol. Null if a rule has not been run.
                   ``beats_classics``: the same for "better than classical control", see ``classics``; null in environments that name none.
                   ``options``: training options that the search switched on (shaped reward, price of a violation, held actions). A method with a ``variant_of``
                   is a setting that the search of that method did not choose; it is never ranked and belongs into a table of its own.
                   Methods that spend no plant step have the same numbers at every budget (``any_budget``).
                   ``design_access``: what was known about the plant when the method was designed, see ``design``. ``against_rules``: paired differences of return and
                   of the share of violating episodes to every version of the rule. ``seeds_over_limit``: training seeds that violate more often than allowed.
                   ``violations_post_hoc``: would the row keep to the limit on violations if statistical error were allowed for; an analysis after the fact that decides nothing.
                   ``over_tuning_cap``: the row is marked ‡, ``over_because`` holds the letters that say why, their meaning is in ``marks``. ``settings_tried`` and ``search_runs`` belong to the list the
                   setting was chosen from, ``tried_in_all`` to everything the method was tried with on this version, ``outside_rule`` names choices beyond the published rule, ``ranges_from`` what the
                   ranges of the search drew on (see ``searches``). ``over_under_stricter_reading``: marked if drawing on any score outside the list counted, also those of other methods or versions.
                   A method of the group ``shown_only`` is there for the reader: not ranked, and neither a version of the rule to beat nor part of the limit on violations.
``comparisons``    one entry per environment and budget: the ``baseline`` and the ``resolution``, smallest and largest half width of the intervals
                   of the differences to it on the ranked observation. Null if nothing can be compared.
``long_budgets``   {environment: plant steps} of longer training, in tables of their own. Their cells are listed under that budget.
``long_runs``      rows trained until the score stops rising (see ``long_runs.py``): each with its own number of steps, never ranked and never part of ``cells``.
``reasons_zh``     Chinese wording of reasons, where the registration states one.
``not_run``        reasons for sealed rows outside the cells, including long runs without a score.
``normalization``  one entry per environment and budget. 0 is the tuned rule, 1 the best policy that knows the true state.
                   ``applicable`` is false, with the ``reason``, where that scale means nothing.
``environments``   ``headroom``: development episodes, measured before registration, see ``headroom``. The references in it use hidden information and are no proven limits.
                   ``development``, where present, lists plant steps charged to no row.
``aggregate``      mean of the normalised return over the environments, for methods that ran in all environments with a scale.

A second file, ``<name>.curves.json``, holds the learning curves: per training seed the mean return of the training episodes
that ended up to each step. Constraint violations are not logged during training.
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import design, headroom, long_runs, protocol as P, searches
from .files import changed_reward
from .opponents import not_run_because, opponent
from .stats import diff_ci, gap_is_stable, normalized_draws, normalized_mean, percentile_interval, tied_with_best
from .violations import count, share

SCHEMA = "physical_gym.leaderboard.summary/1"
OBS = ("sensors", "belief", "full")


def instance_seed(r) -> int | str:
    if r.get("paper_set"):
        return r["eval_set_sha256"]
    return r["score_set"]["seed"] if "score_set" in r else P.eval_seed(r["env"]) if r["official"] else P.PROTOCOL["dev_seed"]


def same_instances(*results) -> list[np.ndarray] | None:
    """Returns [seed, instance] of the results on their common instances, or None if they cannot be compared one by one.
    Instance i depends on the seed of the set and on i only, so a larger set begins with the smaller one."""
    if not all(r and "episodes" in r for r in results) or len({instance_seed(r) for r in results}) != 1:
        return None
    x = [np.atleast_2d(np.asarray(r["episodes"]["return"], float)) for r in results]
    n = min(v.shape[1] for v in x)
    return [v[:, :n] for v in x]


OPTIONS = {"shaping": "none", "price": 0.0, "action_repeat": 1, "clock": None}              # training options worth a note, with the value that means "off"


def chosen_options(r) -> dict:
    return {k: v for k, off in OPTIONS.items() if (v := r.get("config", {}).get(k, off)) != off}


def is_variant(policy: str) -> bool:
    """A setting that the search did not choose, shown for comparison: listed apart, never ranked."""
    return "+" in policy


def violated(r) -> Fraction:
    """Exact share of episodes with a violation, counted from the episodes of the result. Only development files that kept no episodes fall back on the share they state."""
    if "violation_steps" in (r.get("episodes") or {}) or r.get("official"):
        return share(r)
    return Fraction(r["summary"]["violation_episode_rate"]["mean"])


def violation_limit(at, env, *, long=False) -> Fraction | None:
    """The ranking needs all versions of the rule. The separate long-run column compares with the available versions, see ``long_runs.section``."""
    rules = [at(p, P.PROTOCOL["primary_obs"]) for p in P.rules_to_beat(env)]
    if not long and not all(rules):
        return None
    return min((violated(r) for r in rules if r), default=None)


def registration_order(env, budget, runs, registration=None) -> list[str]:
    """Order of the methods at this budget, including methods that spend no plant steps."""
    if registration:
        rows = registration.plan
    elif any(r.get("paper_set") for r in runs):
        from . import sealed
        if not (opened := sealed.frozen()):
            raise SystemExit("the sealed set has no frozen plan")
        rows = opened["plan"]
    elif any(r.get("official") for r in runs):
        from .files import CELLS as REGISTERED
        rows = json.loads(REGISTERED.read_text()).get("cells", []) if REGISTERED.exists() else []
    else:
        return []
    return [r["policy"] for r in rows if r["env"] == env and r["obs"] == P.PROTOCOL["primary_obs"] and r["budget"] in (0, budget)]


def competes(env: str | None, policy: str, obs: str | None = None, *, long=False) -> bool:
    """Does the row take part in the order? The only place that says so: the full tables, the summary, the short tables and the first place all ask here."""
    from .rows import GROUPS, ONLY
    main, base = P.PROTOCOL["primary_obs"], policy.split("+")[0]
    apart = policy in P.SHOWN_ONLY or any(base in GROUPS[g][1] for g in ("true_state", "shown_only"))
    return (obs or main) == main and not (long or is_variant(policy) or apart) and (env is None or env in ONLY.get(policy, (env,)))


def decision(r, limit) -> dict:
    """How one row counts. The limit also marks rows shown only for comparison. The tuning mark never decides a rank."""
    long = long_runs.is_long(r)
    ranked = competes(r.get("env"), r["policy"], r.get("obs"), long=long)
    within = limit is not None and violated(r) <= limit
    if long:
        why = "a" if (r["long"].get("tried_for_long") or 0) > P.PROTOCOL["tuning_cap"]["settings"] else ""
    else:
        why = searches.marks(r, learned(r)) if "plant_steps" in r else ""
    return {"ranked": ranked, "eligible": ranked and within, "exceeds_violation_limit": None if limit is None else not within,
            "over_tuning_cap": bool(why), "over_because": why, "over_under_stricter_reading": bool(why) or searches.stricter(r)}


def first_place(runs, limit, order=()) -> set:
    """Methods that share the first place, see ``ties`` in the protocol. Empty without a limit on violations, or if the results do not cover the same stored instances."""
    runs = [r for r in runs if decision(r, limit)["eligible"]]
    if not runs or not (common := same_instances(*runs)):
        return set()
    return tied_with_best({r["policy"]: x for r, x in zip(runs, common)}, order)


def seeds_over_limit(r, limit) -> dict | None:
    """Training seeds whose policy alone violates in more episodes than allowed: a mean over ten can hide that one of them fails always."""
    own = [share({"violated_episodes": count(v)}) for v in (r.get("episodes") or {}).get("violation_steps") or []]
    return {"count": sum(x > limit for x in own), "of": len(own)} if limit is not None and learned(r) and own else None


def against_rules(r, at, names) -> dict:
    """{rule: paired differences of the return and of the share of episodes with a violation}. The two targets, highest return and fewest violations, may belong to different rules."""
    out = {}
    for p in names:
        rule = at(p, P.PROTOCOL["primary_obs"])
        if rule is None or rule is r or not (pair := same_instances(r, rule)):
            continue
        if any("violation_steps" not in x["episodes"] for x in (r, rule)):                       # old development files
            out[p] = {"return": diff_ci(*pair), "violation_episode_rate": None}
            continue
        broken = [(np.atleast_2d(np.asarray(x["episodes"]["violation_steps"], float)) > 0).astype(float)[:, :pair[0].shape[1]] for x in (r, rule)]
        out[p] = {"return": diff_ci(*pair), "violation_episode_rate": diff_ci(*broken)}
    return out


def violations_post_hoc(r, versions: dict, fewest: str | None) -> dict | None:
    """Would the row keep to the limit if the error of both shares were allowed for? Yes unless the 95% interval of the paired difference to the version of the rule that violates least lies
    above zero. An analysis after the fact, see ``protocol.CHANGES``: the limit itself has no tolerance, and nothing is decided by this."""
    if r["policy"] == fewest:
        return {"minus_limit": None, "within_limit_allowing_for_error": True}
    d = (versions.get(fewest) or {}).get("violation_episode_rate")
    return d and {"minus_limit": d, "within_limit_allowing_for_error": d["ci"][0] <= 0}


def beats(r, at, controllers, env) -> bool | None:
    """Better than every one of ``controllers``, see ``rules_to_beat`` in the protocol. None without any, if a rule is missing or cannot be compared episode by episode."""
    limit, out = violation_limit(at, env), []
    if limit is None:
        return None
    exceeds = decision(r, limit)["exceeds_violation_limit"]
    for p in controllers:
        rule = at(p, P.PROTOCOL["primary_obs"])
        if rule is None or not (pair := same_instances(r, rule)):
            return None
        out.append(r is not rule and not exceeds and diff_ci(*pair)["ci"][0] > 0)
    return all(out) if out else None


def baseline(at, env, obs, registration=None) -> tuple[str, dict | None]:
    """(method, result) that the differences of this kind of observation refer to. ``at(policy, obs)`` returns a result or None. A controller
    of the environment reads the instruments and does its own reconstruction, so it is always its result under ``sensors``, whatever the compared method sees."""
    p = (registration and registration.opponents.get(env, {}).get(obs)) or opponent(env, obs)
    return p, at(p, P.PROTOCOL["primary_obs"])


def half_widths(runs, base) -> list[float]:
    """Half widths of the intervals of the paired differences to ``base``, sorted: smaller differences are not resolved."""
    pairs = [same_instances(r, base) for r in runs if r is not base]
    return sorted((d["ci"][1] - d["ci"][0]) / 2 for p in pairs if p for d in [diff_ci(*p)])


def _round(v):
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_round(x) for x in v]
    return round(v, 6) if isinstance(v, float) else v


def step_totals(d, *, separate=False) -> dict:
    add = lambda *counts: None if None in counts else sum(counts)
    search = add(d["tuning"], d.get("beforehand", 0))
    tuning = add(search, d.get("confirmation", 0))
    out = {"tuning": tuning, "training": d["training"], "total": add(tuning, d["training"])}
    if separate:
        out.update(search=search, beforehand=d.get("beforehand", 0), confirmation=d.get("confirmation", 0))
    return out


_steps = step_totals


def costs(r) -> dict:
    separate = bool(r.get("paper_set")) or "runs_without_steps" in (r.get("search") or {})
    counts = {"plant_steps": step_totals(r["plant_steps"], separate=separate), "twin_steps": step_totals(r["twin_steps"], separate=separate),
              "model_steps": step_totals(r["model_steps"]), "base_plant_steps": r.get("base_plant_steps"), "filter_plant_steps": r.get("filter_plant_steps")}
    if separate:
        counts["runs_without_steps"] = (r.get("search") or {}).get("runs_without_steps", 0)
    return counts


def over_cap(r) -> str:
    """The letters of the mark ‡, see ``searches``: how the tuning of this row, or of the controller below it, went beyond the published rule. Empty if it did not."""
    return decision(r, None)["over_because"]


def per_seed(r) -> list[dict]:
    """One entry per training seed; without the rate if the result file does not hold the episodes."""
    seeds, broken = r["train_seeds"], r.get("episodes", {}).get("violation_steps")
    if len(set(seeds)) != len(seeds) or len(r["summary"]["return_per_seed"]) != len(seeds) or broken is not None and len(broken) != len(seeds):
        raise ValueError(f"{r.get('env')} {r.get('policy')}: a training seed is missing or listed twice")
    out = [{"seed": int(s), "return": float(x)} for s, x in zip(seeds, r["summary"]["return_per_seed"])]
    if broken is not None:
        for e, v in zip(out, broken):
            e["violation_episode_rate"] = float((np.asarray(v) > 0).mean())
    return out


def learned(r) -> bool:
    return any((r[k]["training"] or 0) > 0 for k in ("plant_steps", "twin_steps", "model_steps"))


def seed_spread(r) -> dict | None:
    """Median, lowest and highest mean return of the trained policies; None for a method that is not trained."""
    x = np.asarray(r["summary"].get("return_per_seed", []), float)
    return {"median": float(np.median(x)), "min": float(x.min()), "max": float(x.max())} if learned(r) and len(x) > 1 else None


def lasted(r) -> dict | None:
    """How long the episodes lasted: median number of steps over all episodes of all seeds, and how many did not end early. For the reader; nothing is ranked by it."""
    e = r.get("episodes") or {}
    if "length" not in e or "terminated" not in e:
        return None
    lost = np.asarray(e["terminated"], float) > 0
    return {"median_steps": float(np.median(np.asarray(e["length"], float))), "to_the_end": int((~lost).sum()), "of": int(lost.size), "horizon": r.get("horizon")}


def failed_seeds(r) -> dict | None:
    """None without training, or if the environment does not say when the task is done."""
    ep = r.get("episodes", {})
    done = ep.get("finished", ep.get("success") if r.get("success_definition") == "environment" else None)
    if done is None and "terminated" in ep:                                      # without a flag of the environment: the whole episode was played
        done = np.asarray(ep["terminated"], float) == 0
    if not learned(r) or done is None:
        return None
    return {"count": int((np.asarray(done, float).mean(1) < 0.5).sum()), "of": len(done)}


def search_details(r) -> dict:
    """Counts for display. Only the original search record enters the tuning decision."""
    steps, search, tuning = r["plant_steps"], r.get("search") or {}, r.get("tuning") or {}
    out = {k: search.get(k) for k in (*searches.FIELDS, *searches.OPTIONAL) if k != "runs_without_steps" or k in search}
    out.update(trained=learned(r), settings_tried=steps.get("settings_tried_beforehand"), search_runs=steps.get("search_runs"))
    if not out["trained"] and "tried_on_earlier_versions" in tuning:
        # A controller's trials count settings. Zero training runs says nothing about how often they were tried.
        settings, runs = tuning.get("trials"), tuning.get("runs")
        out.update(settings_tried=settings, search_runs=runs, tried_in_all={"settings": settings, "runs": runs}, tried_on_earlier_versions=tuning["tried_on_earlier_versions"],
                   outside_rule=search.get("outside_rule", []), ranges_from=search.get("ranges_from", []))
    return out


def cell(r, limit=None) -> dict:
    s = r["summary"]
    pick = lambda k: {"mean": s[k]["mean"], "ci": s[k]["ci"]}
    return {"status": "run", "official": bool(r["official"]), "return": pick("return"), "worst_5pct_return": pick("worst_5pct_return"),
            "violation_episode_rate": pick("violation_episode_rate"), "violated_episodes": count(v) if (v := (r.get("episodes") or {}).get("violation_steps")) else None, "training_seeds": len(r["train_seeds"]), "per_seed": per_seed(r), "seed_spread": seed_spread(r),
            "metrics": s.get("metrics", {}), "lasted": lasted(r), "failed_seeds": failed_seeds(r), "same_policy": r.get("same_policy"), "trial_steps": r["plant_steps"].get("trial_steps_beforehand"),
            "instances": len(r["episodes"]["return"][0]) if "episodes" in r else r["score_set"]["instances"],
            **decision(r, limit), **costs(r), **search_details(r),
            "options": chosen_options(r), "wall_s": float(sum(r["wall_s"].values())), "device": r["device"], "current_protocol": r["protocol_sha256"] == P.PROTOCOL_SHA256}


def scale(budget, rule, bounds, stream: int = 0) -> tuple[dict, dict | None]:
    """(entry for ``normalization``, the result that defines 1 or None)."""
    top = max(bounds, key=lambda r: r["summary"]["return"]["mean"], default=None)
    entry = {"budget": budget, "applicable": False, "zero": "rule", "one": top and top["policy"]}
    if rule is None:
        return {**entry, "reason": "the tuned rule has not been run"}, None
    if top is None:
        return {**entry, "reason": "no policy that knows the true state has been run"}, None
    if top["summary"]["return"]["mean"] <= rule["summary"]["return"]["mean"]:
        return {**entry, "reason": "the policy that knows the true state does not beat the tuned rule, so it gives no scale"}, None
    pair = same_instances(top, rule)
    if pair is None:
        return {**entry, "reason": "rule and reference with hidden information were not scored on the same stored episodes"}, None
    gap = diff_ci(*pair)
    if gap["ci"][0] <= 0:
        return {**entry, "gap": gap, "reason": "the interval of the gap between reference with hidden information and tuned rule contains zero: the scale would divide by noise"}, None
    if not gap_is_stable(pair[1], pair[0], stream):
        return {**entry, "gap": gap, "reason": "in some of the resamples the reference with hidden information is not above the tuned rule: the scale is unstable"}, None
    return {**entry, "applicable": True, "reason": None, "gap": gap}, top


def build(envs: dict, titles: dict, rows: dict, groups: dict, only: dict, development: bool, commit: str | None = None, debug: dict | None = None,
          pending_note: str = "", not_connected: dict | None = None, *, first_stage=False, registration=None) -> dict:
    """``envs``: {env: {(policy, obs, budget): result}}; ``rows``: {policy: (tier, label)}; ``groups``: {group: (title, policies)};
    ``only``: {policy: environments} for references that only some environments have; ``not_connected``: {environment: (methods, why)}."""
    from .tables import NOTES
    debug = debug or {}
    titles = {**titles, **{e: t for e, (t, *_) in debug.items()}}
    group_of = {p: g for g, (_, ps) in groups.items() for p in ps}
    group_of |= {p: group_of[base] for e in envs.values() for (p, _, _) in e if (base := p.split("+")[0]) in group_of}       # variants of a method
    rows = {**rows, **{p: (r["tier"], r["label"]) for e in titles for (p, _, _), r in envs.get(e, {}).items() if p not in rows}}
    reasons = registration.reasons if registration else {}
    later = getattr(registration, "scored_later", ())
    for _, p, _, _ in reasons:
        rows.setdefault(p, ("other", p))
    bound = lambda p, o: o == "full" or group_of.get(p) == "true_state"

    def wanted(p, o, at):
        """Is an empty cell worth listing? One per reference with hidden information; true-state runs of ranked methods are optional."""
        return o == "full" and not any(at(p, q) for q in OBS) if group_of.get(p) == "true_state" else o != "full"

    tables = P.PROTOCOL["tables"][:1] if first_stage else P.PROTOCOL["tables"]
    budgets = tables if first_stage else P.PROTOCOL["budgets"]
    cells, scales, draws, comparisons, main = [], [], {}, [], P.PROTOCOL["primary_obs"]
    for i, env in enumerate(titles):
        res = envs.get(env, {})
        rule, because = res.get(("rule", "sensors", 0)), {} if registration else not_run_because(env)
        for budget in budgets if first_stage else P.budgets(env):
            at = lambda p, o: res.get((p, o, budget)) or res.get((p, o, 0))
            entry, top = scale(budget, rule, [at(p, o) for p in rows for o in OBS if bound(p, o) and at(p, o)], i)
            scales.append({"env": env, **entry})
            against = {o: baseline(at, env, o, registration) for o in OBS[:2]}
            named, base = against[main]
            runs = [r for p in rows if competes(env, p) and (r := at(p, main))]
            limit = violation_limit(at, env)
            first, half = first_place(runs, limit, registration_order(env, budget, runs, registration)), half_widths(runs, base) if base else []
            alike = design.SAME_INFORMATION.get(env)
            versions = list(dict.fromkeys([*P.rules_to_beat(env), *([alike] if alike else [])]))
            fewest = min(P.rules_to_beat(env), key=lambda p: violated(at(p, main))) if limit is not None else None
            best_rule = max((p for p in P.rules_to_beat(env) if at(p, main)), key=lambda p: at(p, main)["summary"]["return"]["mean"], default=None)
            comparisons.append({"env": env, "budget": budget, **({"same_information_rule": alike} if alike else {}), "rule_with_fewest_violations": fewest, "rule_with_highest_return": best_rule,
                                "baseline": {"method": named, "obs": main}, "baseline_belief": {"method": against["belief"][0], "obs": main}, "violation_limit": None if limit is None else float(limit),
                                "resolution": {"min": half[0], "max": half[-1]} if half else None})
            for p in rows:
                for o in OBS:
                    r = at(p, o)
                    if (wait := getattr(res, "pending", {}).get((p, o, budget))):
                        cells.append({"env": env, "method": p, "obs": o, "budget": budget, "ranked": competes(env, p, o), **wait})
                        continue
                    why = reasons.get((env, p, o, budget)) or reasons.get((env, p, o, 0))
                    if r is None and not why and not wanted(p, o, at):
                        continue
                    c = {"env": env, "method": p, "obs": o, "budget": budget, "ranked": competes(env, p, o), "status": "not run" if env in only.get(p, (env,)) else "not applicable"}
                    if r is None and why:
                        c |= {"status": "not run", "reason": why, "any_budget": (env, p, o, budget) not in reasons}
                    elif p in (no := (not_connected or {}).get(env, ((), "")))[0]:
                        c["reason"] = no[1]
                    elif r is None and p in because:
                        c["reason"] = because[p]
                    if r:
                        pair, own = same_instances(r, rule), against.get(o, (named, base))[1]
                        to_base = same_instances(r, own)
                        c |= cell(r, limit)
                        c |= {"any_budget": (p, o, budget) not in res, "seeds_over_limit": seeds_over_limit(r, limit), "design_access": r.get("design_access"),
                              "against_rules": against_rules(r, at, versions) if o == main and budget in tables else {},
                              "at_edge": r.get("at_edge"), "searched_before_repairs": r.get("searched_before_repairs"),
                              "deterministic_training": (r.get("trained_on") or {}).get("deterministic"), "minus_rule": diff_ci(*pair) if pair and r is not rule else None, "normalized_return": None,
                              "beats_rule": beats(r, at, P.rules_to_beat(env), env), "beats_classics": beats(r, at, P.classics(env), env),
                              "minus_baseline": diff_ci(*to_base) if to_base and r is not own else None, "shares_first": c["eligible"] and p in first}
                        if (env, p, o, 0 if c["any_budget"] else budget) in later:
                            c["scored_later"] = True
                        if top and (three := same_instances(r, rule, top)):
                            d = normalized_draws(*three, stream=i, anchor="zero" if r is rule else "one" if r is top else None)
                            c["normalized_return"] = {"mean": normalized_mean(*three), "ci": percentile_interval(d)}
                            draws[env, p, o, budget] = c["normalized_return"]["mean"], d
                        c["violations_post_hoc"] = violations_post_hoc(r, c["against_rules"], fewest) if fewest else None
                    cells.append(c)
    aggregate = []
    for budget in budgets:
        usable = [s["env"] for s in scales if s["budget"] == budget and s["applicable"] and s["env"] not in debug]
        for p in rows:
            for o in OBS[:2]:
                have = [draws[e, p, o, budget] for e in usable if (e, p, o, budget) in draws]
                if have and competes(None, p):
                    full = len(have) == len(usable)
                    aggregate.append({"method": p, "obs": o, "budget": budget, "environments": usable,
                                      "normalized_return": {"mean": float(np.mean([m for m, _ in have])), "ci": percentile_interval(np.mean([d for _, d in have], 0))} if full else None,
                                      "reason": None if full else f"scored in {len(have)} of the {len(usable)} environments with a scale"})
    pr = P.PROTOCOL
    return {                                                   # in full precision: tables sort by these numbers, and only they round
        "schema": SCHEMA, "development": development,
        "note": "Development instances, not official: not for publication as results." if development else None,
        "protocol": {"version": pr["version"], "sha256": P.PROTOCOL_SHA256, "primary_obs": pr["primary_obs"],
                     "training_seeds": len(pr["train_seeds"]), "instances": {e: P.n_instances(e) for e in P.EVAL_SETS}, "interval_level": pr["bootstrap"]["level"], "tuning_cap": pr["tuning_cap"], "failed_seed_rule": pr["failed_seed_rule"], "ties": pr["ties"]},
        "commit": commit, "budgets": budgets, "main_budget": tables[0], "table_budgets": tables, "long_budgets": {} if first_stage else pr["long_budgets"],
        "environments": [{"id": e, "title": t, "eval_set_sha256": P.EVAL_SETS[e], "role": debug[e][2] if e in debug else "main",
                          "note": debug[e][1] if e in debug else NOTES.get(e, (None,))[0], **({"note_zh": NOTES[e][1]} if e in NOTES else {}), "headroom": headroom.entry(e, main) or None, "status": None if envs.get(e) else pending_note} for e, t in titles.items()],
        "groups": [{"id": g, "title": t} for g, (t, _) in groups.items()],
        "marks": searches.reasons(),
        "methods": [{"id": p, "label": label, "tier": tier, "group": group_of.get(p, "other"), "variant_of": p.split("+")[0] if is_variant(p) else None} for p, (tier, label) in rows.items()],
        "cells": cells, "comparisons": comparisons, "normalization": scales, "aggregate": aggregate}


def write(path: Path, envs: dict, *args, long: dict | None = None, paper: bool = False, later=None, registration=None) -> None:
    """``path`` and ``<name>.curves.json`` beside it."""
    if paper and registration is None:
        from .rows import Registration
        registration = Registration()
    page = build(envs, *args, first_stage=paper and later is not None, registration=registration)
    if paper:
        from .sealed import expected, seal
        page["paper_set"] = seal()["name"]
        if registration.later_rows:
            page["later_rows"] = registration.later_rows
        if registration.reasons_zh:
            page["reasons_zh"] = registration.reasons_zh
        # No cells for long runs or for budgets left to a later stage.
        page["not_run"] = [{"env": e, "method": p, "obs": o, "budget": b, "status": "not run", "reason": why}
                           for (e, p, o, b), why in registration.reasons.items() if b == "long" or b and b not in page["budgets"]]
        page["environments"] = [{**e, "eval_set_sha256": expected(e["id"], True)} for e in page["environments"]]
        for e in page["environments"]:
            if e["id"] in registration.development:
                e["development"] = registration.development[e["id"]]
        if later is not None:
            page["still_to_play"] = later
    page["long_runs"] = long_runs.for_page(long or {})
    for c in page["long_runs"]:
        env = c["env"]
        limit = violation_limit(lambda p, o: envs.get(env, {}).get((p, o, 0)), env, long=True)
        r = long[env][c["method"], c["obs"]]
        c |= decision(r, limit) | {"shares_first": False}
        if paper:
            c |= costs(r)
            if (env, c["method"], c["obs"], "long") in registration.scored_later:
                c["scored_later"] = True
    if paper:
        registration.check_page(page, later is not None)
    path.write_text(json.dumps(page, allow_nan=False, indent=1) + "\n")
    curves = [{"env": e, "method": p, "obs": o, "budget": b, "official": bool(r["official"]), "seeds": r["curves"]}
              for e, res in envs.items() for (p, o, b), r in res.items() if r.get("curves") and not changed_reward(r.get("config", {}))]
    path.with_suffix(".curves.json").write_text(json.dumps(_round({"schema": SCHEMA, "x": "plant steps of the final run; twin steps for methods that spend no plant step",
                                                                  "curves": curves}), allow_nan=False) + "\n")

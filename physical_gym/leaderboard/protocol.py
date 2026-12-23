# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The frozen evaluation protocol. Everything that could be bent after seeing a result is here.

``PROTOCOL_SHA256`` is stored in every result file, and the report refuses files whose hash differs
from the current one: changing any number below invalidates the whole table.
"""
from __future__ import annotations

import hashlib
import json

import jax
import numpy as np

# Environments whose rule exists in several versions: ``rule`` was tuned under the ceiling of all methods, the others with more settings (marked). A small
# budget can leave a weak rule, and a win over a weak rule means nothing. Every version is listed, and a method beats "the rule" only if it beats all.
RULES = {"battery-fastcharge-v1": ["rule", "rule_over_cap", "rule_taper_over_cap"], **dict.fromkeys(("rocket-landing-v0", "rocket-landing-v1"), ["rule", "rule_cem", "rule_over_cap"]),
         **dict.fromkeys(("loon-balloon-v1", "loon-balloon-v2", "tokamak-v2", "tokamak-lsn-v2"), ["rule", "rule_over_cap"]), **dict.fromkeys(("adaptive-optics-v1", "adaptive-optics-modal14-v1"), ["rule", "rule_more_tuning"])}
PROTOCOL = {
    "version": 4,
    # Total number of plant steps one agent may spend, tuning included.
    "budgets": [1_000, 10_000, 100_000, 1_000_000],
    # The budgets that have a table of their own, the first one is the main table. Methods of different tables are never sorted together.
    "tables": [100_000, 1_000_000],
    # The column that ranks a method and is compared with the rule. The other one is reported beside it:
    # taking the better of the two after the fact would favour methods with two tries.
    "primary_obs": "sensors",
    "train_seeds": [101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
    # Tuning: the same number of trials for every method. Trial 0 is always the default setting.
    # Learners spend TUNE_FRACTION of the budget on tuning, split evenly over the trials, and the
    # rest on the final run. If one trial would be shorter than min_trial_episodes episodes, tuning
    # is skipped, the default is used and the whole budget goes to the final run.
    # A trial is scored by the online returns of its own training episodes (second half), so
    # selection costs no extra plant step. There is no checkpoint selection: the last policy counts,
    # in every environment. The best checkpoint, where one was kept, is listed beside it and never enters a table.
    "n_trials": 8,
    "tune_fraction": 0.5,
    "min_trial_episodes": 10,
    "tune_seed": 7001,
    # Tuning before the official run, per method, kind of observation and table: at most this many different settings and training runs, each
    # run with at most the budget of the table (but trial_steps may always be used) and one scoring on score_episodes episodes.
    # A method that used more is marked, and so is one that corrects or starts from a controller that used more.
    # The training runs are those that find the settings. The confirmation below, eight settings with five new seeds each, is listed apart and not among the 96.
    "tuning_cap": {"settings": 36, "runs": 96, "trial_steps": 100_000, "score_episodes": 128},
    # The choice between the best settings of a search: trained again with new seeds and scored on fresh instances. Among those that
    # violate the constraints no more often than allowed (``violation_limit``) the highest return is taken. Its plant steps are listed, but are the same
    # for every method and do not count towards the ceiling. This seed is used for nothing else.
    "confirmation": {"candidates": 8, "seeds": 5, "instances": 512, "seed": 7203},
    "failed_seed_rule": "A training seed has failed if its policy completes the task in fewer than half of the evaluation episodes.",
    # Rules and MPC are tuned on the twin only; this many twin episodes per trial.
    "twin_tune_episodes": 64,
    # Usual lengths for learners trained in the twin only. Each length has a suffix and a row in every table.
    # For the comparison with a network the learner gives a single length.
    "twin_budgets": {"": 4_000_000, "_20m": 20_000_000},
    "twin_score_episodes": 32,        # whole twin episodes behind each of their tuning scores
    # Discount: what the environment declares, else 1 - 1 / (factor * episode length) for the default
    # and for the one alternative every learner may try. The effective horizon is never shorter than the episode.
    "gamma_horizon_factors": [1, 3],
    # Evaluation: one episode on each of n_instances plant instances, identical for all policies.
    # The set belongs to the environment id with its version: a new version of an environment gets a new set by itself.
    "eval_seed_text": "physical_gym.leaderboard/evaluation/{env}",       # seed = first 31 bits of its SHA-256
    "dev_seed": 5_550_001,            # the instances of unofficial runs
    "policy_noise_seed": 90_001,
    # The numbers follow from paired differences of controllers without learning on development instances: the interval has to be clearly smaller than
    # the room above the opponent. Half widths there: battery 0.11 of a room of 0.48 with 1,024 cells; balloon 0.5 with 1,024 flights; rocket 0.4 of 1.2 with 256
    # landings, hence 1,024; telescope 0.6 of 21 with 512; tokamak 0.7 (limiter) of 136 with 256. The spread between training seeds comes on top.
    "n_instances": 128,
    "n_instances_of": {"battery-fastcharge-v1": 1024, "loon-balloon-v1": 1024, "loon-balloon-v2": 1024, "rocket-landing-v0": 1024, "rocket-landing-v1": 1024, "adaptive-optics-v1": 512, "tokamak-v2": 256, "tokamak-lsn-v2": 256},
    # A new version of an environment keeps the evaluation instances of the one it replaces: their keys were fixed first and have not been used.
    "instances_of": {"loon-balloon-v2": "loon-balloon-v1", "rocket-landing-v1": "rocket-landing-v0"},
    "max_dev_instances": 512,
    "worst_fraction": 0.05,
    # Intervals: training seeds and instances are resampled independently (they are crossed).
    "bootstrap": {"replicates": 10_000, "seed": 424_242, "level": 0.95},
    # Reward shaping, a price on violations, held actions and the like are options inside the search of a method and share its ceiling. One row per
    # method and table; what the search did not choose is listed apart and never ranked.
    "variants": "not ranked",
    "ties": "Ranked methods with constraint violations in no more episodes than the version of the rule that violates least compete for first place. "
            "All methods with exactly the highest mean among them share first place. The first of these in registration order (the frozen plan for the sealed set) is the reference. "
            "Another competitor shares first place if the interval of its paired difference to that reference (seeds and instances resampled) contains zero.",
    # What the differences in the tables refer to. The names are registered per environment and kind of observation before the evaluation set is opened,
    # see ``opponents``.
    "opponent": "The controller without learning that has the highest mean return on development episodes. Versions of the rule count, also those tuned beyond the ceiling. "
                "It reads the instruments only, was not tuned on the true state, and acts with the real delay of the plant. It is not changed after an official run.",
    # One limit for learners, classical controllers and planners, in the confirmation as in the tables.
    "violation_limit": "The share of episodes with a violation of the version of the rule that violates least, all versions scored on the same instances.",
    # A method beats the rule if the interval of its paired difference lies above zero and it keeps to the violation limit. Where
    # the rule was also tuned beyond the ceiling, that stronger one has to be beaten too.
    "rules_to_beat": ["rule"],
    "rules_to_beat_of": RULES,
    # Where two controllers of classical design are about equally strong, a method beats "classical control" only if it beats both in the same sense.
    "classics": dict.fromkeys(("tokamak-v2", "tokamak-lsn-v2"), ["lqg", "twin_mpc"]),
    # Methods that learn a correction on top of the rule correct the version that kept to the ceiling, so that they inherit no extra tuning.
    # In the tokamak there are such methods on the linear-quadratic controller as well, in rows of their own.
    "corrected_rule": "rule",
    # Longer training of single environments, in tables of its own; settings are searched under the ceiling of the largest table.
    "long_budgets": {},
}

EVAL_SETS = {
    "battery-fastcharge-v1": "d0aff45db43ea2f787a1e1fd501decada773445c1691725c9eb3d2af1725824c",
    **dict.fromkeys(("loon-balloon-v1", "loon-balloon-v2"), "54ae28012704d019eb39049a8767b503d1faa237d073f660417ba23ea360efa1"),
    **dict.fromkeys(("rocket-landing-v0", "rocket-landing-v1"), "c64d05daa02c49791f60d16bf55279c71f44fe967d3749adf17f0da224534b1e"),
    "adaptive-optics-v1": "2964b842f29196c0c499b6044b78e7afd9f4d0b1831a65cb9fa590124b517184",
    "adaptive-optics-modal14-v1": "6c2736c99033393648537d651089d74f4f7f34320ebb14aba039efb4c3712517",
    "tokamak-lsn-v2": "f626100c73fdb7b1b12d8fc573e01364da4a8452dd9a2fe107e12e38c59430b5",
    "tokamak-v2": "cbe17f0f638770d2143817bd3a133939646d58d72c8332cc3d77f6927b92caf4",
}
"""{environment: SHA-256 of the raw key data of its evaluation instances} (see ``eval_set_sha256``). Official runs exist for these only."""


SHOWN_ONLY = {"rule_within_limit": "It lets the reader see what a rule reaches that keeps to the limit. It was added after the instances on which settings are chosen had been seen, and changes no choice."}
"""{method: why it is shown}: rows without a rank, which set neither the limit on violations nor what a method has to beat."""


CHANGES = {
    2: "The discount follows the task instead of 0.99 with the alternative 0.97, which made doing nothing optimal on long episodes. "
       "Learners without plant steps are tuned on the return of whole twin episodes, all others on completed training episodes; "
       "SHAC and MBPO had been scored by the mean reward per step. Methods are ranked by the policy on raw sensors, "
       "no longer by the better of two kinds of observation. The evaluation set was not used under this version.",
    3: "Every environment has an evaluation set of its own that follows from its id and version. The single set of versions 1 and 2 is retired. "
       "Settings may be found before the official run; the plant steps spent on that are listed, and the official run then trains once with them. The tuning effort has a "
       "ceiling, and a method that used more is marked. The battery is scored on 1,024 cells, the other environments on 256 to 1,024 instances. "
       "Learners that train in the twin alone have a row for 4 and one for 20 million twin steps. "
       "Ten training seeds instead of five: with five, the spread between seeds hid differences of half a point on the battery. "
       "Changed on 2026-12-23 before any official run of this version: the limit on violations is the share of the version of the rule that violates least. It had been that of "
       "the policy named 'rule', a name that went over to a version tuned with fewer settings, which on the battery violates more often. "
       "Settings chosen under the old limit are judged again with the stored numbers. On the same day, before any official run: loon-balloon-v2 and rocket-landing-v1 "
       "replace the versions before them and keep their evaluation instances. "
       "Deviations of the searches from this protocol, none of which changed a rule of the evaluation: the settings of the learners on adaptive optics were scored on 64 episodes per run "
       "instead of 128 (the confirmation on 512, as everywhere); PPO, recurrent PPO and PPO in the randomised twin on adaptive optics had also been tried with discounts of 0.5, 0.8 and 0.9 after the "
       "development scores of the first search were known. Those rows are listed and marked. Main rows use at most 36 different settings that kept to the protocol, in the order they were started. "
       "The balloon was searched with discounts of 0.9, 0.94 and 0.97 beside the two that the environment allows. They were added after scores on an earlier version of the environment, before any "
       "score on this one. More discounts give the learning methods more choice, so the departure favours them and not the rule; its rows are marked. "
       "Also after scores on that earlier version, all learners of the balloon were given 170 features in place of the 579 numbers of the observation: winds and distance relative to the station, heights relative to the balloon, computed from the same observation. "
       "What the mark of a row counts was fixed on 2026-12-23, before the evaluation set was opened. The first wording marked every row whose ranges drew on scores outside its own list of settings. Read literally, "
       "that marks nearly every learning method, because ranges were passed from one method to the next and from one version of an environment to the next, and it no longer says how much one method "
       "was tuned. The mark now counts what a method was tried with itself, on this version, per kind of observation and table. A setting that was run again counts once, its training runs count every time, also those "
       "repeated after a repair. What else the ranges drew on is listed for every row, and the tables name the rows that the stricter wording would mark. "
       "The check whether failing at once pays (see ``sanity``) got an exception at 10:02 on 2026-12-23, after it had refused tokamak-v2 and with those numbers known: 32 random episodes all lost the plasma, after "
       "83 steps on average and with a return of -40,441, while the fastest constant action lost it after 9 steps with -40,331, slightly more. Where random actions fail in most episodes, the tuned rule now answers: it has to play "
       "most episodes to the end, and failing at once has to score below the worst of them (here -1,476). At 10:52 two conditions were added: random actions have to fail later than the fastest failure, "
       "and the question is asked on the plain sensors and actions of the environment. No other environment needs the exception. "
       "Also on 2026-12-23, after the MPC on the twin of the rocket had not repeated on a second card: what a second run of a scored row has to show was written down before the evaluation set was "
       "opened, see ``recheck``. The registered score stays the only one that counts. "
       "The limit on violations is applied as it is written: the lowest share observed among the versions of the rule, without a tolerance for statistical error. The rules themselves and the controllers "
       "that were designed in the twin were not chosen under that limit; this departs from the registration. Whether a row would keep to the limit if the error were allowed for is listed "
       "beside it as an analysis after the fact, which was added on 2026-12-23 before the evaluation set was opened and decides nothing. "
       "That day, before the opening, one more rule was added on the battery, [7, 10, 1] from the same search. The tuned rule [8, 10, 1] was chosen by return alone. On the 512 "
       "instances on which the settings of the learners are chosen it violated in 29.5% of the charges; [7, 10, 1] did in 0.59%, with a return lower by 0.45. The row shows the reader what a rule reaches that keeps to the "
       "limit. It was added after those instances had been seen, has no rank, is no version of the rule to beat, does not set the limit and changes no choice.",
    4: "Before the sealed set was opened, the rule for equal highest means was fixed. All such methods share first place. The first registered among them is the reference "
       "for the paired intervals, so the order in which results are read cannot change the list. "
       "The limit on violations under which the settings of the learners were chosen was measured by playing the rule on the 512 instances of that choice, once per environment (512,000 plant "
       "steps on adaptive optics). These steps are charged to no row.",
}
"""Why the version number moved. Results of an older version are not shown."""


def protocol_sha256() -> str:
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()


PROTOCOL_SHA256 = protocol_sha256()


def n_instances(env: str) -> int:
    return PROTOCOL["n_instances_of"].get(env, PROTOCOL["n_instances"])


def dev_instances(env: str) -> int:
    return min(n_instances(env), PROTOCOL["max_dev_instances"])


def instance_keys(seed: int, n: int) -> jax.Array:
    """[n, 2] uint32. Key i fixes instance i completely: hidden parameters, initial state and the
    exogenous noise of every step. It does not depend on n."""
    root = jax.random.PRNGKey(seed)
    return jax.vmap(lambda i: jax.random.fold_in(root, i))(np.arange(n))


def instances_of(env: str) -> str:
    """The id that the evaluation instances of ``env`` were drawn for: its own, or that of the version it replaces."""
    return PROTOCOL["instances_of"].get(env, env)


def eval_seed(env: str) -> int:
    return int.from_bytes(hashlib.sha256(PROTOCOL["eval_seed_text"].format(env=instances_of(env)).encode()).digest()[:4], "big") >> 1


def eval_set_sha256(env: str) -> str:
    keys = np.asarray(instance_keys(eval_seed(env), n_instances(env)), dtype="<u4")
    return hashlib.sha256(keys.tobytes()).hexdigest()


def twin_budget(learner) -> int:
    """The method's own training allowance in the twin, including any shorter budget set by the learner."""
    return getattr(learner, "twin_steps", 0) or PROTOCOL["twin_budgets"][""]


def tuning_cap(horizon: int, budget: int = 0) -> int:
    """Plant steps a method may spend on the search for one table. It grows with the episode, because scoring is done on whole episodes."""
    c = PROTOCOL["tuning_cap"]
    return c["runs"] * (max(c["trial_steps"], min(int(budget), max(PROTOCOL["tables"]))) + c["score_episodes"] * int(horizon))


def classics(env: str | None) -> list[str]:
    return PROTOCOL["classics"].get(env, [])


def rules_to_beat(env: str | None) -> list[str]:
    return PROTOCOL["rules_to_beat_of"].get(env, PROTOCOL["rules_to_beat"])


def budgets(env: str | None) -> list[int]:
    """The numbers of plant steps a learner may be trained with in this environment."""
    return [*PROTOCOL["budgets"], *PROTOCOL["long_budgets"].get(env, [])]


def split_budget(budget: int, horizon: int) -> tuple[int, int]:
    """(plant steps per tuning trial, plant steps of the final run). First is 0 if tuning is skipped."""
    p = PROTOCOL
    trial = int(budget * p["tune_fraction"]) // p["n_trials"]
    if trial < p["min_trial_episodes"] * horizon:
        return 0, int(budget)
    return trial, int(budget) - trial * p["n_trials"]

# Leaderboard

Mean episode return on the plant with a 95% interval, for policies that see raw sensors only and train on at most 100,000 plant steps. A second
table has the results at 1,000,000. Higher is better. Returns of different environments cannot be compared. The rules below are version 3 of the
evaluation protocol.

<!-- leaderboard:begin -->
*No official results yet.*
<!-- leaderboard:end -->

## Rules

1. **The plant is expensive, the twin is free.** Every plant step counts: tuning, random warm-up, checkpoint selection. Steps in the twin
   and in learned models are reported in columns of their own. The budgets of a training run are 1,000, 10,000, 100,000 and 1,000,000 plant steps;
   the main table is the one at 100,000. Methods that train in the twin alone get up to 4,000,000 or up to 20,000,000 twin steps, as the row says, and
   appear at every budget.
2. **Nothing hidden reaches a policy or a learner.** From the plant a learner gets the observation, the reward, the end of the episode, the cost
   terms and the constraint flags. `state`, `params` and `privileged()` of the plant are off limits. The twin may be used in any way.
3. **The same ceiling on tuning for all.** Settings are searched before the official run, on tuning seeds: at most 36 settings and 96 training
   runs per method, kind of observation and table, each no longer than the budget of the table (100,000 steps are always allowed) and scored on
   128 episodes. The best 8 are trained again with 5 new seeds and scored on 512 fresh instances, only to choose the setting. Among those that violate the constraints no more
   often than the version of the rule that violates least, the one with the highest return is taken. All plant steps of this, failed searches included, are listed beside the
   result and are not part of the budget. A method that used more than the ceiling is marked. Rules that come with an environment declare their
   cost in the same column.
4. **Tuning, training and evaluation use different seeds.** All policies of an environment are scored on the same evaluation instances. Their number is chosen so
   that a small part of the room above the opponent can be resolved: 512 for adaptive optics; 128 for any other.
   An instance is the hidden parameters, the initial state and all noise. The set follows from the environment id with its
   version, so a new version starts with fresh instances. It is used once per result. A repeated run needs a reason, and the reason stays in the
   result file.
5. **The discount belongs to the task.** The environment declares it with one alternative and a reason. No others are tried.
6. **Ten training seeds.** The result in the table comes from ten further training runs with the chosen setting, whose seeds were not used in rule 3. The 95% intervals resample training seeds and instances independently (Owen, arXiv:0712.1111). Differences to the
   rule are paired on instances. Methods whose paired difference to the best one has an interval that contains zero share the first place. A
   training seed has failed if its policy completes the task in fewer than half of the episodes; failed seeds are counted, not left out.
7. **The mean return is not enough.** The mean of the worst 5% of episodes, the share of episodes with a constraint violation and the
   success rate stand next to it.
8. **Failing must not pay.** Before each run, the constant action that ends episodes soonest is compared with random actions. If the quick
   failure scores higher, the environment is refused.
9. **One column ranks.** The order and the comparison with the rule use the policy on `sensors`. The policy on `belief` has columns of its own.
   A method with violations in more episodes than the version of the rule that violates least keeps its place in the
   order, but cannot take the first place. Policies on `full` are listed as reference (sees the true state) and are not ranked.
10. **Losing to the rule or to the MPC stays in the table.** A cell that has not been run reads "not run", with the reason where there is one. A row that was
    added after the others had been scored carries its date; its settings were registered before its own score, and no official score was used to change anything.

## Submitting a result

`leaderboard/settings.json` and `leaderboard/LEADERBOARD.json`, named below, come with the first official results.

The evaluation program is not in this repository yet, so nothing can be submitted. To check a row of the table, run its command
(`scripts/reproduce_row.py`): it trains the method with the settings of the table, `leaderboard/settings.json`, and compares the result with our training
seeds. To compare your own policies, use `pg.evaluate` with one seed for all of them, and do not call the numbers leaderboard results.

The program writes one file per environment, method, observation and budget: return, worst 5%, violations and success with intervals, the
returns of all episodes, the plant, twin and model steps of tuning and training, the registered settings, the training seeds, the hashes of
protocol and evaluation set, the device and the JAX version. It collects them in `leaderboard/LEADERBOARD.json`, and `python leaderboard/render.py` writes the table above from that file. Do not edit the
table by hand.

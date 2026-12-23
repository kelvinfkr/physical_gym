# Reproduce a leaderboard row

[简体中文](README.zh.md)

We trained and scored the official policies with the code in `reproduce/`.
The learners and the code that searches for settings are in `exam/`.
Physical Gym supplies the environments, state estimators, spaces and scoring.

## Train one row

Use Python 3.10 or later. Run these commands from the repository root.

```bash
python -m pip install -e .
python -m reproduce.train --env rocket-landing-v1 --row residual --obs sensors --budget 100000 --out runs/
```

By default, `train` uses all seeds from the row’s `policies` entries in their original batches.
It prints plant, twin and model steps per seed. A trainer can flag a run for too many updates with nonfinite gradients.
For general PPO this means more than `max_nonfinite_fraction` of updates were skipped. The default is 1%.
If the trainer returns a flagged policy, `train` warns you and still saves it.

All methods use one file format, including adaptive optics and `sysid_mpc`.
The file holds the row labels, settings, seeds, parameters, requested steps, actual training steps and flags.
The first axis of each array follows the seed order.

A full run writes `<env>__<row>__<obs>__<budget>.policies.pkl`.
If the step count or seed list changes, the name adds `__<steps>__<seeds>` before `.policies.pkl`. Multiple seeds are joined with underscores.

This smoke test runs for up to 2,000 steps. It can end before the first actor update.

```bash
python -m reproduce.train --env rocket-landing-v1 --row residual --obs sensors --budget 100000 --seeds 101 --steps 2000 --out runs/
```

Each command reads `reproduce/rows/<environment id>.json`. Use `--rows FILE` to read another file.
If a name occurs more than once, add `--obs sensors` or `--budget 100000`, or both.
Use `--budget 0` to select a row with zero plant steps. For these learners, `--steps` limits work in the twin or network.
General SHAC and randomised twin PPO reserve part of that allowance for scoring.
The printed training count excludes these episodes. Whole rollouts can also leave steps unused.
A request below the minimum gives the smallest valid `--steps` for that row.
Battery calibration needs at least 50 steps.

The rocket has two long PPO rows. Select them with `--budget long`. They train one seed after the other, with [their own program](long_rocket.py).

```bash
python -m reproduce.train --env rocket-landing-v1 --row ppo+falling_rate --obs sensors --budget long --seeds 201 --out runs/
```

## Score a policy

Replace `runs/...` with the policy file from `train`. Planners and controllers need no training or policy file.

```bash
python -m reproduce.score --env rocket-landing-v1 --row residual --obs sensors --budget 100000 --policy runs/... --episodes 512
python -m reproduce.score --env rocket-landing-v1 --row rule --obs sensors --budget 0 --episodes 512
```

`score` defaults to 512 development episodes per seed. For a saved policy, it prints requested and trained steps for each seed. It reports differences from the registered allowance.
It prints mean return and the share of episodes with any violation. The [evaluation instances](../leaderboard/README.md) are still sealed.

## Compare your run with the table

**Policy hashes.** `train` prints a SHA-256 hash for each seed. It hashes the named parameter arrays.
Changing the labels leaves the hashes unchanged. At full length, `train` checks each seed, even if you train only one.
It combines `params_sha256` from the row and its batches by seed.
Each list must match its seed count. A null entry means no hash was recorded there.
Duplicate seeds, duplicate hashes for one seed and conflicting entries are errors.
Shorter runs print the hashes without comparing them. Using fewer seeds can change the last digits.

**XLA options.** The commands set the XLA flags of the row, or [deterministic defaults](./_flags.py) if it lists none. Flags in your `XLA_FLAGS` win over ours.
Our additions are tried first. Those that your JAX rejects are reported and skipped. With `JAX_PLATFORMS=cpu`, or with `CUDA_VISIBLE_DEVICES` empty, no GPU flag is added.

`train` prints the card, JAX version and flags, and says where they differ from the row. Each of them can change the last digits, so we do not promise the same hash.
If yours differs, compare the scores.

**Rows we trained again.** Three full rows, all ten seeds, with the commands above:

| Row | Card of the row | Our card | Seeds with the same hash |
|---|---|---|---:|
| Balloon, `ppo_on_rule` | RTX 4090 | RTX 4090 | 10 of 10 |
| Balloon, `ppo_on_rule` | RTX 4090 | L40S | 0 of 10 |
| Rocket, `ppo_on_rule` | L40S | L40S | 10 of 10 |
| Rocket, `residual` | H100 | H100 | 10 of 10 |
| Rocket, `residual` | H100 | L40S | 0 of 10 |

On the same type of card the policies are the same bit for bit. On another type, rounding differs and the policies drift apart. For the rocket's `residual` on the L40S, the program behind the official scores and this one agree on all ten seeds. Over 512 development episodes per seed, the mean return of its L40S policies minus the official ones is +0.11, 95% interval [-0.20, 0.44].

**The score.** If hashes differ, compare returns on the same episodes.
`score --against FILE_OR_NAME` prints the mean paired difference and its 95% interval.
Use a controller name such as `rule`, or a trusted policy file with a suffix or path separator.
A bare controller name takes priority over a local file. Use `./rule` for that file.

Once the official files are available, use this command to recompute the tables from the episode scores.

```bash
python -m physical_gym.leaderboard.recompute
```

## Repeat the search and choose a setting

```bash
python -m reproduce.search --env rocket-landing-v1 --row residual --obs sensors --budget 100000 --out runs/
python -m reproduce.choose --env rocket-landing-v1 --row residual --obs sensors --budget 100000 --out runs/
```

Use the same directory for both commands.
`search` marks `<env>__<row>__<obs>__<budget>.search.json` incomplete before running trials.
`choose` checks the row, inputs and completed trials. It writes the same stem with `.chosen.json`.
It prints the setting, the limit, whether it was met and the file path.

The general search tries 24 settings with two seeds each, then 12 with four seeds each. Three repeat, giving 33 distinct settings.
If the registered search tried another number of settings, the command says so. The battery calibration has its own schedule.
For the learners of adaptive optics except `tdmpc2` the search draws 24 settings and then 12 near the best, each scored on 64 episodes, from the ranges of the registered searches. The registered lists hold the first
36 settings of several such searches, so the settings themselves differ.
For `sysid_mpc`, it fits one prior with a 1,000 step allowance and tests 36 settings.
The setting `price` changes the reward of the training only. For every step and every limit in `info["violations"]` that is broken, it subtracts `price` times the cost of the same name in `info["costs"]`,
or `price` itself if no cost has that name. Only the battery has costs with the names of its limits. On the other environments each broken limit costs `price` per step.
On the tokamak a lost plasma (`plasma_lost`) therefore costs `price` once; the charge for the remaining steps (`lost_plasma`) is not multiplied.
Suffixes reuse the parent search. `+potential` requires potential shaping when choosing.
`+limit` uses the violation rule below. `_20m` names a larger twin allowance.
A `+best_of_<n>` choice came from a longer search. Only the first 36 settings can be repeated here, so the command stops.

The general chooser pools repeated settings and omits refused ones.
It ranks by mean return and assigns a score of `-1e30` if any run was flagged.
Adaptive optics takes distinct settings in order of return.
Battery calibration ranks by the violation rule below.
`choose` retests up to eight settings on 512 fresh instances with five new seeds or five new battery priors.

After confirmation, the general chooser keeps settings with no flagged runs if any exist.
Otherwise it keeps all candidates. A run is flagged when the trainer reports `finite_gradients < 1`.
For general PPO, skips at or below the threshold do not set this flag.
The optics and battery choosers omit this filter.
All three use the lowest violation share among the rule versions on the same instances as the [limit](../leaderboard/README.md#rules).
They take the highest mean return at or below the limit.
If none qualify, they take the lowest violation share.

## Dreamer, TD-MPC2 and PETS

Physical Gym corrected these three learners. A held action now stops when the episode ends.
The official rows used the earlier code in `reproduce/`. An old action can continue into the first steps of the next episode.
The held action affects only rows with `action_repeat` above 1. The default is 1.
DreamerV3 in the package also clips the action before it scales it.
The same settings therefore give different results in the package. We did not repeat the official runs.

| Environment | Row | Action held for | Plant steps with an action of the episode before |
|---|---|---|---|
| Rocket | TD-MPC2, sensors | 5 steps | 0.22%, 0.25% (two seeds) |
| Battery | TD-MPC2, sensors | 5 steps | 0.89%, 1.10% (two seeds) |
| Tokamak | TD-MPC2, sensors | 20 steps | 3.11%, 3.93% (two seeds) |
| Adaptive optics | TD-MPC2, sensors | 1 step | 0%, no action is held |
| Balloon | TD-MPC2, sensors | 1 step | 0%, no action is held |
| Rocket | DreamerV3 | 10 steps | 0.80% (ten seeds, 0.75% to 0.86%) |
| Tokamak | DreamerV3 | 2 steps | 0.56% (ten seeds, 0.22% to 1.29%) |

The shares above 0 were counted step by step in extra training runs of 100,000 steps with the settings of the row and other seeds.
Such steps count against the budget. The learner does not train on them.

The DreamerV3 row of adaptive optics that corrects the rule holds no action. It differs because of the clipping.
**Before and after the correction, rocket, TD-MPC2.** Same settings, same 10 seeds, same 512 episodes. Mean return is -31.58 [-33.05, -30.31] with the correction and -32.15 [-34.69, -30.33] without.
The paired difference is +0.57, 95% interval [-1.94, 3.26]: no difference was detected. No episode succeeded with either version. For the tokamak the corrected version scored 4,658 lower, 95% interval [-10,372, -809], at a mean return of about -31,000 without it. The two versions were trained in different seed groups and on different cards there, and one seed makes up most of the gap, so this does not isolate the effect of the correction; every episode violated a limit and none succeeded with either version. We have not made this comparison for the other environments.

**Rows affected.** Of the 151 registered rows, five hold an action: TD-MPC2 on the battery, the rocket and the tokamak, and DreamerV3 on the rocket and the tokamak.
The order of clipping concerns the six DreamerV3 rows. There is no PETS row.

## How long a row takes

Minutes of card time for all ten seeds together, as recorded in training. The cards were RTX 4090, L40S, H100 and H200, often shared with other jobs. Each row names its cards.

| Row | Battery | Balloon | Rocket | Tokamak | Adaptive optics |
|---|---:|---:|---:|---:|---:|
| `ppo` | 0.8 | 1.3 | 1.3 | 0.7 | 0.8 |
| `ppo_recurrent` | 1.2 | 1.2 | 1.1 | 1.3 | 0.6 |
| `sac` | 1.7 | 3.0 | 5.3 | 9.0 | 5.2 |
| `td3` | 1.0 | 4.3 | 1.7 | 22 | 4.7 |
| `residual` | 0.8 | 2.0 | 3.3 | 10 | 4.9 |
| `ppo_on_rule` | 0.4 | 2.3 | 2.5 | 1.8 | 1.2 |
| `sac_on_rule` | 5.9 | 11 | 15 | 9.4 | 11 |
| `shac` | 1.5 | 3.9 | 13 | 95 | 1.7 |
| `shac_20m` | 7.5 | 114 | 57 |  | 12 |
| `mbpo` | 25 | 102 | 132 | 191 | 57 |
| `dreamer` | 39 | 18 | 3.6 | 16 | 13 |
| `tdmpc2` | 16 | 60 | 26 | 65 | 154 |
| `sysid_mpc` | 3.5 |  |  |  |  |
| `twin_residual` | 2.4 |  |  |  |  |
| `ppo_on_rule_over_cap` | 0.8 |  |  |  |  |
| `sac_on_rule_over_cap` | 2.2 |  |  |  |  |
| `ppo_dr` | 0.7 | 8.8 | 1.4 | 19 | 1.0 |
| `ppo_dr_20m` | 1.2 | 19 | 3.0 | 68 | 4.5 |
| `ppo_dr_on_rule` | 3.5 |  |  |  | 0.9 |
| `ppo_dr_on_rule_20m` | 27 |  |  |  | 2.8 |
| `ppo_in_pinn` | 0.5 |  |  | 1.0 |  |
| `ppo_in_twin` | 0.4 |  |  | 14 |  |
| `sac_in_twin` | 2.0 |  |  |  |  |
| `shac_in_pinn` | 4.0 |  |  |  |  |
| `ppo_recurrent_on_lqg` |  |  |  | 0.9 |  |
| `ppo_recurrent_on_rule` |  |  |  |  | 0.8 |
| `mbpo_on_rule` |  |  |  |  | 49 |
| `dreamer_on_rule` |  |  |  |  | 4.6 |
| `shac_on_rule_20m` |  |  |  |  | 15 |
| `shac_on_rule` |  |  |  |  | 9.9 |

All of these rows together took 27 card hours. The two long PPO rows of the rocket took 10.1 hours for 9 seeds of 2 billion steps and 4.3 hours for 10 seeds of 800 million.

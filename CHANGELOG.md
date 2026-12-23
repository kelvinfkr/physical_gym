# Changelog

## 0.3.1 (2026-12-24)

Corrections only. With default settings and valid actions the environments, twins and estimators compute the same as in 0.3.0. No published score and no rank has changed.

### Official results

- **Tuning cost.** Twenty result files said that the search took 0 steps in a learned model. These steps were not recorded; the files now say `null`. For the three rows trained in a physics-informed network an estimate is given: about 136 million steps.
- **TD3 on the rule of adaptive optics** (`residual`, −434.17). The result file said `zero_init: true` and `policy_start: 20000`. The training used neither; the values came in from a default when the policies were scored.
  File and default are corrected, so `reproduce.train` now trains under the conditions of the official run.
- **Two long runs of the rocket.** The recorded settings were those of the short runs. They now are those of the program that trained: 4,096 plants side by side, 524,288 decisions per update, minibatches of 65,536, a shaped reward.
  The learning rate of `ppo+falling_rate` falls to 1/16 of its first value, not to 0.
- **Trained methods above every rule.** There are two, not one: beside recurrent PPO on the LQG of the tokamak also `sysid_mpc` on the battery, a planner that calibrates the twin on 996 plant steps.
- **Input of the learners on the balloon.** It leaves out the wind measured at the balloon and the wind gradients, and gives the wind across the direction to the station without its sign. All learners of the balloon used it.
  Now stated with the table. The default is unchanged.
- **Input of the learners on the rocket.** Of the balloon sounding it gives the wind at the present height only, while the rule uses the whole profile. All learners of the rocket used it. Now stated with the table. The default is unchanged.
- **Small shares and missing counts in the tables.** Shares of violations below 0.05% were printed as 0.0%; they now read `<0.05%`. A cost of the search that lacks the steps of some runs now carries a ≥.
- **How two limits are counted.** The gimbal angle of the rocket and the stroke in adaptive optics count as asked for, before they are cut at the limit. Now stated with the tables.
- **Share of episodes that end early** (`early_termination_rate` in the result files). It was 1.0 in all 42 rows of the battery, because its time limit is an end of the task and counted as early. It now counts episodes shorter than the time limit.
  Five rows of the battery and nine of the rocket change, four of the balloon and the tokamak by less than 0.002. It stands in no table; returns and violations are unchanged.
- **Balloon rule on the published forecast** (`rule_forecast_only`). The table called it the same rule. It has the same form, but each of the two was tuned on its own.
- **SHAC on the balloon** was trained with the jump of the reward at 50 km. `reproduce` still does so, to repeat the official runs.
- **The training setting `price`** multiplies the environment's own cost of a broken limit on the battery only. On the balloon, the rocket, adaptive optics and the tokamak it is subtracted once per step and broken limit, because no cost there
  has the name of a limit. A lost plasma therefore costs `price` once. Now stated in `reproduce/README.md` and with the table of the tokamak.
- `python -m reproduce.train --row sysid_mpc` for the battery calibrated on 99,960 plant steps, not on the 996 of the official row. The limit of 1,000 now sits in the calibration itself, and the command checks the 996. The search for this row stopped with an error; it runs again.

### Results of users that can change

- **Chosen estimates on the rocket and the balloon.** `pg.learn` and `pg.compare` dropped estimates chosen with `assim.register_view`, or on the rocket took one for another, in part without a message.
  They now stop before training and name the environment, the estimates and what works. Affected: anyone who trained with such a view on these two environments
  ([which choices](docs/state_reconstruction.md#what-reaches-the-network-on-the-rocket-and-the-balloon)).
- **Tilt of the rocket.** The two tilt commands were not limited to their range of 15 degrees each, and `info["violations"]` did not show it. `pg.make`, `pg.make_vec`, `assim.make` and `pg.evaluate` now limit actions to the action
  space, number by number, on all physics tasks of the package. The limit holds for each of the two commands; with both at the bound the commanded axis tilts by about 20 degrees.
  Affected: only controllers of your own that gave the rocket actions outside the range. The official policies of all 27 rows of the rocket were replayed on development episodes: none took such an action, so the scores stand. Learners limit their actions themselves. `core.make` still does not limit.
- **SHAC on the rocket and on the balloon trains differently.** `pg.learn("rocket-landing-v1", "shac")` turned the ignition height into a yes/no request, which has no derivative; the smooth twin now gets the request itself.
  `pg.learn("loon-balloon-v2", "shac")` and `python -m physical_gym.mbrl.train` left the jump of the reward at 50 km as it was; it is now smoothed over 10 km in training. Policies trained this way differ from those of 0.3.0. No official score used these entries.
- **Random keys.** `pg.evaluate` gave a policy keys from which it could work out the hidden parameters of an episode; a controller under `on=` got the key of the sensor noise. `split(key, n)[i]` equals `fold_in(key, i)` in JAX.
  Policies and controllers now have keys of their own. Scores of policies that use random numbers change, for example the random policy, `cem`, `mppi`, trained `dreamer` and `tdmpc2` policies, `twin_mpc` on the battery, the balloon and the tank, and the rule of the rocket if it runs its own filter. The official scores did not go through `pg.evaluate`.
- **Built-in controllers of the balloon with `obs="belief"`** took in the same wind reading twice: once in the environment, once in the controller. They now use the reconstruction of the environment.
- **Options that were ignored** now act: `scale=` with `obs="belief"` on the balloon, `every` in the parameters of the battery planner, `gamma` given to `python -m physical_gym.mbrl.train` for `ppo`, `ppo_recurrent`, `sac` and `td3`,
  and `max_ignitions=0` on the rocket.
- **Options that were ignored** and cannot act now stop with an error: `twin_params` for the estimators of the battery and the tokamak, `on` or `scale` of `cem` and `mppi` against another `base` or `residual_scale`.
- **Discrete actions** outside the space are set to the nearest choice by `pg.make` and refused by the Gymnasium adapters. CartPole, MountainCar and Acrobot took them as they came.
- **Several instances with different parameters.** `reset(options={"reset_mask": ..., "params": ...})` of the Gymnasium vector adapter also changed the parameters of the instances that were not reset. `ClipAction` and `RescaleAction` used the bounds of
  the first instance for all.
- **`evaluate_reconstruction`.** `mean_std` is the mean of the stated deviations, `truth_sd` the spread in the test episodes, and diagnostics skip the warmup and weigh every step alike, whatever the batch. Without any sample after the warmup it stops.
- **Tokamak estimator.** Records of readings that have not arrived yet are left out. The readings of the environment itself were never affected.
- **Likelihood of the balloon** (`log_likelihood`) uses the noise of its instruments.
- **After the end of an episode,** NaN from the simulator no longer spoils the return of a finished episode or the choice of a planner, and `export_rollout` no longer writes costs and events.
- **Learners.** `mbrl.train` scores the final policy also when it differs from the last checkpoint. Safety margins of the planners count an incomplete last decision. The checkpoints of PETS give the steps really taken.
  A plant that waits (`VecPlant.step(..., wait=...)`) returns zeros, not readings that nobody counts.
- **Own surrogate models.** Limits given partly as yes/no and partly as numbers no longer invent violations. `trust=` with an `encode` of your own stops: the members do not share a state there.
- `Box` spaces of integers and booleans respect their bounds.

### Messages, checks and documentation

- With `JAX_ENABLE_X64=1` the adaptive optics, balloon and tokamak tasks failed inside `lax.scan` with a message about types. They support only JAX's default 32-bit mode and now say so at the start.
- The first use of the battery inside a `with jax.enable_x64(True):` block left the whole process in 64-bit mode. It no longer does.
- [docs/state_reconstruction.md](docs/state_reconstruction.md#what-reaches-the-network-on-the-rocket-and-the-balloon) lists which estimates `obs="belief"` gives to the network on the rocket and the balloon.
- Balloon: the pump is charged for the duty that is asked for, also where a safety limit cuts it. `info["pump_duty_used"]` gives the duty that was run. Replayed on 512 development episodes, charging the duty that was run would raise the mean return of the 25 official policies by about 0.03 at most and change no rank. The planners leave out that forecast errors drift with the wind.
- Rocket: the deck speed uses the formula for small angles and the sea beside the deck has none. In a replay of 24 of the 25 official policies on 512 development episodes, the exact speed changed no landing, no violation and no rank, and no mean return by more than 0.015. The smooth landing goal differs from the verdict also at zero width.
- The rules in [leaderboard/README.md](leaderboard/README.md) name their exceptions: episodes per search run, discounts tried, the choice of the rules, the check of quick failure on the tokamak.
- The Chinese README names the same institutions as the licence: universities, schools and public or non-profit research institutions. The quickstart says that `violation_rate` is a dictionary with one share per limit.
- `assert_blind_choice` also hides the parameters that were drawn for an episode.
- Adaptive optics: 28 of the 68 lenslets lie partly outside the pupil, and the sensor has no mask for the light. What this does to the scores was not measured.
- `python -m reproduce.search` for adaptive optics took the amplitude of the actions, the number of frames and the centering of the reward from the chosen setting. It now searches them in the registered ranges:
  0.1, 0.3 and 1 of the action range from scratch, 0.02, 0.05 and 0.1 on a rule, 1 or 5 frames. If every setting breaks the limit on violations and two break it equally often, it now takes the one that stood higher in the search, as for the official rows, not the one with the higher return.
  It says where a registered search was longer. `python -m physical_gym.leaderboard.recompute` compares every number of the tables.
- `pg.check_surrogate` states how many different starts it used. The log of `pg.learn` gives the discount of `tdmpc2` and the controller of the planners. `EnKF` refuses fewer than two members, the balloon a negative `smooth_edge_km`.
- JAX output of the Gymnasium vector adapter has the masks and `final_info` that the documentation promised.

## 0.3.0 (2026-12-23)

**New**

- The first official scores: all 151 rows that were registered beforehand, on sealed instances. See the [leaderboard](leaderboard/README.md).
- Environments `tokamak-v2` and `tokamak-lsn-v2`: hold the shape and position of a plasma with 18 magnets. They were compared with independent programs four times and passed none of the
  comparisons; the validation level is V1. In the fourth, 85 of 92 items are within tolerance; one limited equilibrium fails in all 7 of its items. See the [page](docs/envs/tokamak.md).
  Known limits: about once in 500,000 steps of the twin a safeguard of its solver acts. The residual of that step is unreliable, so the step may be judged wrongly as a loss of the plasma, or as none; gradients are not
  affected. The official SHAC rows were trained with the safeguard, PPO in the randomised twin without it: non-finite numbers then came up in 32 of 20.48 million steps of a random policy. The plant and the
  scores do not use this solver. And a lost plasma costs 20 for every
  step that is left, while very bad control can cost more per step, so an early loss can score higher.
- Environment `rocket-landing-v1`: land a booster on a moving ship. Its twin is `rocket-landing-twin-v2`.
- Environment `loon-balloon-v2`: keep a stratospheric balloon near its station.
- Environment `battery-fastcharge-v1`: charge a lithium-ion cell fast without lithium plating.
- Your own environments and methods, without a change to the package: `register_env`, `register_algo`, `--import` on the command lines, or an entry point of your package.
- `check_env` and `check_algo` test whether they keep the rules, name every broken one and say how to mend it. The environments of the package go through the same check.
  On a GPU, set `XLA_FLAGS=--xla_gpu_deterministic_ops=true` before JAX starts: without it two runs of a planner on the same readings can differ, and the check then says that the device does not repeat itself.
- A method of your own cannot step the plant after its training has ended, and its count of plant steps is checked against the budget in every run.
- `compare` and `table`: train several methods, score them on the same episodes, print a table with the columns of the leaderboard.
- Adaptive optics: `pg.baselines("adaptive-optics-v1")["wiener"]`, the fixed Wiener predictor of the tables with its settings from the plant, so that every controller in the tables can be built by name.
- `python -m physical_gym.leaderboard.recompute` computes every table of the leaderboard again from the score of every episode, which is now in the repository together with the registered
  settings of every row. The evaluation instances follow after the last scores; until then their SHA-256 is given.
- [`reproduce/`](reproduce/README.md): the code that trained the official rows, with its searches. It is not part of the installed package.
- Neural surrogates, experimental: `fit_surrogate` fits a network to steps of the twin or the plant, or to the equations of a network of your own; `learn(..., model=...)` trains or plans in
  it, `check_surrogate` measures its errors. Steps of the plant, the twin and the network are counted separately, and scores come from the plant only. See [docs/surrogates.md](docs/surrogates.md).
- `battery-fastcharge-pinn-v1`, experimental: the battery with a network trained on the equations of the cell in place of the simulator. See [docs/envs/pinn.md](docs/envs/pinn.md).
- `adaptive-optics-pinn-v1`, experimental: adaptive optics whose turbulence is moved by a network trained on the transport equation. Same page.
- `rocket-landing-pinn-v1`, experimental: the booster with a network trained on the equations of motion in place of the flight integrator. See [docs/envs/pinn.md](docs/envs/pinn.md#rocket).
- `tokamak-pinn-v2`, experimental: the tokamak whose force balance is found by a network trained on the Grad-Shafranov equation. Same page.
- `loon-balloon-pinn-v2`, experimental: the balloon with a network trained on the differential equations of the vehicle in place of its time steps. See [docs/envs/pinn.md](docs/envs/pinn.md#balloon).
- `save` and `load` for the state of a training; methods of your own can resume from it.
- `assim.register_view(..., keep_sensors=False)`: train and score on chosen estimates without the raw readings; `examples/estimates_only.py`.
- `twin_start`: what a planner of your own needs to begin in the twin from the estimated state; `examples/own_planner.py`.
- A quickstart, a page on the methods, and one on adding your own; two examples, `own_environment.py` and `own_algorithm.py`.

**Changed**

- `evaluate` starts at seed 1000 unless told otherwise (it was 0, where `learn` starts, too). It warns when it scores a twin, says in `complete` whether whole episodes were played, and refuses
  environments inside wrappers, which it ignored before.
- `scripts/measure_speed.py` and the page of adaptive optics: speed with and without state reconstruction, on an H100, an L40S and an RTX 4090.
- `Pendulum-v1` against Gymnasium over whole episodes in 64 bit: the limit of the test is computed now. Gymnasium runs the same episodes with its state changed by one unit in the last place after
  every step; its own largest deviation, about 6.0e-9 for the state and 2.1e-8 for the reward, is the limit. We measure 1.2e-9 and 4.3e-9 on a CPU.

**Corrections that can change your results.** They come from a review of 0.2.0 after its release. If you trained with one of these methods, train again.

Scoring:

- `evaluate` and `evaluate_policy` multiplied matrices in the reduced precision that JAX uses by default on recent GPUs, while training used full 32-bit precision. The same policy then acted slightly
  differently when it was scored. Both use full precision now, unless you have set a precision. No need to train again; scores on a GPU can change. The official evaluation scores in full precision too.

PPO, SAC, TD3, SHAC:

- `"ppo"`, `"ppo_twin"` and `train_ppo` with bounded actions and an entropy bonus, which is the default (`"ppo_recurrent"` only with `action_bound="tanh"`): the bonus used the entropy before the squashing, which rewards actions at the bound. It uses the entropy of the action itself now. Without the bonus nothing changes.
- PPO, SAC, TD3, MBPO, SHAC: in long runs with few parallel environments the running mean of the observations could stop moving, because the change was below 32-bit rounding. The sum is kept with a correction term now.
- SAC with several reward steps (`n_step` above 1): the entropy terms between the first and the last step were left out of the target, so its value estimates were off. They are included now, and their noise is drawn from a key of its own; it was that of the policy loss. The default, `n_step=1`, was not affected.
- TD3: the delay of the policy counted warm-up steps, so the first policy update could come one update too early. It counts critic updates now.
- SAC and TD3: with a small replay buffer the last observation of an episode cut by the clock could be replaced by that of another one without a warning. Training stops with an error now.
- SAC and TD3: where `num_envs * grad_steps` is not a whole number, the number of updates was rounded in every round, so 8 environments with 0.3 updates per step made 2 updates a round instead of 2.4. The fraction is carried over now. At least one update a round is still made.
- SAC and TD3: `start_steps=0` still played one random round. It plays none now.
- SHAC: a skipped update still moved the policy a little, through the momentum of the optimiser, and the critic's warm-up filled that momentum. Both leave the policy and the optimiser untouched now.
- SHAC: a run too short for its number of checkpoints was lengthened without a word, and one no longer than the warm-up of the critic returned an untrained policy. The first
  gets fewer checkpoints now; the second is refused.
- PPO: `seed=` among the settings silently replaced the seed of the run. `learn` refuses it now, and `total_timesteps=` too.
- A very small budget could be exceeded. A budget too small for one update is refused now.

Methods that learn a model:

- MBPO: training began on transitions from a model that had not been fitted yet. No model transitions are used before the first fit now.
- MBPO: the number of model rollouts and of updates was counted per loop step, not per plant step, so more parallel plants meant less learning. Both are counted per plant step now.
- MBPO: the entropy term lost its gradient when an action was close to its bound. It uses the same stable formula as our SAC now.
- DreamerV3: when two training windows overlapped, it was undefined which one refreshed the stored states. The last one does now, and runs repeat.
- DreamerV3: with held actions, a warm-up given as `warmup_steps` was longer than asked, by the number of steps an action is held. It is counted in plant steps now.
- DreamerV3, TD-MPC2 and PETS with `action_repeat` above 1 (the default is 1): when an episode ended during a hold, the old action went on into the first steps of the next episode. A new episode begins with a decision of its own now. TD-MPC2
  spends the steps this saves on more decisions; PETS may use slightly less than its budget. The official results were trained with the earlier code. The same settings give other numbers here for every row with held actions.
- DreamerV3: a sampled action could lie outside [-1, 1] and was cut after the correction had been scaled, so a correction could exceed `scale`, and the plant did not get the action the model saw. It is cut first now. This changes the default behaviour of corrections with
  `scale` below 1; the official results were trained with the earlier behaviour, which concerns the DreamerV3 row of adaptive optics that corrects the rule. In one comparison on adaptive optics with a correction of 0.05 the return fell by 38.8, 95% interval 15.6 to 62.0.
- DreamerV3: `train_ratio` was rounded to whole updates in every round of collection, so many ratios were missed. Up to 16 rounds are taken together now, and the plan names the ratio it reaches.
- DreamerV3: `imag_last=1`, and a discount of 0, gave NaN. Both work now. Tasks with discrete actions are refused with a message.
- DreamerV3: with `imag_last` above `batch_length`, `log["model_steps"]` counted imagined steps that were never made.
- DreamerV3 and TD-MPC2 with held actions: the first step and the reset could share random numbers. They are separate now.
- DreamerV3 and TD-MPC2 with held actions: where the time limit cut a hold short, what followed was discounted as if the hold had been complete. It is discounted by the steps taken now.
- TD-MPC2 with held actions: the default length of the random phase counted plant steps where the authors' code counts decisions, so it was too short.
- TD-MPC2 with 20 or more action dimensions: `log["model_steps"]` left out the two planner iterations that are added there.
- DreamerV3, TD-MPC2 and PETS: the number of checkpoints changed how long training ran. It no longer does.
- TD-MPC2: if every warm-up episode was shorter than the planning horizon, it trained on windows that crossed episodes. Such updates are skipped now, counted, and reported with a warning.
- TD-MPC2: a fractional number of updates per step was rounded in every iteration. With 0.5 a run made 3,500 updates where 2,000 were asked for. The fraction is kept now.
- TD-MPC2: the automatic reward scale is the typical reward of the warm-up. Where most rewards are tiny and a few are large, the large ones went past the largest value the model can represent and could not be told apart. The scale is now at least 1/2000 of the largest reward seen in the warm-up, and training warns when targets still go past the limit.
- PETS: every epoch drew a new random sample of the data and missed part of it. Every epoch goes once through the data of each network now.
- PETS: with a budget of a single trial it returned a model that had never been fitted. The first trial is shortened now so that a planned one follows the fit; a budget too small for both is refused.

State reconstruction and planning:

- `"mppi"` with `search_batch`: under JAX 0.5.0 it stopped with a division by zero. It runs now.
- State reconstruction: with very large time stamps a reading could be used one step before it arrived. Arrival is checked exactly now.
- Ensemble Kalman filter with `taper`: a sensor that was switched off for a variable could still move it. It cannot now. Without `taper` nothing changes.
- Extended Kalman and variational filters: a variable known exactly was given a tiny uncertainty. It stays exact now.
- `assert_blind_choice` and `python -m physical_gym.assim.blind` missed a tuning script that had imported `make` before the check began. They catch it now, and the run ends with the number of plants it sealed.
- Planners with `stop_at_limit=True` on fully observed tasks: the plan did not know how much of the episode had passed. It does now. The default is off.

Interface:

- Every policy that corrects a controller, and every learner that sees several frames: a critic with access to the hidden state could read that of the plant through the wrapper. It is refused now.
- `log["twin_steps_per_decision"]` of `"cem"` left out the candidates that iCEM adds.
- `learn` dropped the curves of SAC and TD3 during training. They are in `log["curves"]` now.
- `NormalizeReward` is Gymnasium's, number for number, and that one drops the last step of an episode from its running sum. The documentation says so now, and `episodic=True` keeps it.
- Rollouts with `auto_reset=False`: the steps after the end of an episode were counted as further episodes in the statistics. They are not now.
- The command line printed the return of the training episodes of PPO, which is not a score. Its line says so now.
- The report of the command line showed the default reward scale and discount even when you had set others. It shows the ones used now.

Tank, tables of the [page](docs/envs/toy_tank.md) measured again with this version, five training seeds each, mean return, higher is better:

| | Before | Now |
|---|---|---|
| Same 256 episodes as before, evaluation seed 1000: PPO, 499,712 plant steps | −9.8 | −8.8 |
| SHAC, 999,424 twin steps | −7.4 | −7.5 |
| `rule`, twin MPC | −7.6, −8.5 | the same |
| Evaluation seed 99999: `rule` | −7.28 | −7.45 |
| SHAC with readings; last 4; last 8; `belief` | −7.08; −7.05; −6.97; −6.61 | −7.97; −8.04; −7.72; −8.07 |
| PPO with readings, 98,304 and 999,424 plant steps | −17.69; −7.43 | −17.71; −8.85 |
| PPO, last 8 readings; `belief` | −9.59; −6.74 | −9.23; −7.92 |

The seed 99999 now gives other episodes than in 0.1.0, so the second half of the table mixes two causes: `rule` and the constant valves changed too. The old page said
that both learners gain from `belief`. In the new runs PPO does and SHAC does not.
The 95% interval of a mean over 256 episodes is about ±1.5 wide here (`rule`: −9.2 to −6.2), so most differences between these rows are within chance.

Adaptive optics:

- During the first 14 frames of an episode, the twin states that the estimator draws for planners took frames that do not exist yet for readings of zero. After the first frame their mean was off by 508 nm; now it is 120 nm (60 electrodes, twin). This affects methods that plan from such draws. The mean and uncertainty of the belief, and `rule`, `lqg` and `twin_mpc`, never used them.
- Page, table of the state estimator: the loop was closed by `rule_more_tuning`, not by `rule` as the page said, and the prior was not the one the estimator starts from. Measured again: the wavefront error with 60 electrodes, after 700 frames, is 96 nm now and 101 nm when the command acts (before: 100 and 105).
- Page: the weight of the reference that is told the future was chosen on the episodes it is reported on. It is chosen on tuning episodes now, 896,000 steps, which the table lists. The choice and the returns are the same.
- Page: the table of PPO on 14 mirror modes came from the PPO of 0.2.0, before the correction above. It is left out until the runs are repeated.

## 0.2.0 (2026-12-23)

- **New name.** The package and its repository are now called Physical Gym: `import physical_gym as pg`, https://github.com/kelvinfkr/physical_gym. Up to 0.1.1
  (commit 981c697) the name was `physical_gym_gallery`. There is no alias for the old import; replace the name in your code. The environment ids are unchanged. A clone
  made from the old address must be pointed to the new one: `git remote set-url origin https://github.com/kelvinfkr/physical_gym`.
- **New licence.** From this version on: [Physical Gym Academic and Research License 1.0](LICENSE). Source-available, free for non-commercial research and teaching at universities and research
  institutions; everyone else needs written permission first. Versions up to 0.1.1 stay under the MIT licence.
- `THIRD_PARTY_NOTICES.md` is complete now. It names the two files adapted from the authors' code (DreamerV3 and TD-MPC2, both MIT) and says for the rest what was rewritten.
- Removed because nothing used them: `VecEnv.sample_actions` of the core and `register_terminal_cost` of the planners.
- SciPy is listed as a dependency. The LQG controller needs it, and recent versions of JAX no longer install it (0.12.2 does not, 0.5.0 did).
- Known deviation: `Pendulum-v1` against Gymnasium 1.4.0, whole episodes in 64 bit: on a CPU the state differs by up to 1.2e-9 and the reward by up to 4.3e-9, rounding that accumulates
  over 200 steps; single steps agree to rounding. The limit of the test for this task is 1e-7 (1e-9 for CartPole and Acrobot), as in 0.1.0, and it passes.
- New environment `adaptive-optics-v1`: hold the image of a star sharp with 60 electrodes, 500 times a second; and `adaptive-optics-modal14-v1`, a small
  version for debugging. Each has a twin, a state estimator, tuned controllers (leaky integrator, minimum-variance rule, LQG, predictive control in the
  twin) and a validation card. PPO has been tuned on the small version only and does not reach the rule there. The official
  evaluation of the learning methods follows in a later version.
- `docs/state_reconstruction.md` marks the two code blocks that are sketches and do not run on their own.
- New learners: recurrent PPO, SAC, TD3 (model-free); MBPO, PETS, TD-MPC2, DreamerV3 (model learned from plant data). All through `pg.learn` and
  `python -m physical_gym.mbrl.train --algo`.
- `pg.learn(..., on="rule", scale=...)`: every learner can also learn a correction on top of a finished controller; `stack=` shows it several frames.
- **Withdrawn: the statement in `docs/api.md` of 0.1.1 and earlier that CartPole runs "about 100 times faster" than Gymnasium's NumPy version.** Its timing runs were
  too short to be trusted and no script for them was published.
- `scripts/measure_speed.py` measures the speed of any environment, so that every speed we state can be measured again.
- Training runs with full 32-bit matrix products on every GPU unless you choose a precision. Before, JAX shortened them on recent NVIDIA cards.
- Documentation corrected: `step` returns six values (Gymnasium's five and the state); only physics environments have a validation card, and Acrobot and the MountainCars have no
  twin; the page of the tank lists everything that is drawn per episode and says that the reward uses the true level; the number of evaluation episodes per environment.
- Policies that see the true state are now called "reference (sees the true state)" everywhere.

## 0.1.1 (2026-12-23)

- **Fixed: PPO was scored with its exploration noise.** The policy returned by `pgg.learn(..., "ppo")` and by `train_ppo`, and `--eval-steps` of
  `python -m physical_gym_gallery.train.ppo`, drew random actions; the policy returned for SHAC took the mean action. **The PPO row in the README of 0.1.0
  (−9.3), like those of earlier versions, includes this noise and cannot be compared directly with the SHAC row.** All of them now take the mean action;
  `train_ppo(..., deterministic=False)` and `--eval-stochastic` give the old behaviour. Training is unchanged. On the tutorial
  tank the noise cost the same five networks 0.7 to 1.4 points of return. The PPO table in `docs/envs/toy_tank.md` was always scored with the mean action.
- The table in the README is measured again: five training seeds for PPO and SHAC, mean and range, instead of one seed. It is generated from
  `docs/envs/toy_tank/readme_table.json`, written by `scripts/measure_readme_table.py`.

## 0.1.0 (2026-12-23)

- **Fixed: PPO computed wrong probabilities for policies close to a bound of the action.** In 0.0.2 and earlier the log probability was
  recovered from the action by inverting the tanh. In 32 bit that loses its digits once the mean before the tanh is larger than about 5 in absolute
  value, and the ratio of new to old probability is then wrong. Long training runs, and runs that continue from a cloned policy, may have been affected; a
  policy whose mean stays away from the bounds, as in ordinary short runs, is not. The sample before the tanh is now stored and used directly. The same
  seed still draws the same actions from the same policy. Tests: `tests/test_tanh_log_prob.py`.
- **PPO now skips and counts updates with NaN or infinite gradients** and stops when more than 1 % were skipped (`max_nonfinite_fraction`), as SHAC
  does since 0.0.2. The share is in `summary.nonfinite_update_fraction` and in the curve `skipped_fraction`.
- `pgg.twin_mpc` estimates the parameters of the episode: every particle carries its own draw from the twin's prior instead of the nominal values, and the default
  search is larger (1024 particles, 5 iterations of 128 candidates; was 256, 3, 64). Before, it was not converged and could not learn an unusual inflow.
- SHAC follows a faster target network (`target_alpha` 0.9, was 0.995) and keeps the learning rate of the critic constant (`critic_lr_decay=False`). With the settings of
  the paper the critic had not caught up with the returns when training ended. Its results change for the same seed.
- **JAX 0.5.0 or later is required** (was 0.4.30). JAX 0.5.0 changed the default random streams: before it the same seed gives other episodes, so results
  and the fixed trajectories in the tests can only be repeated from that version on (or with `jax_threefry_partitionable` switched on). The batched
  `lax.map` used by an estimator is also missing in 0.4.30.
- **The tank is now called `toy-tank-v1`.** The environment itself is the one of 0.0.1 and 0.0.2: 3 m² of area, and an overflow is charged 0.25 for every step that is
  left. Without that charge ending early would pay: a valve held at 0.3 overflows after 31 steps and scores as well as a tuned rule. That earlier
  form was version 0 during development and was never released, so the released one takes the number 1. `toy-tank-v0` still works and gives the same environment.
- State reconstruction as part of the environment: `pgg.make(name, obs="belief")`, the estimators in `pgg.assim`, and tests that an estimator
  sees nothing but the readings. For users of development copies: the estimator of the tank first modelled a tank with the default area and leak
  instead of the twin of this gallery, which made its level worse than the last gauge reading (error 0.200 m against 0.146 m). It now uses that twin
  (0.081 m against 0.140 m under random actions). No release contained the wrong one.
- Gymnasium-style interface at the top level of the package, wrappers, NumPy adapters for Gymnasium, five practice tasks, and CEM, iCEM and MPPI
  planners. **`pgg.make` now returns `(env, params)`**; the old functional contract is unchanged in `physical_gym_gallery.core`.
- Test tolerances against Gymnasium in 64 bit, where it is not 1e-13 per step and 1e-9 per episode: Pendulum 1e-7 per episode (largest measured
  6.6e-9, JAX 0.4.30); MountainCarContinuous 2e-7 per step and 1e-4 per episode (6e-8 and 1.6e-5), because its state is stored in 32 bit;
  Acrobot 1e-11 per step. Compiled and uncompiled steps of one environment are compared with a relative tolerance of 1e-5 and an absolute one
  of 1e-6 instead of bit by bit.

## 0.0.2

- **Fixed: the PPO defaults changed the objective.** `center_neg_reward=True` gave a training bonus for every surviving step on tasks with
  negative rewards, so on tasks that can end early PPO was trained for something other than the task. It is now off unless you ask for it
  (`center_neg_reward=True`, command line `--center-neg-reward`). Scaled rewards were also clipped at 10, which can shrink a rare large
  terminal cost but not the ordinary step costs; clipping is now off too (`reward_clip`, `--reward-clip`). Evaluation always used the raw
  rewards. The PPO row in the README was run again with the new defaults: return −9.8 (before: −9.6), one seed.
- **Fixed: SHAC skipped updates with NaN or infinite gradients without a word.** They are now counted in
  `log["nonfinite_updates"]` and in the `ledger` of the command line, and training stops with `NonFiniteGradientError` when more than 1 % of
  the updates were skipped (`max_nonfinite_fraction`; set it to 1 to only count). `train_shac` therefore returns the step counts and this
  count as its fourth value; before, that was the observation flattener. PPO does not have this check yet.

## 0.0.1

- Framework, `toy-tank-v0`, PPO, SHAC, twin MPC, evaluation and leaderboard tools.

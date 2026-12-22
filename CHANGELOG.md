# Changelog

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

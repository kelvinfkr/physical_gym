# Changelog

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

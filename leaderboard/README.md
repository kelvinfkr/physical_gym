# Leaderboard

Mean episode return on the plant, with a 95% interval. Higher is better. Returns of different environments cannot be compared.

<!-- leaderboard:begin -->
| Environment | random | tuned rule | twin MPC | PPO (model-free) | model-based RL |
|---|---|---|---|---|---|
| `battery-fastcharge-v0` | not run | not run | not run | not run | not run |
| `loon-balloon-v0` | not run | not run | not run | not run | not run |
| `rocket-landing-v0` | not run | not run | not run | not run | not run |
| `adaptive-optics-v0` | not run | not run | not run | not run | not run |
| `tokamak-shape-v0` | not run | not run | not run | not run | not run |
<!-- leaderboard:end -->

## Rules

1. **Scored on the plant only.** A method may use observations, rewards and `done` from the plant. `state`, `params` and
   `privileged()` of the plant are off limits. The twin may be used in any way, including its state and gradients.
2. **Every plant step counts**, including tuning, warm-up and checkpoint selection. Twin steps are reported separately.
3. **Tuning seeds and evaluation seeds are different.** Evaluation runs once.
4. **Learned methods use at least 5 training seeds.** The interval resamples training seeds and episodes.
5. The mean of the worst 5% of episodes and the constraint-violation rate are reported next to the return.
6. A method that loses to the rule or to twin MPC stays in the table.

## Submitting a result

Add one file `leaderboard/results/<env>__<method>.json` and run `python leaderboard/render.py`:

```json
{
  "env": "battery-fastcharge-v0",
  "method": "rule",
  "return_mean": 0.0,
  "return_ci95": [0.0, 0.0],
  "worst_5pct": 0.0,
  "violation_rate": 0.0,
  "plant_steps": 0,
  "train_seeds": 1,
  "eval_seeds": "first-last",
  "command": "the exact command",
  "version": "package version"
}
```

The numbers above are placeholders for the format. The table is always generated from the files; do not edit it by hand.

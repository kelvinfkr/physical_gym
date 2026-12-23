# Toy tank (`toy-tank-v1`, `toy-tank-twin-v1`)

*Hold the level of a tank with an outlet valve while the gauge is slow, late and noisy.*

This tutorial has no independent physics validation or leaderboard entry.

| | |
|---|---|
| Control interval, episode length | 60 s, 200 steps |
| Observation, action | 5 values, 1 continuous + 1 discrete |
| Differentiable | Continuous valve path. The measurement request is discrete. |

## Action

| Name | Range | Unit | Meaning |
|---|---|---|---|
| `valve` | 0 to 1 | 1 | outlet valve opening |
| `measure` | 0 or 1 | | 1 pays for a sample at the end of the step, even if already scheduled |

## Observation

| Name | Unit | Meaning |
|---|---|---|
| `level` | m | last reported gauge reading: sampled every 5 steps, reported 2 steps later, noise 0.03 m |
| `level_age` | s | time since that reading was taken |
| `level_valid` | | 0 until the first report |
| `valve_last` | 1 | last valve opening |
| `time` | 1 | fraction of the episode |

The first sample is taken at reset and arrives after step 2 with age 120 s. Requested samples have the same delay.
A scheduled and requested sample at the same time produce one reading. `pg.learn` fixes `measure=0`.
The `full` reference replaces sensor fields with `level`, `inflow`, `leak` and `time`.

The sensors hide the true level, inflow and leak. Parameter sampling and reset draw different quantities.

| Quantity | Range |
|---|---|
| Valve capacity and median inflow, when parameters are sampled | see [Plant and twin](#plant-and-twin) |
| Leak coefficient, at reset | uniform from 0 to its largest value, see [Plant and twin](#plant-and-twin) |
| Level at the start | 0.8 to 1.2 m, the same in the twin |
| Inflow at the start | lognormal about the episode median, with the same log spread in both roles |

`pg.evaluate` with no fixed parameters, plant training and `pg.make(..., randomize=True)` sample capacity and median inflow.
Plain `pg.make` keeps them at their midpoints. Reset always draws the initial state and leak. Twin-only training samples the twin's ranges.

## Reward

Minus the sum of

| Term | Meaning |
|---|---|
| `tracking` | ((level − 1 m) / 2 m)² per step; the true level at the end of the step, not the gauge reading |
| `spill` | 10 per metre by which the true level would pass the rim, at 2 m |
| `measurement` | 0.05 per request, even when the gauge was already scheduled to sample |
| `early_end` | 0.25 (the largest tracking cost) for every step left after an overflow, to charge for lost tracking time |

An overflow ends the episode and is reported in `info["violations"]`. With an unlucky inflow it cannot always be avoided.

## Physics

`area · d(level)/dt = inflow − flow(valve) · max_outflow − leak · √level`, with an area of 3 m². The logarithm of the inflow is a
stationary AR(1) process: standard deviation 0.5, factor 0.95 from one step to the next. The parameter `inflow_mean` sets the median.

## Plant and twin

| What differs | Plant | Twin |
|---|---|---|
| Valve characteristic (structural) | flow = max(opening, 1e-6)^1.6 | flow = opening |
| Median inflow, m³/s, when sampled | 0.0035 to 0.0055 | 0.0030 to 0.0050 |
| Valve capacity, m³/s, when sampled | 0.0085 to 0.0110 | 0.0090 to 0.0110 |
| Largest leak coefficient, m^2.5/s | 0.003 | 0.002 |
| Gauge noise, m | 0.03 | 0.02 |

These numbers are illustrative and have no external source.

## State reconstruction

`pg.make("toy-tank-v1", obs="belief")` adds the estimate of an ensemble Kalman filter with 128 copies of the twin, which uses the
gauge readings and the applied actions. Error and interval coverage on 512 plant episodes with random actions, and with the rule:

| Quantity | RMSE, random actions | Without the filter | Inside the 90 % interval | RMSE, rule | Without the filter | Inside the 90 % interval |
|---|---|---|---|---|---|---|
| Level, m | 0.081 | 0.140 (last reading) | 94 % | 0.137 | 0.178 (last reading) | 92 % |
| Inflow, m³/s | 0.0018 | 0.0023 (mean) | 93 % | 0.0021 | 0.0026 (mean) | 91 % |
| Leak coefficient, m^2.5/s | 0.0011 | 0.0009 (mean) | 45 % | 0.0010 | 0.0009 (mean) | 53 % |
| Valve capacity, m³/s | 0.00078 | 0.00074 (mean) | 88 % | 0.00077 | 0.00074 (mean) | 93 % |

The leak and valve capacity estimates have higher RMSE than the training means. The leak intervals cover fewer cases than expected.
The twin assumes a smaller maximum leak. Run this example for the random-action column. For the rule, replace `None` with `pg.baselines("toy-tank-v1")["rule"]` after importing `physical_gym as pg`.

```python
import jax, jax.numpy as jnp
from physical_gym import assim, core
from physical_gym.assim.toy_tank import tank_estimator, tank_truth

env = core.make("toy-tank-v1")
last = lambda o: jnp.stack([jnp.where(o["level_valid"] > 0.5, o["level"], jnp.nan), jnp.nan, jnp.nan, jnp.nan])
r = assim.evaluate_reconstruction(env, env.default_params(), tank_estimator(env), None, key=jax.random.PRNGKey(901), num_envs=512,
                                  num_steps=200, truth=tank_truth, hold=last, sample_params=env.sample_params, bootstrap=100)
print(r["table"])                       # None: random actions; a policy can stand there, e.g. the rule
```

## Baselines

The rule `pg.baselines("toy-tank-v1")["rule"]` is proportional control on the last reading, with bias 0.6 and gain 2. The two come from a grid of 35 settings on seed 1
(`scripts/tune_toy_rule.py`).

The [saved runs](toy_tank/readme_table.json) use version 0.3.0 and training seeds 10 to 14.
They use the README budgets and `pg.evaluate(..., seed=1000, episodes=256)`. Parentheses give the range across training runs.

| Policy | Model | Plant steps to learn | Return | Worst 5% | Episodes with overflow |
|---|---|---|---|---|---|
| random | no | 0 | −37.3 | −50.4 | 56% |
| tuned rule | no | tuned on the plant, up to 3.6 million | −7.6 | −48.4 | 17% |
| twin MPC | twin | 0 | −8.5 | −49.9 | 20% |
| PPO | no | 499,712 | −8.8 (−9.3 to −8.0) | −49.1 (−49.2 to −49.0) | 21% (18% to 24%) |
| SHAC | twin | **0** (999,424 in the twin) | −7.5 (−7.5 to −7.4) | −49.0 (−49.1 to −48.8) | 17% (16% to 18%) |

On these plant episodes the rule had higher mean return than twin MPC and PPO.
`python scripts/measure_readme_table.py` repeats the runs and **overwrites** `toy_tank/readme_table.json`.

The next table compares what the learner sees. [Controllers](toy_tank/baselines.json) and [learners](toy_tank/baselines_learners.json) were scored on the same 256 episodes, evaluation seed 99999,
with version 0.3.0, training seeds 10 to 14 and the last checkpoint. These are other episodes than in the table above.
The `full` rows use a special reference pair in [the script](../../scripts/measure_tank_table.py).

| Method | Plant steps | Return, mean over runs (range) | Episodes with overflow |
|---|---|---|---|
| valve held at 0.4, the best of four constants | 0 | −36.80 | 82 % |
| **rule**, bias 0.6, gain 2 | used for tuning only | −7.45 | 17 % |
| SHAC, `sensors` | 0 | −7.97 (−8.02 to −7.94) | 19 % (19 % to 20 %) |
| SHAC, last 4 readings | 0 | −8.04 (−8.27 to −7.70) | 18 % (18 % to 19 %) |
| SHAC, last 8 readings | 0 | −7.72 (−8.34 to −7.34) | 19 % (18 % to 21 %) |
| SHAC, `belief` | 0 | −8.07 (−8.29 to −7.86) | 21 % (20 % to 22 %) |
| PPO, `sensors` | 98,304 | −17.71 (−18.89 to −15.85) | 22 % (20 % to 25 %) |
| PPO, `sensors` | 999,424 | −8.85 (−9.00 to −8.57) | 18 % (17 % to 19 %) |
| PPO, last 8 readings | 999,424 | −9.23 (−9.50 to −8.93) | 22 % (21 % to 23 %) |
| PPO, `belief` | 999,424 | −7.92 (−8.43 to −7.53) | 20 % (18 % to 22 %) |
| *reference, not ranked: the same rule on the true level* | 0 | −4.04 | 11 % |
| *reference, not ranked: SHAC, `full`* | 0 | −2.69 (−2.73 to −2.67) | 9 % (9 % to 9 %) |
| *reference, not ranked: PPO, `full`* | 999,424 | −3.38 (−3.61 to −3.13) | 10 % (10 % to 11 %) |

PPO had higher mean return with `belief` than with `sensors`; SHAC did not. No learner that sees the readings or the estimates had a higher mean than the rule.
Overflows make the returns uneven: the 95% interval of the rule's mean over 256 episodes is about ±1.5 (−9.2 to −6.2 at seed 1000). Differences below 1 say little.
The `full` rows show the effect of giving the policy additional information. They are excluded from ranking.

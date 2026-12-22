# Toy tank (`toy-tank-v1`, `toy-tank-twin-v1`)

*Hold the level of a tank with an outlet valve while the gauge is slow, late and noisy.*

A tutorial environment. It runs in seconds on a laptop and exercises the whole interface. It is **not validated** against
anything and is not on the leaderboard.

| | |
|---|---|
| Control interval, episode length | 60 s, 200 steps |
| Observation, action | 5 values, 1 continuous + 1 discrete |
| Differentiable | yes |

## Action

| Name | Range | Unit | Meaning |
|---|---|---|---|
| `valve` | 0 to 1 | 1 | outlet valve opening |
| `measure` | 0 or 1 | | 1 pays for an extra gauge reading |

## Observation

| Name | Unit | Meaning |
|---|---|---|
| `level` | m | last reported gauge reading: sampled every 5 steps, reported 2 steps later, noise 0.03 m |
| `level_age` | s | time since that reading was taken |
| `level_valid` | | 0 until the first report |
| `valve_last` | 1 | last valve opening |
| `time` | 1 | fraction of the episode |

Hidden: the true level, the inflow (a random process), and what is drawn for each episode:

| Drawn at every reset | Range |
|---|---|
| Valve capacity, mean inflow | see [Plant and twin](#plant-and-twin) |
| Leak coefficient | uniform from 0 to its largest value, see [Plant and twin](#plant-and-twin) |
| Level at the start | 0.8 to 1.2 m, the same in the twin |
| Inflow at the start | from its stationary distribution, the same in the twin |

`pg.evaluate`, `pg.learn` and `pg.make(..., randomize=True)` draw valve capacity and mean inflow; plain `pg.make` keeps both at the middle of
their range. The other quantities are drawn in every case.

## Reward

Minus the sum of

| Term | Meaning |
|---|---|
| `tracking` | ((level − 1 m) / 2 m)² per step; the true level at the end of the step, not the gauge reading |
| `spill` | 10 per metre by which the true level would pass the rim, at 2 m |
| `measurement` | 0.05 per extra reading |
| `early_end` | 0.25 (the largest tracking cost) for every step left after an overflow, so ending early never pays |

An overflow ends the episode and is reported in `info["violations"]`. With an unlucky inflow it cannot always be avoided.

## Physics

`area · d(level)/dt = inflow − flow(valve) · max_outflow − leak · √level`, with an area of 3 m². The logarithm of the inflow is a
stationary AR(1) process: standard deviation 0.5, factor 0.95 from one step to the next. "Mean inflow" below is its median.

## Plant and twin

| What differs | Plant | Twin |
|---|---|---|
| Valve characteristic (structural) | flow = opening^1.6 | flow = opening |
| Mean inflow, m³/s, drawn per episode | 0.0035 to 0.0055 | 0.0030 to 0.0050 |
| Valve capacity, m³/s, drawn per episode | 0.0085 to 0.0110 | 0.0090 to 0.0110 |
| Largest leak coefficient, m^2.5/s | 0.003 | 0.002 |
| Gauge noise, m | 0.03 | 0.02 |

These numbers are illustrative and have no external source.

## State reconstruction

`pg.make("toy-tank-v1", obs="belief")` adds the estimate of an ensemble Kalman filter with 128 copies of the twin, which reads the gauge and
the valve position only. Error and interval coverage on 512 plant episodes with random actions, and with the rule:

| Quantity | RMSE, random actions | Without the filter | Inside the 90 % interval | RMSE, rule | Without the filter | Inside the 90 % interval |
|---|---|---|---|---|---|---|
| Level, m | 0.081 | 0.140 (last reading) | 94 % | 0.137 | 0.178 (last reading) | 92 % |
| Inflow, m³/s | 0.0018 | 0.0023 (mean) | 93 % | 0.0021 | 0.0026 (mean) | 91 % |
| Leak coefficient, m^2.5/s | 0.0011 | 0.0009 (mean) | 45 % | 0.0010 | 0.0009 (mean) | 53 % |
| Valve capacity, m³/s | 0.00078 | 0.00074 (mean) | 88 % | 0.00077 | 0.00074 (mean) | 93 % |

The two parameters are not found: the estimate is worse than their mean, and the interval of the leak is far too narrow, because the twin
believes in smaller leaks than the plant has. To repeat it:

```python
import jax, jax.numpy as jnp
from physical_gym import assim, core
from physical_gym.assim.toy_tank import tank_estimator, tank_truth

env = core.make("toy-tank-v1")
last = lambda o: jnp.stack([jnp.where(o["level_valid"] > 0.5, o["level"], jnp.nan), jnp.nan, jnp.nan, jnp.nan])
r = assim.evaluate_reconstruction(env, env.default_params(), tank_estimator(env), None, key=jax.random.PRNGKey(901), num_envs=512,
                                  num_steps=200, truth=tank_truth, hold=last, sample_params=env.sample_params, bootstrap=100)
print(r["table"])                       # `None` stands for random actions; pass a policy instead
```

## Baselines

The rule is proportional control on the last reading. Its two constants come from a grid search on seed 1
(`scripts/tune_toy_rule.py`); the examples score on seed 1000.

All methods on the same 256 plant episodes, five training runs per learner, last checkpoint. These are development runs of a tutorial task, not a leaderboard:

| Method | Plant steps | Return, mean over runs (range) | Episodes with overflow |
|---|---|---|---|
| valve held at 0.6, the best of four constants | 0 | −36.26 | 49 % |
| **proportional rule** on the gauge, best of 12 settings | used for tuning only | −7.27 | 14 % |
| SHAC, `sensors` | 0 | −7.08 (−7.16 to −7.02) | 16 % (16 % to 17 %) |
| SHAC, last 4 readings | 0 | −7.05 (−7.15 to −6.94) | 14 % (14 % to 15 %) |
| SHAC, last 8 readings | 0 | −6.97 (−7.20 to −6.70) | 16 % (15 % to 17 %) |
| SHAC, `belief` | 0 | −6.61 (−6.70 to −6.53) | 15 % (15 % to 16 %) |
| PPO, `sensors` | 100,000 | −17.69 (−21.57 to −15.78) | 21 % (18 % to 29 %) |
| PPO, `sensors` | 1,000,000 | −7.43 (−7.70 to −7.05) | 15 % (14 % to 17 %) |
| PPO, last 8 readings | 1,000,000 | −9.59 (−10.88 to −7.96) | 21 % (18 % to 25 %) |
| PPO, `belief` | 1,000,000 | −6.74 (−7.18 to −6.48) | 14 % (13 % to 15 %) |
| *reference, not ranked: rule on the true state* | 0 | −2.85 | 9 % |
| *reference, not ranked: SHAC, `full`* | 0 | −2.78 (−2.81 to −2.74) | 9 % (9 % to 9 %) |
| *reference, not ranked: PPO, `full`* | 1,000,000 | −3.45 (−3.52 to −3.30) | 9 % (9 % to 9 %) |

SHAC, trained in the twin without one step on the plant, ends level with the tuned rule. PPO needs a million plant steps to come close. Showing the learner earlier
readings changes little for SHAC and hurts PPO. The reconstructed state (`obs="belief"`) is worth 0.5 to 1 point. The distance to the policies that see the true state is what the
slow gauge and the unknown inflow cost.

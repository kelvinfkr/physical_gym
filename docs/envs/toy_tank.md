# Toy tank (`toy-tank-v0`, `toy-tank-twin-v0`)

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

Hidden: the true level, the inflow (a random process) and the leak of this tank (drawn at reset).

## Reward

Minus the sum of

| Term | Meaning |
|---|---|
| `tracking` | ((level − 1 m) / 2 m)² per step |
| `spill` | 10 per metre of overflow |
| `measurement` | 0.05 per extra reading |
| `early_end` | 0.25 (the largest tracking cost) for every step left after an overflow, so ending early never pays |

An overflow ends the episode and is reported in `info["violations"]`. With an unlucky inflow it cannot always be avoided.

## Physics

`area · d(level)/dt = inflow − flow(valve) · max_outflow − leak · √level`, with an area of 3 m². The logarithm of the inflow is a
stationary AR(1) process.

## Plant and twin

| What differs | Plant | Twin |
|---|---|---|
| Valve characteristic (structural) | flow = opening^1.6 | flow = opening |
| Mean inflow, m³/s, drawn per episode | 0.0035 to 0.0055 | 0.0030 to 0.0050 |
| Valve capacity, m³/s, drawn per episode | 0.0085 to 0.0110 | 0.0090 to 0.0110 |
| Largest leak coefficient, m^2.5/s | 0.003 | 0.002 |
| Gauge noise, m | 0.03 | 0.02 |

These numbers are illustrative and have no external source.

## Baselines

The rule is proportional control on the last reading. Its two constants come from a grid search on seed 1
(`scripts/tune_toy_rule.py`); the examples score on seed 1000.

# Battery fast charge (`battery-fastcharge-v1`, `battery-fastcharge-twin-v1`)

Charge a simulated 1.1 Ah LFP/graphite 18650 cell from empty to 80% while limiting lithium plating.
The policy reads current, terminal voltage, surface temperature, delivered charge and time.
The graphite surface potential is hidden. The plant was compared with an independent simulator and cell measurements.

```python
import physical_gym as pg

name = "battery-fastcharge-v1"
policy = pg.baselines(name)["rule_over_cap"]
score = pg.evaluate(name, policy, episodes=1024)
print(-score["return_mean"], score["violation_rate"]["plating_margin"])
```

The first value is mean cost J, the second the fraction of episodes with a negative plating margin. `pg.evaluate` returns `-J`: higher is better, and lower J is better.
`pg.compare` subtracts `rule`, a taper with three tuned numbers. `rule_over_cap`, a profile with 23 knots optimised in the plant, is harder to beat: `against="rule_over_cap"`.
Use `pg.make(name, obs="sensors")` for the public interface. For the [core methods](../api.md#writing-an-environment) below use `env = pg.core.make(name, obs_level="sensors")`.
This release supports battery version 1. See [Changes](#changes).

**Read this before you use a score**

- **Do not take the charging times for those of a real cell.** The reaction rate of graphite decides how fast the cell can be charged, and the measured voltages cannot rule
  out twice the rate used here. At twice the rate the best profile takes 7.2 instead of 11.1 minutes (J = 12.3 instead of 21.2). Compare policies with each other, on this version only.
- The rates of lithium plating and SEI growth are **not literature values**. They were set so that the model loses what the cells of one dataset lost, about 0.03 mAh per
  charge; published constants would give about 46 mAh, a thousand times more. The absolute loss of lithium holds for this dataset only.
- These two rates decide the level of the score, not how to charge: with a plating rate three times higher or lower the best profile scores 28.3 or 18.8 instead
  of 21.2, and is the same profile within 0.1 C.
  See [Fitted parameters](#fitted-parameters-against-published-values).
- The model ranks charging protocols by ageing in the wrong order.

**Known limitations**

- **The filter knows the true heat capacity of the cell**: plant, twin and filter share one value. With 25 % less in the filter, still inside published values, the
  error of the reconstructed plating margin near the limit rises from 1.4 to 4.4 mV, its 90 % interval holds the truth in 26 % of the cases instead of 96 %, and the
  readings alone give little warning of this error.
  See [State reconstruction](#state-reconstruction).
- **The filter's intervals for the activation energy of diffusion, the contact resistance, the surface thermal resistance and the ambient temperature are too narrow**
  (58 to 78 % instead of 90 %). Do not use them.
- **The reaction rate of graphite is that of an LG M50 cell** (Chen et al. 2020), the lowest published value, not one measured on this cell. The voltage data exclude
  values from five times higher, but not twice. This rate decides how fast the cell can be charged.

## As a training environment

| | |
|---|---|
| Decision interval | 4 s |
| Episode | ends when 0.88 Ah (80 % of nominal) is in the cell, or after 330 steps (22 min). Typical length 90-200 steps |
| Action | `Box(-1, 1, (1,))`. Requested current is `4.4 * (action[0] + 1)` A, up to 8 C or 8.8 A. The simulator limits current against 3.6 V before adding sensor noise. |
| Observation, `obs_level="sensors"` | `current_A` (applied, last step), `voltage_V` (sd 2 mV, at the start of the step under the applied current), `surface_temp_C` (sd 0.2 K) and `charge_Ah` at its end, `time` (step / 330) |
| Other levels | `"sensors_ideal"` removes measurement noise. `"full"` also adds selected hidden quantities and cell parameters for reference. Use `pg.make(name, obs="belief")` for readings plus estimates. |
| Reward | minus the cost of the step, below. The return of an episode is `-J` |
| Termination | Reaching the target or missing the deadline terminates the task. `truncated` stays false. Do not bootstrap at the deadline. A missed charge costs 30. |
| Violations | `info["violations"]`: `plating_margin` (graphite potential at the separator below 0 V), `overtemperature` (surface above 40 degC), `not_charged` |
| Privileged | `info["diagnostics"]`, `env.privileged(...)`, the state and the parameters. For scoring only; a policy must not read them |
| Randomness | By default each reset draws a new cell. `env.sample_params(key)` pins one cell, `env.nominal_params()` the centre of the distribution |
| Differentiable | yes, see [Differentiability](#differentiability) |
| Discount | the task is undiscounted. Learners that need a discount: `env.gamma` = 0.999, alternative `env.gamma_alternative` = 0.997. See [Discount](#discount) |

With the default 32-bit charge counter, rounding near the target can change the end step. In [30,720 replays](battery_fastcharge/env_float64_charge.json)
no charge was incorrectly penalised at the deadline. Some earlier end decisions differed.
The simulator checks the margin and temperature at the start of each step under the applied current.
The `full` observation reports the margin at the new state under the last current.

    J = minutes + 0.313 x (lithium lost to SEI growth and plating, uAh) + 5 x (minutes with the plating margin below 0 V
        + minutes above 40 degC) + 30 if not charged in 22 min

The [lithium weight](../../physical_gym/envs/battery_fastcharge/data/control_config.json) is `0.3131632756658327` before dtype conversion.
It gives lithium loss and time equal weight for the dataset's 4.8C protocol on the nominal cell.

The physics uses 32 bit by default and can use 64 bit with JAX x64 enabled. Observations, costs and returned diagnostic values use float32 in either mode.

### Discount

The return of an episode is undiscounted. The penalty of 30 for a missed deadline is due after 330 steps, so a learner's discount decides whether it
is seen at all. Mean discounted return over 1024 development cells (`battery_fastcharge/env_discount.json`):

| Discount | never charge | tuned taper | best single profile |
|---|---|---|---|
| 0.99 | -7.5 | -9.7 | -9.7 |
| 0.995 | -16.6 | -14.2 | -13.9 |
| 0.997 | -25.1 | -16.8 | -16.3 |
| 0.999 | -40.3 | -20.0 | -19.3 |
| 1 | -52.0 | -22.0 | -21.0 |

At 0.99, never charging scores highest among these three policies. The order changes at 0.995.
The environment recommends 0.999 or 0.997.

### Differentiability

Differentiate a scalar return through the continuous actions. Plating, overheating and deadline indicators give no useful gradient.
When a charge misses the deadline, increasing current can raise lithium cost without reducing the fixed penalty.

`pg.core.make("battery-fastcharge-twin-v1", smooth=True)` uses sigmoids for plating and temperature (4 mV and 0.3 K).
A sigmoid with width 4 mAh reduces time and plating costs near the target. A missed deadline costs `30 * (0.88 - charge_Ah) / 0.88`.
The [gradient check](battery_fastcharge/env_smooth_gradient.json) uses a nominal twin cell at constant current for 330 steps in 64 bit.

| Current | scoring costs: d(cost)/d(action) | smooth: automatic differentiation | smooth: central difference |
|---|---|---|---|
| 0.5 A | +4.75 | -50.25 | -50.25 |
| 1.0 A | +15.75 | -39.25 | -39.25 |
| 2.0 A | +26.18 | -28.78 | -28.77 |

For comparable scores, pass the plant ID and default costs to `pg.evaluate`. It can also score a twin or a custom environment.
Passing a smoothed environment keeps its changed costs.

The training twin uses the scoring costs by default. The SHAC runner explicitly enables smoothing.
Custom learners must request it themselves. The two MPC baselines use their own [planning cost](../../physical_gym/envs/battery_fastcharge/planner.py).
Earlier development runs used smoothed costs for all twin training.

### Training potential

The deadline penalty arrives only after 330 steps. To shape the training reward, use `env.training_potential(state, params=None)` or
`env.training_potential_obs(obs, params=None)`. Both use the charge counter and can return a negative value at a missed deadline.
With `obs="belief"` use `training_potential_obs`.

    Phi = -fail_cost * clip((0.88 - charge_Ah) / 0.88, 0, 1)

`fail_cost` defaults to 30. `env.training_shaping(phi, phi_next, done, gamma)` returns `gamma * phi_next - phi`, using zero for `phi_next` on `done`.
The discounted sum is `-Phi(start)`, so shaping preserves the optimal policy (Ng, Harada, Russell, ICML 1999).
Scores, violations and the SAC example below use no shaping.

### Confirmation: does the MPC beat the best single profile?

On 1024 held-out synthetic cells, `twin_mpc_cautious` cost 0.90 less than `rule_over_cap` (95% interval 0.75 to 1.05).
The fraction of charges with a negative plating margin fell from 4.2% to 1.7%.
The cautious controller met both criteria for all tested priors. The wrong temperature law was tested only with `twin_mpc`.

`twin_mpc` scores better still, but it is **not robust**. It plates in 2.7 % of the charges with the default prior, in 4.6 to 4.9 % with two of the other diffusion priors, in 5.6 % when the
prior of the core-surface resistance is centred on 5.4 K/W, and in **14.9 %** when the filter has the wrong temperature law.

| Policy | J | minus `rule_over_cap`, cell by cell (95 % interval) | minutes | charges with plating |
|---|---|---|---|---|
| `rule_over_cap` ‡ | 21.54 |  | 11.1 | 4.2 % |
| `rule` | 24.81 | +3.27 (+3.12 to +3.42) | 13.2 | 33.4 % |
| `rule_taper_over_cap` ‡ | 22.44 | +0.90 (+0.80 to +0.99) | 11.9 | 6.7 % |
| **`twin_mpc_cautious`** ‡ | 20.64 | -0.90 (-1.05 to -0.75) | 10.7 | 1.7 % |
| `twin_mpc` ‡ | 20.39 | -1.15 (-1.30 to -1.00) | 10.5 | 2.7 % |
| `oracle` | 19.93 | -1.61 (-1.77 to -1.46) | 10.1 | 0.0 % |

The same cells with another prior in the filter, planner settings unchanged:

| Prior of the filter | cautious: J | cautious: plating | `twin_mpc`: J | `twin_mpc`: plating |
|---|---|---|---|---|
| default | 20.64 | 1.7 % | 20.39 | 2.7 % |
| graphite diffusivity, log sd 0.35 | 20.67 | 2.6 % | 20.43 | 4.6 % |
| graphite diffusivity, log sd 1.4 | 20.61 | 1.3 % | 20.40 | 3.6 % |
| activation energy 20 +- 10 kJ/mol | 20.61 | 0.8 % | 20.37 | 2.1 % |
| activation energy 40 +- 17 kJ/mol | 20.60 | 0.4 % | 20.35 | 1.9 % |
| activation energy 20 +- 34 kJ/mol | 20.69 | 2.1 % | 20.47 | 4.9 % |
| core-surface resistance around 1.7 K/W | 20.69 | 1.3 % | 20.45 | 2.9 % |
| core-surface resistance around 5.4 K/W | 20.53 | 1.5 % | 20.33 | 5.6 % |
| wrong temperature law: only the graphite diffusivity depends on temperature | not run | not run | 20.85 | **14.9 %** |

Amendments 4 and 5 of the [plan](battery_fastcharge/env_v1_confirmation_plan.json) compare `twin_mpc_cautious` with `rule_over_cap` (originally called `rule`).
The criteria are lower cost and no increase in plating share. [Final filter tuning](../../physical_gym/envs/battery_fastcharge/data/env_error_levels.json) used 45,824 plant steps.
The two shifted starting profiles in `thermal_priors_reported` are absent from this release.
The [run](battery_fastcharge/env_v1_confirmation.json) used key 710003 and compared any violation.
Only the plating flag was set in these runs. Official evaluation uses other cells.

### Baselines

| Policy | J, mean (standard error) | worst 5 % | minutes | charges with plating | plant steps to make it |
|---|---|---|---|---|---|
| `random` | 41.05 (0.11) | 50.1 | 12.1 | 100.0 % | 0 |
| `rule_8C`: constant 8 C | 37.56 (0.12) | 47.4 | 6.3 | 100.0 % | 0 |
| `rule_dataset`: 5.6C to 36 %, then 4.3C | 32.64 (0.12) | 41.7 | 10.0 | 100.0 % | 46,760 § |
| `rule`: constant current, then a linear taper | 24.56 (0.11) | 33.8 | 13.2 | 30.6 % | 1.5 M |
| `twin_mpc_script`: MPC of version 0 | 24.47 (0.10) | 32.6 | 13.4 | 46.9 % | 46,760 § |
| `rule_taper_over_cap` ‡: taper with 6 knots | 22.16 (0.10) | 31.5 | 11.9 | 6.2 % | 180.0 M |
| **`rule_over_cap`** ‡: best single profile, 23 knots | 21.17 (0.11) | 30.3 | 11.1 | 2.8 % | 192.3 M |
| **`twin_mpc_cautious`** ‡ | 20.49 (0.09) | 27.9 | 10.7 | 1.2 % | 204,186 |
| `twin_mpc` ‡ | 20.25 (0.09) | 27.6 | 10.5 | 2.9 % | 45,824 |
| `oracle` (needs `obs_level="full"`) | 19.77 (0.09) | 27.2 | 10.1 | 0.0 % | 192.3 M |

All policies on the same 1024 development cells, each charged once, same ambient and noise (key 710002; `battery_fastcharge/env_baselines_dev.json`). Lower is better. Settings were chosen on tuning cells (key 710001), with one exception: the search for `rule_taper_over_cap` ran three times, and the best of the three was picked with key 710002.
Picked with a fresh key, 710004, it is the same one, on the plant and on the twin. These cells were also looked at during development, so this is **not a benchmark score**. No charge missed the deadline.

- ‡ More than 36 settings were tried to make it, the budget of a learner on this benchmark. For the two rules this search ran on the plant, for the two MPCs on the twin: they start from
  the twin's best single profile, found with 7,680 candidates and 600 gradient steps, before the 38 settings of the planner. That profile was afterwards run on the development cells
  as a check; this chose nothing and is not in the last column.
- The confirmation compares MPC with `rule_over_cap`. Its profile was optimised through the plant simulator.
  The same search on the twin gives J = 22.18.
- Among the sensor-only controllers in this development table, `twin_mpc` has the lowest mean cost.
  Compare plating rates separately. See the [ranking rules](../../leaderboard/README.md#rules).
- `rule`: three numbers, the best of 36 settings tried on 256 charges each. Its form and the range of the grid were set by hand after the two rules over the cap had been tuned on the plant.
- § Chosen for version 0 on 12 synthetic cells of its plant: 19 rules and 4 settings of the MPC, one search for both rows.
- `twin_mpc`: the filter below, then gradient descent on a 23-knot current profile through the twin, planned again every 12 s. The settings are the best of 38 tried **on the
  twin**, among those that plate in no larger share of the charges than the twin's best single profile. The choice used no
  result from the plant, and the 45,824 steps are the readings that set the filter's error levels. But the planner and the range of its settings were developed with trials on
  the plant of version 0, on the tuning cells: at least 62 settings, about 2.35 M steps (from rounded averages), and their checks. These are not in the last column.
  The [plan](battery_fastcharge/env_v1_confirmation_plan.json) of the confirmation says 30 settings, which is too low.
  The 38 settings took about 1.64 M steps of the twin (added up from rounded averages, error at most 0.05 %), plus about 0.32 M for seven repeated runs of the reference profile that this
  number leaves out.
- `twin_mpc_cautious`: the same 38 settings, but no more than a third of that share is allowed. It was **added after** we saw an earlier version of `twin_mpc` plate in more charges than the
  best single profile on these cells; the plant steps of that run are counted. It costs 0.24 more than `twin_mpc` and plates in fewer than half as many charges.
- `oracle` knows every parameter and the state of the cell, not the future drift of the ambient temperature. It is an optimised profile per cell, not a strict bound.
  Its search for each cell starts from `rule_over_cap`, so the steps of that profile are counted.
- In the historical v0 runs the MPC beat constant-current and two-step protocols, J 25.7 against 32.7, but a tuned taper beat that MPC on 39 of 40 cells (23.6;
  `battery_fastcharge/env_port_check.json`).

### Train PPO

```bash
python -m physical_gym.train.ppo --env battery-fastcharge-v1 --num-envs 2048 --num-steps 64 --total-timesteps 20000000 \
  --num-minibatches 8 --hidden-dim 128 --lr 1e-3 --gamma 1.0 --ent-coef 0.001 --seed 0 \
  --eval-steps 330 --eval-num-envs 1024 --eval-fixed-cohort --out-dir runs/battery_ppo
```

The [saved development run](battery_fastcharge/env_ppo_smoke.json) used `--gamma 1.0` and one seed. Scoring with the mean action gave J = 22.4.
An earlier run on v0 with a discount of 0.995 learned to leave the cell uncharged.

**Does the reconstructed plating margin help a learner?** It helped PPO and hurt SAC. Added to the readings: tanh of its mean and of its standard deviation, both over 0.010 V
(`belief_bounded` in `physical_gym.assim`). Ten seeds each, 256 development cells, rule registered before the runs, learners as they were before the corrections of 0.3.0 (`battery_fastcharge/env_margin_as_input.json`):

| Learner | readings | with the margin | difference (95 % interval) | with two meaningless inputs instead |
|---|---|---|---|---|
| PPO, 2,000,000 steps | -21.51 | -20.67 | +0.84 (0.10 to 1.58) | -0.37 (-1.11 to 0.37) |
| SAC, 1,000,000 steps | -21.41 | -22.20 | -0.79 (-1.49 to -0.10) | -0.61 (-1.18 to -0.05) |

The extra control inputs also lowered SAC's mean return. One weak seed of PPO without the margin (−24.3) accounts for part of its gain; without that seed the gain is about 0.53.
These runs use a different set of development cells. The margin is optional.

### A first training run

```python
import physical_gym as pg

policy, log = pg.learn("battery-fastcharge-v1", "sac", steps=100_000)          # about 10 minutes on a CPU
for name, p in {"SAC": policy, "rule": pg.baselines("battery-fastcharge-v1")["rule"]}.items():
    s = pg.evaluate("battery-fastcharge-v1", p, episodes=1024)
    print(name, s["return_mean"], s["violation_rate"]["plating_margin"])
```

The example prints return (`-J`). SAC uses `log["gamma"]` = 0.999 here. The 100,000 plant steps include 1,000 random steps. The log omits the warm-up count.

One run with seed 0 gave J = 22.46 with plating in 1.3 % of the charges; `rule` gave 24.45 and 34 % on the same 1,024 cells. One training seed only, untuned settings, not a benchmark score.

### Throughput

Million environment steps per second, random actions, stretches of 1,000 steps in which finished episodes restart by themselves, JAX 0.12.2, nothing else
running on the card. Every step's observation, reward and end flags are used. Median of five calls of at least one second.

| card | observation | 256 cells | 1,024 | 4,096 | 16,384 | 65,536 |
|---|---|---:|---:|---:|---:|---:|
| L40S | readings | 3.2 | 11.4 | 35.5 | 176.3 | 384.3 |
| L40S | with the filter | 1.2 | 2.7 | 2.3 | 1.6 | not measured |
| RTX 4090 | readings | 3.6 | 12.1 | 39.4 | 192.3 | 359.3 |
| RTX 4090 | with the filter | 1.3 | 2.4 | 2.0 | 1.6 | not measured |
| H100 | readings | 2.8 | 9.1 | 31.4 | 167.3 | 306.6 |
| H100 | with the filter | 1.0 | 1.9 | 2.4 | 2.7 | not measured |

The five calls agree within 1 %. Compiling takes 5–8 s for the readings and 8–18 s with the filter. With the filter, use about 1,024 cells on an L40S or
RTX 4090: larger batches are slower there. The H100 is clearly ahead only with the filter and 16,384 cells. The filter costs a factor of 4–5 at 1,024 cells and 60–120 at 16,384.
`python scripts/measure_speed.py --env battery-fastcharge-v1 --obs sensors --num-envs 256 1024 4096 16384 65536` repeats the rows with readings. Numbers: [env_speed.json](battery_fastcharge/env_speed.json).

### State reconstruction

```python
from physical_gym import assim, core
env = assim.make("battery-fastcharge-v1", obs="belief")      # readings plus mean and standard deviation of the hidden quantities
est = core.make("battery-fastcharge-v1").estimator()           # the same filter for your own planner
```

The square-root filter uses 64 members. It uses surface temperature every 4 s.
It corrects from voltage only when the reading is strictly between 2.7 and 3.58 V. Voltage also enters the heat calculation.

The state fields report surface and core temperatures, plating margin, mean and surface graphite filling and mean LFP filling.
The five parameter fields report contact resistance, ambient temperature, surface thermal resistance and both active fractions.
Graphite diffusivity, diffusion activation energy and core-surface resistance are estimated by the filter. They are absent from `belief_param_mean`.
Inspect `est.fields` for names and order.

Errors on fresh cells of the plant charged with `rule_over_cap`: one independent check, run once on 512 cells with key 860001.
All steps of the charge, except the second row. Coverage is the share of steps in which the 90 % interval contains the truth:

| Quantity | RMSE | coverage |
|---|---|---|
| Largest current without plating | 0.11 A | 97 % |
| Plating margin, where the true margin is within 20 mV of the limit | 1.4 mV | 96 % |
| Core temperature | 0.38 K | 95 % |
| Core-surface resistance, logarithm | 0.154 | 94 % |
| Graphite diffusivity, logarithm | 0.163 | 81 % |
| **Not reliable:** ambient temperature | 1.00 K, more than its own spread of 0.78 K | 78 % |
| **Not reliable:** surface thermal resistance | 0.82 K/W | 78 % |
| **Not reliable:** activation energy of diffusion | 11.3 kJ/mol, of which -8.3 is bias | 65 % |
| **Not reliable:** contact resistance | 0.85 mohm | 58 % |

The intervals of the last four are too narrow, and the ambient temperature is in effect not estimated. Use the states and the margin; do not read the
parameters as an identification of the cell.

**Error levels.** `sig_v` = 3 mV, `sig_T` = 0.2 K, ambient drift `q_amb` = 0.05. They come from the readings alone
(`physical_gym/envs/battery_fastcharge/data/env_error_levels.json`), in a run that hides everything else of the plant: every 40 s the ensemble runs
40 s ahead without corrections, and the levels that make the following readings most likely are taken. In the run that set them the measured voltage still entered the heat source of
that forecast; without it the same levels are chosen (`battery_fastcharge/env_error_levels_open_loop.json`). The instruments
have 2 mV and 0.2 K; the remaining 2.2 mV (root of the difference of squares) stand for the error of the model. On the twin 2 mV is about as likely as 3 mV (difference
0.0016 per reading). Version 0 used 60 mV, tuned on real cells, where
the error of the model is far larger. Neither setting has been validated for control of a real charger.

**Priors.**

- Activation energy of diffusion: log-normal, always positive, mean 20 and standard deviation 17 kJ/mol,
  from the five different graphite values in the parameter sets of PyBaMM 25.1.1 (30.3, 42.8, 17.4, 5 and 4 kJ/mol; we read the parameter
  files, not the papers they cite). Graphite diffusivity: a factor of two (log sd 0.69) around the fit. That width is a choice: we found no
  published cell-to-cell figure.
- Use `physical_gym.envs.battery_fastcharge.env.estimator_prior` to build a prior with selected overrides.
  Pass it to `pg.core.make(name).estimator(prior=..., sig_v=..., sig_T=...)`. The arrays may be traced.
- Excess of the start temperature over the ambient: 2 +- 2 K, chosen by hand, from a rested cell to one just used.
- Core-surface resistance has centre 3.06 K/W and log standard deviation 0.35 (central 90% from 1.7 to 5.4 K/W).
  The plant and filter share the same centre in log space. The sensitivity study moved the filter centre.
  Each run used 512 cells, plant key 862001 and twin key 862002. The table uses steps within 20 mV of the plating limit. Brackets show coverage.

  | Centre of the prior | plant: margin | plant: core temperature | twin: margin | twin: core temperature |
  |---|---|---|---|---|
  | 3.06 K/W (default) | 1.4 mV (96 %) | 0.39 K (95 %) | 1.6 mV (92 %) | 0.52 K (86 %) |
  | 1.94 | 1.4 mV (95 %) | 0.39 K (94 %) | 1.7 mV (88 %) | 0.67 K (73 %) |
  | 5.1 | 1.6 mV (93 %) | 0.60 K (78 %) | 1.8 mV (87 %) | 0.66 K (76 %) |
  | 1.0 (outside published values) | 1.5 mV (90 %) | 0.68 K (69 %) | 2.1 mV (73 %) | 1.14 K (33 %) |
  | resistance not estimated | 1.4 mV (75 %) | 0.42 K (22 %) | 2.4 mV (51 %) | 1.04 K (12 %) |

  Between 1.94 and 5.1 K/W the error of the margin changes by no more than 0.2 mV and its coverage stays at 87 % or more. The interval of the core
  temperature depends on the centre: when the centre is off it is too narrow, down to 78 % on the plant and 73 % on the twin.
  Log standard deviations are 0.15 for the plant and 0.35 for the twin. The plant spread is an assumption.
- **Heat capacity: not estimated, and the filter is given the true value.** This test varied only the filter heat capacity. It used the same keys, cells and steps.

  | Heat capacity in the filter, core + surface | plant: margin | plant: core temperature | twin: margin | twin: core temperature |
  |---|---|---|---|---|
  | 46.4 + 15.6 J/K (true) | 1.4 mV (96 %) | 0.39 K (95 %) | 1.6 mV (92 %) | 0.52 K (86 %) |
  | total 25 % lower, 46.5 J/K (inside published values) | 4.4 mV (26 %) | 2.33 K (2 %) | 4.0 mV (38 %) | 1.97 K (8 %) |
  | total 25 % higher, 77.5 J/K (outside published values) | 1.9 mV (63 %) | 1.00 K (13 %) | 2.4 mV (57 %) | 1.27 K (18 %) |
  | same total, surface 4.2 J/K | 2.1 mV (77 %) | 0.62 K (75 %) | 1.9 mV (85 %) | 0.68 K (74 %) |
  | same total, split in half | 1.7 mV (79 %) | 0.71 K (75 %) | 2.1 mV (72 %) | 0.77 K (67 %) |

  The normalised innovations stay between 0.47 and 0.50 in every row. This diagnostic showed little sensitivity to heat capacity.
- Contact resistance, LFP reaction rate, surface thermal resistance: the widths were chosen for the twin by hand, and the plant was later given
  the same widths. Here the prior is as wide as the truth, which no user of a real cell can count on.
- Prior widths of the remaining parameters and the 64 members: chosen by hand.

The cells drawn by the twin environment start 2 +- 2 K above ambient, the plant's 3.0 +- 0.5 K.

## Physics validation card

Validation level: **V2** (agrees with an independent program), plus comparison with measured voltage and temperature of real cells.
Hidden states and lifetime of a real cell are not validated. **The cell being controlled is synthetic**: a model cell with shifted,
scattered and additional physics.

| Checked against | Result | Source |
|---|---|---|
| PyBaMM single-particle model with electrolyte, same parameters, isothermal, 1C and 4C charge and discharge | mid-range voltage RMSE 0.14-0.63 mV (tolerance 5 mV), 4 of 4 pass | `battery_fastcharge/v2_pybamm.json` |
| PyBaMM Doyle-Fuller-Newman model (more detailed), for information | 0.18-1.34 mV | `battery_fastcharge/v2_pybamm.json` |
| Lithium, salt and heat balances | closed to 1e-9 Ah, 1e-10, 1e-6 (relative) | `tests/test_battery_physics.py` |
| Measured terminal voltage on 29 held-out cells of the same batch | RMSE 42 mV between 2.7 and 3.58 V and 71 mV over all steps | [Version 1 calibration](battery_fastcharge/env_calibration.json) |
| Measured surface temperature, 44 cells of a later batch, never shown to the filter | RMSE 1.14 K against 1.45 K for the best data-driven baseline (paired difference 0.32 K, 95 % interval 0.24-0.40); 90 % interval covers 92 % | `battery_fastcharge/twin_eval.json` |
| Environment against the original simulation script, step by step, 64 bit | relative state error below 3e-6 (the environment leaves out the pore volume taken by the film of one charge) | `battery_fastcharge/env_port_check.json` |
| Ported rules and MPC against the original scripts, 40 cells | same cost per cell to 4e-5 (rules) and 1.1e-3 (MPC; mean 25.698 in both) | `battery_fastcharge/env_port_check.json` |
| Whole-charge gradients, 64 charges per role | median relative error, 32 against 64 bit: plant 2.1e-4, twin 1.3e-4; 64 bit against central differences: 1.6e-4 for both; all finite | [Precision checks](battery_fastcharge/env_float32.json) |
| Plating margin against a Doyle-Fuller-Newman (DFN) model with the roll in 6 rings, same parameters and current, 8 cells of the plant | **3.7 mV higher near zero** (3.4 to 4.4), see below | `battery_fastcharge/env_dfn_margin.json` |
| Action gradient through 60 steps against central differences, 64 bit | The ratio of maximum absolute error to maximum gradient magnitude was about 6e-9 for the state functional. The smooth cost has a separate result. | [Port check](battery_fastcharge/env_port_check.json) |

The `pg_adapter.py` locations in the precision checks refer to an earlier adapter. The current transition is in [env.py](../../physical_gym/envs/battery_fastcharge/env.py).

What fails or is missing:

- **The plating margin is 3.7 mV more optimistic than in a DFN model.** Eight cells drawn from the plant's distribution were charged with the best single profile in both models. Whenever
  the outermost of the DFN's 6 rings was within 10 mV of zero, the margin here was 3.7 mV higher on average (3.4 to 4.4 from cell to cell). At 4.8 C it was 3.5 mV, at 5.6 C then 4.3 C 3.7 mV; with 12 rings
  0.2 mV more. It can change a verdict: with the best single profile one of the eight cells stays below zero for 192 s in the DFN and never does so here. About half of the difference
  comes from the temperature: this model has one for the whole roll, and the outermost ring is colder.
  Both roles share the simplification. The plating fractions apply only to this model.
  The DFN solver agreed with PyBaMM in 28 of 31 cases in the first set and 31 of 31 in the next.
  In 8 isothermal fast charges with the fitted values, the lowest margins differed by less than 0.06 mV.
  The rings lack an independent check. No real-cell margin was measured.
- **The ageing model ranks charging protocols wrongly.** It reproduces average capacity fade, but its loss rate correlates with measured
  cycle life with the wrong sign (it should be negative). Rank correlation: +0.55 in the 20 cells of the fit, +0.64 in 26 other cells of that batch, +0.14 in the tuning batch
  (`battery_fastcharge/env_calibration.json`), +0.15 in the 44 cells of the evaluation batch, there with the parameters of version 0 (`battery_fastcharge/ageing_eval.json`). `lithium_loss` is a quantity inside the
  model, not measured cell life.
- The filter's intervals for contact resistance, activation energy, surface resistance and ambient temperature are too narrow
  ([State reconstruction](#state-reconstruction)). The filter of version 0 was also overconfident about the plating margin: 65 % instead of 90 %, RMSE 17 mV.
- No measurement of plating, core temperature or concentrations exists in the dataset.
- The filter has no skill on the measured pulse resistance (2.44 mohm against 1.58 mohm for the calibration mean).
- Not modelled: reaction distribution through the electrode, two-phase LFP behaviour, lithium stripping, entropic heat, temperature gradients
  inside the cell beyond a core and a surface node. The activation energy of diffusion in the plant is an assumption.

### Fitted parameters against published values

The graphite potential also comes from another cell (Chen2020). The [cell parameters](../../physical_gym/envs/battery_fastcharge/data/params_env.json)
were fitted to terminal voltage and surface temperature in cycle 10 of 16 calibration cells. The side reactions were fitted to the measured capacity fade
of 20 cells (`battery_fastcharge/env_calibration.json`). Ranges are those of the parameter sets shipped with
PyBaMM 25.1.1 at 25 degC. We read the parameter files, not the papers they cite, except Drake et al. 2014 and Lin et al. 2014, whose table 1 we read.
"Held": not fitted, because the data cannot determine it. The two rates in bold are far outside
the range.

| Quantity | Value here | Published | |
|---|---|---|---|
| Core-surface resistance | 3.06 K/W, held | 3.06 from 0.20 W/m/K measured on an 18650 LiFePO4 cell (Drake et al.) | see below |
| Heat capacity, total | 62.0 J/K | 33-67 J/K for 39 g (Drake et al., Lin et al.) | inside, limited to the range. The split, 46.4 core / 15.6 surface, is **weakly determined**; Lin et al. give the surface 4.5 of 67 J/K in a 26650 cell. Device, twin and filter share these values |
| Heat transfer from the surface | 46 W/m2/K over the whole surface | 5-35 | **above**: fitted; reason unknown. A fan in the test chamber would explain it; we found no air speed for this dataset |
| Graphite diffusivity over radius squared | 4.6e-3 1/s | 1.2e-4 (Prada2013) to 0.35 (NCA_Kim2011) | inside. Only this ratio is determined. The diffusivity alone, 1.15e-13 m2/s with a radius of 5 um, is above the 9e-14 of the sets at half filling |
| Electrolyte diffusivity | 2.0e-10 m2/s, held | 1.3e-10 to 7.5e-10 | inside, value of the Prada2013 set. A free fit wants 6.9e-10 to 1.0e-9 |
| Exchange current of graphite, half filled | 0.31 A/m2, held | 0.31 (Chen2020, an LG M50 cell) to 34 | **at the lower edge**. The Prada2013 set, our start, borrows this function from Chen2020: it is **not a value for this cell**. The reason to keep it is the data: a free fit gives 0.29, and values from five times higher are worse in every check cell |
| Exchange current of LFP, half filled | 1.5 A/m2 | 0.22 (function of Kashkooli 2017 in the Prada2013 set, the only one for LFP) to 4.2 (other cathodes) | inside |
| Graphite capacity | 1.297 Ah | | at the lower bound of the fit, which was set by hand so that a full charge fits |
| Active fractions, graphite / LFP | 0.536 / 0.376 | 0.58 / 0.374 (Prada2013) | close |
| Contact resistance | 9.2 mohm | none found for this cell | free fit |
| **SEI growth rate** | 2.1e-16 m/s | 1e-12 m/s | **4,700 times lower** |
| Solvent diffusivity in the SEI | 1.9e-19 m2/s | 2e-18 m2/s | **11 times lower** |
| **Plating rate** | exchange current 5.8e-5 A/m2 | 0.12 A/m2 (rate constant 1e-9 m/s; the other set has 1e-10) | **2,000 times lower** (200 times against the lowest set) |

Only the product of an exchange current and the active surface can be determined, so published values compare only at the same particle radius (5 um here).
Galuppini et al. 2023 (J. Power Sources 573, 233009) report a different particle radius and film model.
The exchange currents cannot be compared directly. This comparison rests on one reading of the paper.

**Why the side reactions are so slow.** With the published constants one charge of this model loses about 46 mAh of lithium. The cells lost about 0.03 mAh
per cycle. The constants were fitted for other cells and are effective values; only their product with the unknown film and surface area shows in the data.
The split between SEI and plating is not measured either.

**What each value does to the best charge** (plant; one value moved for all cells, the best single profile optimised again; 1024 development cells;
`battery_fastcharge/env_parameter_sensitivity.json`). "Not optimised again" is `rule_over_cap` of the unmoved plant on the moved one.

| Moved | J, optimised again | J, not optimised again | minutes |
|---|---|---|---|
| nothing | 21.17 | | 11.1 |
| plating rate x10 / x3 / /3 / /10 | 53.5 / 28.3 / 18.8 / 18.0 | 53.3 / 28.3 / 18.8 / 18.0 | 11.1 / 11.1 / 11.1 / 11.1 |
| SEI rate x3 / /3 | 33.3 / 17.0 | 33.4 / 17.0 | 11.1 / 11.1 |
| solvent diffusivity x3 / /3 | 21.2 / 21.1 | 21.2 / 21.1 | 11.1 / 11.1 |
| **graphite exchange current x2** | **12.3** | **16.6** | **7.2** |
| electrolyte diffusivity x3 (6.0e-10 m2/s) | 20.1 | 20.7 | 10.5 |
| graphite diffusivity x2 / /2 | 20.9 / 22.1 | 20.9 / 22.9 | 11.0 / 11.6 |
| core-surface resistance 1.7 / 5.4 K/W | 22.0 / 20.0 | 22.3 / 20.4 | 11.5 / 10.7 |
| surface resistance x1.23 (37 W/m2/K) | 20.7 | 20.8 | 10.9 |
| LFP exchange current /3 | 21.2 | 21.2 | 11.1 |

- The rates of the side reactions set the **level** of the score, not the **shape** of the best charge. The best profile stays the same within 0.15 C, and not
  optimising it again costs nothing measurable. The best charge runs along the limit of the plating margin, and these rates do not move that limit.
  Compare scores within one version only, and do not read `J` as a prediction of ageing.
- The kinetics of graphite decide how fast the cell can be charged, and **the data do not pin them down**. We held this rate at several values, fitted
  everything else again and compared the 29 check cells one by one (`battery_fastcharge/env_graphite_rate.json`):

  | Held | voltage RMSE against the free fit, 2.7-3.58 V (95 % interval) | median voltage error, all steps | surface temperature RMSE, mean of the cells |
  |---|---|---|---|
  | nothing: exchange current 0.29 A/m2, electrolyte diffusivity 6.9e-10 m2/s | 42.4 mV | 19.0 mV | 0.516 K |
  | 0.31 A/m2 | -0.16 mV (-0.22 to -0.11) | 19.0 mV | 0.515 K |
  | **0.31 A/m2 and diffusivity 2.0e-10** (used) | -0.39 mV (-0.47 to -0.31) | 19.1 mV | 0.551 K |
  | diffusivity 2.3e-10 | -0.30 mV (-0.52 to -0.07) | 19.2 mV | 0.540 K |
  | 0.63 A/m2 | -0.19 mV (-0.34 to -0.03) | 21.2 mV | 0.537 K |
  | 1.6 A/m2 | +1.9 mV (+1.4 to +2.3) | 22.3 mV | 0.559 K |
  | 3.8 A/m2 | +1.4 mV (+1.0 to +1.9) | 23.5 mV | 0.571 K |

  Values from five times the lower edge are worse in all 29 cells. Twice the lower edge is not worse by this measure, only by the other two. The minimum charging
  time of this environment therefore carries an uncertainty that no score shows. The rule for this choice was written down before the fits were compared
  ([graphite rate plan](battery_fastcharge/env_graphite_rate_plan.json)). The calibration and profile tuning scripts in the plan and sensitivity file are absent from this release.
  See the [fit results](battery_fastcharge/env_graphite_rate.json).

**Core-surface resistance.** The dataset has one temperature, that of the surface. It cannot determine this resistance: four thermal models describe the 29
check cells about equally well.

| Thermal model | surface temperature RMSE, all steps | voltage RMSE, 2.7-3.58 V | total heat capacity |
|---|---|---|---|
| all free: 16.5 K/W | 0.46 K | 41.9 mV | 27 J/K |
| **3.06 K/W fixed** (used) | 0.53 K | 42.7 mV | 62 J/K |
| the same with the two held values above (final) | 0.56 K | 42.3 mV | 62 J/K |
| 3.06 K/W fixed, thermocouple with a lag (47 s) | 0.51 K | 42.7 mV | 51 J/K |
| 6.1 K/W fixed (centre instead of mean temperature) | 0.48 K | 42.3 mV | 47 J/K |
| free, heat capacity above 34 J/K, lag 2.6 s: 11.7 K/W | 0.46 K | 42.2 mV | 34 J/K |

The unconstrained fit gives resistance and heat capacity outside the cited ranges. The model instead uses the published conductivity.
The core node represents the volume mean temperature. The resistance from
that mean to the surface of a uniformly heated cylinder is 1 / (8 pi k L) = 3.06 K/W. The 40 degC limit refers to the **surface** temperature; reaction and
diffusion rates use the **core** (mean) temperature. A lag is left out: it improves the error by 0.02 K and needs an implausible 47 s.

### Plant and twin

Both roles have identical spaces and the same reward. They differ as follows (`pg.mismatch("battery-fastcharge-v1")`):

| | Plant | Twin |
|---|---|---|
| Activation energy of diffusion | uniform in 15-45 kJ/mol | same law, log-normal prior with mean 20, sd 17 kJ/mol |
| Ambient temperature | drifts, sd 0.4 K, correlation time 10 min | constant during a charge |
| Parameter centres | contact resistance +0.8 mohm, LFP rate x1.16, graphite diffusivity x0.74, plating rate x1.35, surface thermal resistance x1.11, LFP potential +4 mV | fit to real calibration cells |
| Cell-to-cell spread | 15 quantities, including graphite diffusivity, SEI and plating rate | prior of the filter; SEI and plating rate are fixed |

The two roles use the same cell equations. They differ in their parameter distributions and in the ambient temperature process.

### Changes

- **v1**: the twin's diffusion depends on temperature, with a prior from the literature, and its core-surface resistance varies; the
  filter estimates both and reads the thermocouple at every step; `twin_mpc` plans the current over delivered charge from the reconstructed
  state, `twin_mpc_cautious` is a setting of it that plates less often; `rule_over_cap` is the best single profile, `rule_taper_over_cap` the `rule` of v0, and `rule` a
  new rule with three numbers chosen from 36 settings; `oracle`, `training_potential`, `gamma`. The fitted parameters of the cell are new, because
  the core-surface resistance (16.5 K/W) and the heat capacity (27 J/K) of v0 were outside published values. The best single profile of v0 scores 28.4 instead of the best 21.2 on the v1
  plant. **No result of v0 can be compared with one of v1.**
- Corrected in both versions: `privileged(...)`, `belief_truth(...)` and the observations of `obs_level="full"` computed the true plating margin
  without the temperature dependence of diffusion: at 5 A on average 12 mV too low in the first seconds, 3 mV at 0.09 Ah, less than 1 mV from
  0.17 Ah on. The reward, `info["violations"]` and
  `info["diagnostics"]` were always right. Earlier errors and coverages of the reconstructed margin are withdrawn.
- In both versions the diffusion operators were rewritten for speed. The step differs from the original script by up to 3e-6 (relative, 64
  bit) instead of 1e-13, because the pore volume taken by the film of one charge is left out. Mean cost of open-loop rules moved by less than 1e-3.
- **v0** is historical. Its twin omitted the temperature dependence of diffusion. The current constructor accepts only version 1.

### Data and licences

- Calibration and evaluation data: K. A. Severson, P. M. Attia et al., "Data-driven prediction of battery cycle life before capacity
  degradation", Nature Energy 4, 383-391 (2019), doi:10.1038/s41560-019-0356-8, https://data.matr.io/1/, **CC BY 4.0**. Changes made: a subset
  of cycles, resampled to 4 s. The environment itself needs no measured data at run time, only the fitted parameters.
- Electrochemical parameters: the Prada2013 set, with SEI and plating constants from the Chen2020 and OKane2022 sets, as shipped with PyBaMM
  (BSD 3-Clause). Each value and its source: `physical_gym/envs/battery_fastcharge/data/params_base.json`.
- Code: [Physical Gym Academic and Research License 1.0](../../LICENSE).

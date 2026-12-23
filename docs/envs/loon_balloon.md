# Stratospheric balloon (`loon-balloon-v2`, `loon-balloon-twin-v2`)

Keep a stratospheric balloon within 50 km of a ground station for two days. It has no propulsion: it pumps air in to sink, vents it to rise, and
drifts with the wind at the altitude it has chosen. It measures the wind only where it is. The wind at the other altitudes has to be estimated from a forecast, whose
error is about 7 m/s, and from what was measured on the way.

```python
import physical_gym as pg

rule = pg.baselines("loon-balloon-v2")["rule"]                    # also "random", "idle", "station_seeker", "twin_mpc", ...
print(pg.evaluate("loon-balloon-v2", rule, episodes=64)["return_mean"])
policy, log = pg.learn("loon-balloon-v2", "ppo", obs="belief", steps=20_000_000)
print(pg.evaluate("loon-balloon-v2", policy, obs="belief", episodes=64)["return_mean"])
```

| | |
|---|---|
| Decision interval, episode | 30 min; 96 steps = 48 h, starting at 06 UTC, 0 to 200 km from the station |
| Action | 1: target altitude |
| Observation | a dict of readings and wind forecast; 170 numbers for neural policies |
| Discount | `env.gamma` = 0.99; alternative 0.995 |
| Differentiable | yes, plant and twin. The reward jumps at 50 km: `pg.learn(..., "shac")` trains with `smooth_edge_km=10`, scores have the jump. The official runs of SHAC were trained with the jump |
| Validation level | V2 for the balloon and the wind reconstruction, against flights not used in the fit. The synthetic winds are compared by statistics only |

**Before you quote a score.** Synthetic and real winds give different levels (table under [Baselines](#baselines)): say which you used. The wind of an episode is
never one that a balloon recorded.

## Task

A flight computer chooses a target altitude every half hour. An on-board loop pumps or vents towards it, and the published safety layers of the Loon
vehicle stay on. A good episode finds altitudes whose winds bring the balloon back, and changes altitude rarely, because pumping costs energy.

## Action

| Name | Range | Unit | Meaning |
|---|---|---|---|
| target altitude | -1 to 1 | linear in ln p | +1 is 52 hPa (highest), -1 is 138 hPa (lowest) |

## Observation

`obs_level="sensors"` (default). Readings are taken at the end of each step and arrive without delay.

| Name | Unit | Noise (sd) | Meaning |
|---|---|---|---|
| `position` | km | 0.01 | east and north of the station |
| `wind` | m/s | 0.3 | mean over the last half hour, at the balloon |
| `pressure`, `superpressure` | hPa, Pa | 0.1 hPa, 20 Pa | ambient; envelope minus ambient |
| `gas_temperature` | K | 0.5 | lifting gas |
| `charge` | 0 to 1 | 0.01 | battery |
| `target` | -1 to 1 | | last command; at launch the altitude of the first pressure reading |
| `station`, `utc_day`, `utc_hour`, `sun_elevation`, `hours_to_sunrise` | deg, day, h, deg, h | | known |
| `forecast_temperature` | K | | published temperature at 50, 70, 100 and 150 hPa, forecast of the launch day |
| `column_wind`, `column_gradient` | m/s, m/s per 100 km | | published wind forecast at the balloon and its horizontal gradient: 16 levels, leads 0, 3, 6, 12, 24 h |
| `column_uncertainty` | 0 to 1 | | error variance relative to the published forecast; 1 without reconstruction |

Other levels: `"belief"` replaces the forecast by the reconstruction of the flight computer and adds `vehicle` and `vehicle_std`; `"sensors_ideal"` has no noise; `"full"` has the true
winds and vehicle and is a reference (sees the true state). `learner_view(obs)` gives the 170 numbers for neural policies: winds turned towards the station, scaled.
They leave out `wind`, the wind measured at the balloon, and `column_gradient`, and they hold the wind across the direction to the station without its sign.
All learners in the tables of this page and of the leaderboard used this input. `vehicle` and `vehicle_std` are [not among them](../state_reconstruction.md#what-reaches-the-network-on-the-rocket-and-the-balloon).

**Hidden from the policy:** the true wind at every other altitude and place, the error of the forecast, the ballonet content, and the errors of this balloon (pump, valve, helium, convection, air temperature).
`info`, `env.privileged(...)`, the state and the parameters hold them for scoring only.

### State reconstruction

`env.estimator()` is part of the environment. It reads the readings, the commands and the twin, nothing else (tested). Winds: variational assimilation of the balloon's own
winds of the last 24 h around the forecast. Vehicle: ensemble Kalman filter with 32 members flying the twin.

Vector RMS error of the wind [m/s] after 24 h of flight, 2048 development flights on synthetic winds (`loon_balloon/env_estimator.json`; real winds: `env_estimator_real_winds.json`):

| Lead | 0 h | 3 h | 6 h | 12 h | 24 h |
|---|---|---|---|---|---|
| reconstruction, own altitude | 2.38 | 4.42 | 5.37 | 6.20 | 6.87 |
| published forecast, own altitude | 6.81 | 6.77 | 6.74 | 6.85 | 7.05 |
| ridge regression on the last 12 winds, own altitude | **2.36** | **4.37** | **5.32** | **6.14** | **6.79** |
| reconstruction, mean of all altitudes | 6.04 | 6.41 | 6.71 | 6.93 | 7.15 |
| published forecast, mean of all altitudes | 7.18 | 7.17 | 7.22 | 7.19 | 7.25 |

At the balloon's own altitude a ridge regression is slightly better at every lead. The reconstruction adds the other altitudes, where the decision is made, and an uncertainty: its 90 % band covers 87 to 89 %.
The intervals of the pump and valve rates are too narrow: they cover 84 and 80 %.

The filter settings were chosen by likelihood on flights of the **twin** (480 settings; the ones in use rank 9th, 0.015 behind the best; `env_tuning_reconstruction.json` lists the best 20). The prior width comes from 86 recorded
flights (`fleet_spread.json`). The instrument noise and the 32 members are chosen values without a source.

## Reward and constraints

    reward per step = service - 0.02 x mean requested pump duty
    service = 1 within 50 km, 0.4 x 2^-((d - 50 km) / 100 km) outside

| Term | Weight | Source |
|---|---|---|
| `costs["lost_service"]` = 1 - service, averaged over the step | 1 | reward of the Balloon Learning Environment |
| `costs["pump"]` for the duty requested by the altitude loop before safety limits | 0.02 | chosen |

The plant, twin and planner all charge for the request. `info["pump_duty"]` gives the request and `info["pump_duty_used"]`
gives the duty after safety limits. Both are means over the substeps.

The best possible return is 96. No shaping; `env.training_potential_obs(obs)` offers a potential that needs the position reading only.
`info["violations"]`: `burst`, `battery_empty`, `zero_pressure`, `altitude_band` (outside 48 to 145 hPa). A burst or an empty battery ends the episode for good; 48 h sets `truncated`.

## Physics

- **Balloon:** superpressure envelope with a ballonet. States: air in the ballonet, gas temperature, battery charge, pressure altitude, position. The altitude follows from the
  balance of weight and buoyancy, solved at every substep; the gas is heated by sun, earth and convection; the pump draws on the battery, which the sun charges.
- **Drift:** the balloon moves with the wind at its altitude.
- **Winds, `wind="synthetic"` (default):** a new wind field at every reset. A large-scale field with the spectra of ERA5 over the tropics in November 2020, plus the unresolved
  wind that real balloons felt on top of ERA5. The published forecast has the error statistics of GEFS.
- **Winds, `wind="reanalysis"`:** ERA5 as large-scale truth and the GEFS ensemble mean as the forecast in 8 real boxes, one per station. Too few for training; use them to check a policy.

## Validation card

The first eight rows were judged once by rules fixed beforehand, on withheld balloons of December 2020, and repeated with the same frozen version in January 2021
(`flight_data_december.json`, `flight_data_january.json`, `flight_data_pooled.json`; all in `docs/envs/loon_balloon/`). They were scored with the original flight simulator, whose balloon and wind covariance this environment uses.

| Compared with | Quantity | December | January | Tolerance set beforehand | Result |
|---|---|---|---|---|---|
| real flights, known commands | pressure error after 6 h | 4.83 hPa | 3.18 hPa | below half of persistence (12.80; 12.54) | pass |
| the same | median rate, pumping | 25.9 Pa/min (measured 25.8) | 26.7 (25.8) | within 20 % | pass |
| the same | median rate, venting | -24.9 Pa/min (measured -25.8) | -23.7 (-20.7) | within 20 % | pass |
| GEFS wind; no motion | position error after 6 h | 72 km (106; 132) | 73 km (111; 160) | below both, 95 % interval, at 3 and 6 h | pass |
| Gaussian process | wind error at withheld balloons, 0 h | 3.45 m/s (3.61) | 3.46 (3.63) | below, 95 % interval | pass |
| boosted trees | the same | 3.45 m/s (3.55) | 3.46 (3.67) | below, 95 % interval | pass |
| real winds | coverage of the 90 % band, 0 h | 90 % | 88 % | 80 to 97 % | pass |
| real positions | coverage of 90 % intervals of the displacement | 85 to 90 % | 86 to 90 % | at most 2 of 6 below 80 % | pass |
| central differences, 64 bit | gradient of a short flight | below 1e-4 | | 1e-4 | pass (`tests/test_loon_balloon.py`) |
| integration of the ascent at terminal speed, 1 s steps | pressure over 75 min of commands | below 60 Pa | | 60 Pa | pass (same file) |
| the frozen version behind the scores | rewards and final states | equal | | 2e-3 per step | pass (same file) |

On a CPU, this version of the environment and its estimator give the same bits as the version behind the scores. On a GPU, returns agree on average, not flight by flight: rounding grows during a flight. Mean difference over 64 paired flights, this version minus the other, with 95 % intervals: +0.02 ± 1.70 for the twin planner, +0.44 ± 0.87 for the rule `rule_over_cap`.

What fails or is missing:

- **At 12 h the boosted trees are better:** 5.70 against 5.84 m/s, both months pooled; the 95 % interval of the difference is 0.06 to 0.22. At 6 h there is no significant difference.
- In December alone, the lead over the trees at 0 h does not hold when balloons instead of days are resampled (-0.005 to 0.185 m/s). It holds for both months together.
- **The pump model is right on average only:** modelled and measured rates of single manoeuvres correlate at 0.05 in December and 0.00 in January.
- Not modelled: helium leakage, ballast, pump throttling, cloud tops in the infrared, vertical wind, envelope shape.

Synthetic winds against ERA5, RMS in m/s (`env_synthetic_wind.json`). November was used in the fit, December was not.

| | ERA5 November | ERA5 December | synthetic |
|---|---|---|---|
| eastward / northward wind | 9.95 / 4.68 | 10.83 / 4.51 | 9.81 / 4.92 |
| change over 0.05 / 0.27 in ln p (the range of the action is 0.98) | 3.39 / 12.64 | 3.35 / 12.79 | 3.28 / **10.74** |
| change in 3 / 12 / 24 h | 3.07 / 6.20 / 7.81 | 2.91 / 5.88 / 7.34 | 3.13 / 6.58 / 8.45 |
| columns with winds in at least 5 of 8 directions | 0.79 | 0.77 | **0.63** |
| unresolved wind, vector (real balloons minus ERA5) | 4.58, both months | | 5.29 |

## Plant and twin

`pg.mismatch("loon-balloon-v2")` returns this list. The two never share a wind field.

| What differs | Plant | Twin | Source |
|---|---|---|---|
| true wind | ERA5 statistics plus the unresolved wind of real balloons | forecast plus an error from the covariance of the reconstruction | fitted: `data/wind_climate.json`, `data/frozen.json` |
| this balloon (sd) | pump 10 %, valve 10 %, helium 1 %, convection 20 % | pump 13 %, valve 7.8 %, helium 2.6 %, convection 15 % | plant: chosen; twin: 86 real flights, `fleet_spread.json` |
| air temperature (sd of the offset) | 1.5 K | 1.7 K | the same |
| time step | 180 s | 600 s | chosen |

The records do not identify the helium content: two halves of a flight's record give estimates that correlate at 0.10. The width used in the twin includes the fitting error.

## Baselines

**Development scores, not official ones.** Return over 48 h, mean (standard error), seed 52001, used for no tuning. Synthetic winds: 2048 flights, `twin_mpc` 1024. Real winds: the same
numbers of flights over 8 boxes, standard error over the boxes (`env_baselines.json`, `env_baselines_real_winds.json`).

| Policy | synthetic, `sensors` | synthetic, `belief` | real, `sensors` | real, `belief` |
|---|---|---|---|---|
| `random` | 8.5 (0.2) | | 11.1 (1.2) | |
| `idle`: keep the first altitude | 7.9 (0.1) | | 8.3 (0.5) | |
| `rule_forecast_only`: a rule of this form on the published forecast, with settings of its own | 24.2 (0.4) | | 25.0 (2.6) | |
| `station_seeker`: controller of the Balloon Learning Environment, tuned (600 settings) | 21.5 (0.3) | 29.2 (0.5) | 23.2 (2.8) | 37.9 (2.5) |
| PPO, 20 million steps, 5 seeds | 22.8 (0.4) | 25.3 (0.4) | 27.6 (2.7) | 38.1 (2.0) |
| **`rule`**: best altitude to go to and stay (36 settings) | 33.0 (0.5) | 33.0 (0.5) | 42.4 (2.0) | 42.4 (2.0) |
| `rule_over_cap`: the same, 115 settings | 33.0 (0.5) | 33.0 (0.5) | 42.5 (1.9) | 42.5 (1.9) |
| `twin_mpc`: gradient planner on the twin (32 settings) | | 35.1 (0.7) | | 46.5 (2.6) |
| reference (sees the true state): `rule`; `twin_mpc` | 40.4 (0.6); 43.1 (0.9) | | 50.8 (2.8); 57.5 (2.2) | |

- On `sensors` the `rule` runs the flight computer itself, so both columns agree. `twin_mpc` runs on `sensors` too; it was scored on `belief` only.
- **Planner against rule, the same flights:** **+2.0 (0.35), 95 % interval 1.3 to 2.7**, or 6 % (1024 flights, synthetic winds, mean of three planner
  seeds). On the real boxes +4.2 (1.4), 95 % interval 1.0 to 7.4 (1024 flights, one planner seed, intervals over 8 boxes).
- Forecast errors in the twin move with the background wind. The planners sample errors without this drift.
- **The planner draws random numbers.** With three planner seeds the same 1024 flights return 35.06, 35.49 and 35.42; the largest paired difference is 0.44 (0.32). One flight
  changes by about 7 points between seeds (`env_planner_seeds.json`). The table shows the first seed.
- **PPO stays below the rule** by 7.7 (0.3) on `belief`. Its training return was still rising slowly: by 1.4 points from 10 to 20 million steps, mean of 5 seeds (`env_ppo.json`).
- **Lost balloons:** random actions lose 0.2 % of the flights on synthetic and 0.6 % on real winds, PPO on `sensors` one of 10,240 synthetic flights. The other rows lose none.
- Mean returns depend on the set of flights: compare policies on the same flights only.
- Tuning used other development flights: `env_tuning_rule.json`, `env_tuning_planner.json` (23 of the 32 settings of `twin_mpc`; the other 9 were tried before this
  environment existed). The settings of PPO were not searched for this table. One decision of `twin_mpc` for 1024 balloons takes about 6 s on an L40S.

**Sampling planners in the twin**, from the reconstructed state. Development scores on 512 other flights with synthetic winds: seed 5550001, every flight averaged over ten seeds of the
search noise (`env_planners.json`). Compare within this table only: `rule` returns 32.8 (1.0) on these flights, `rule_over_cap` 32.9 (1.0), and `twin_mpc` was not flown on them. The seed belongs to the scoring program; `evaluate` with the same seed draws other flights.

| `pg.learn("loon-balloon-v2", ...)` | Return | Minus `rule`, same flights, 95 % interval |
|---|---|---|
| `"cem"` | **36.2 (1.0)** | **+3.4 [2.5, 4.3]** |
| `"cem", on="rule", scale=0.435` | 34.5 (1.0) | +1.7 [1.0, 2.4] |
| `"mppi"` | 33.9 (1.0) | +1.1 [0.2, 2.0] |
| `"mppi", on="rule", scale=0.169` | 33.9 (1.0) | +1.1 [0.5, 1.8] |

- These settings are the defaults, except `scale`. Each is the best of 36, searched on 256 flights; the best eight flew again on 512, and none of these flights is in the table (`env_tuning_sampling.json`).
  All four use 32 particles, the most that was tried; `"cem", on="rule"` also has the lowest discount and the widest first search. More may be possible.
- No flight broke a limit. Between seeds of the search one flight varies by about 6 points (standard deviation).

## Known limitations

- **The synthetic winds are harder than the real tropics:** the `rule` returns 33.0 (0.5) on them and 42.4 (2.0) on the eight real boxes. The wind changes 15 % too little
  over a quarter of the altitude range, fewer columns offer many wind directions, and the unresolved wind is 15 % too strong.
- Winds are those of November 2020 between 5 S and 5 N. Other seasons, years and latitudes are untested.
- Eight real boxes are few: differences between policies on real winds have wide intervals.
- One target per 30 min instead of one command per 3 min cost nothing measurable: 29.1 against 27.5 % of the time within 50 km, difference 1.6 (1.3), 80 tuning flights (`env_command_interval.json`).
- The reconstruction uses the balloon's own winds only, not those of a fleet. What that costs was not measured.
- Throughput of this version was not measured.

## Sources and licences

- Vehicle constants, reward and StationSeeker follow the [Balloon Learning Environment](https://github.com/google/balloon-learning-environment) (Apache-2.0); see [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).
- Fitted parameters: Rhodes, B. and Candido, S. (2021), Loon Stratospheric Sensor Data, Zenodo, [doi:10.5281/zenodo.5119968](https://doi.org/10.5281/zenodo.5119968), CC BY 4.0. The recordings are not included.
- Winds and temperatures: ERA5, Hersbach et al. 2020, [doi:10.1002/qj.3803](https://doi.org/10.1002/qj.3803), CC BY 4.0. Contains modified Copernicus Climate Change Service information 2020. Neither the European Commission nor
  ECMWF is responsible for any use of it. Forecasts: NOAA Global Ensemble Forecast System, NOAA Open Data Dissemination; no endorsement by NOAA.
- Changes to the winds: boxes of 24 by 24 degrees, thinned to 2 degrees (cost: 0.62 m/s RMS per component for ERA5, 0.26 for GEFS, `env_wind_sample.json`), ensemble averaged, rounded to 0.05 m/s.

Files and licences: [DATA_LICENSES.md](../../DATA_LICENSES.md).

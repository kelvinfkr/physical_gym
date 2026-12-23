# Rocket landing (`rocket-landing-v1`, `rocket-landing-twin-v2`)

*Steer a returning booster from 40 km altitude onto the deck of a ship that heaves in the waves. The engine lights only once; lit too late, the height left is too short to stop. Aerodynamic
forces, wind and remaining propellant are not measured; they have to be estimated from a sounding made before the flight and from the sensors on board.*

![One flight under the rule: path, vehicle and deck to scale, and four quantities that no instrument reads](../media/rocket_landing.gif)

*One simulated flight under `rule_over_cap` (seed 0, `scripts/render_rocket_landing.py`), faster than real time. Orange: true values, never shown to a policy. Blue: the reconstruction. The outline of vehicle and flame is drawn.*

| | |
|---|---|
| Control interval, episode length | 0.1 s; about 680 steps, at most 1500 |
| Observation, action dimension | 41 numbers in 19 fields (`learner_view`: 75), 4 |
| Differentiable | yes while airborne; the twin also through ignition and touchdown with `smooth=True` |
| Validation level | V2 for the ascent, the powered descent of a point mass and the slosh model; **V1 for the aerodynamics of the descent** |

```python
import physical_gym as pg

rule = pg.baselines("rocket-landing-v1")["rule_over_cap"]      # the strongest rule
s = pg.evaluate("rocket-landing-v1", rule, episodes=16)
print(s["return_mean"])
```

## Task

The episode starts at the end of the entry burn: 40 km up, 1150 m/s, 13 t of propellant. The vehicle falls engine first; grid fins and body lift steer it. Once below 9 km the policy
may light the engine, one time. At its lowest throttle the engine carries slightly less than the landing weight: 297 kN against a median of 317 kN (296 to 343 kN in 256 flights under `rule`). Hanging in the air is possible but burns about 0.13 t each second; with less than 4.6 t of propellant left the vehicle
would climb even at the lowest throttle. The engine lights only once; lit too late, the height left is too short to stop. Every episode has other aerodynamic coefficients, thrust, propellant load, wind and waves.

## Action

| Name | Range | Unit | Meaning |
|---|---|---|---|
| `tilt_east`, `tilt_north` | -0.262 to 0.262 | rad | tilt of the body axis away from the direction against the flight path (upright near the ground); the bound of 15° holds for each of the two, both together reach about 20° |
| `throttle` | 0.4 to 1 | 1 | thrust level while the engine burns |
| `ignite` | -1 to 1 | 1 | above 0 asks for ignition; accepted once, below 9 km; the engine stays on until touchdown |

An inner attitude loop turns the tilts into gimbal, fin and cold-gas commands. `action_mode="actuators"` gives those 11 actuators to the policy. For a network,
`learner_action` turns the fourth output into an ignition height of 0 to 6 km: a yes/no request with exploration noise at every step lights the engine at once.
`pg.learn` applies it and `learner_view`, which shows lengths and speeds on several scales. Of `sounding` that view gives the wind at the present height only; the rule uses the whole profile to predict the way down.

## Observation

| Name | Unit | Sampling, delay, noise (1σ) | Meaning |
|---|---|---|---|
| `nav_pos` (3) | m | every step; GPS 1.2 m plus a slow bias of 1.5 m, filtered with the accelerometers | position east, north, up |
| `nav_vel` (3) | m/s | every step; GPS 0.08 m/s, filtered likewise | velocity |
| `attitude` (4) | 1 | every step; 0.05° per axis | quaternion |
| `body_rate` (3) | rad/s | every step; 2e-4 | rate gyros |
| `specific_force` (3) | m/s² | every step; 0.03 | accelerometers |
| `height` | m | every step; from `nav_pos`, blended with the radar below 400 m | feet above the deck at rest |
| `radar`, `radar_valid` | m, 1 | below 2500 m, otherwise 0; 0.25 m + 0.4 % of the range | distance to the surface underneath |
| `chamber_pressure` | of full | every step; 0.4 % | |
| `fin_angle` (4), `gimbal_angle` (2) | rad | every step; 0.1°, 0.05° | measured positions |
| `propellant_book` | t | nominal load minus metered flow; wrong by the unknown initial load | |
| `engine`, `burn_time`, `legs`, `cold_gas` (3), `attitude_cmd` (3), `time` | 1, s, 1, 1, 1, s | exact | state of the flight computer |
| `sounding` (4) | m/s | once, before the flight; the wind has drifted since | surface wind and jet maximum, east and north |

Readings refer to the end of the last step; there is no further delay. Hidden: the multipliers of axial force, normal force and thrust, the density error, the propellant really left, the slosh, the true wind and gusts, the motion of the deck.
`obs="full"` adds the simulator state, as a reference (sees the true state) only. `obs="sensors_ideal"` removes the instrument noise.

## Reward and constraints

| Term | Weight | Unit | Source of the weight |
|---|---|---|---|
| `propellant` | 1 | per t burnt | chosen |
| `touchdown` | 1 | Σ ln(1 + (x / limit)²) over vertical speed, lateral speed, tilt, rate and miss distance (scale 26 m), at contact | chosen |
| `vehicle_loss` | 10 | once, if the vehicle does not stand on the deck at the end | chosen |

The reward is minus the sum. The weights state a preference; they are not prices. A vehicle still flying after 150 s counts as lost.

Deck vertical speed uses the small-angle formula without 1/cos² factors. The sea beside the deck has zero vertical speed in the contact model.

Limits at touchdown, also in `info["violations"]`: 6 m/s vertical, 2.5 m/s lateral, 12° tilt, 8°/s, all feet on the deck, no tip-over (all chosen). Further
entries: `gimbal_limit`, `throttle_limit`, `ignition_limit`, `propellant_exhausted`. `gimbal_limit` looks at the angle that the attitude loop asks for; what the engine gets is cut at the limit. `info["success"]` is the verdict on the landing.

Nearly the whole reward arrives in the last step, hence `env.gamma` = 0.9995. For training, `env.shaping_reward(obs, next_obs, done, gamma)` gives a potential-based
term from the instruments. Its discounted sum over an episode does not depend on the actions, and scores never contain it.

## Physics

30 states, five Runge-Kutta steps of 0.02 s per decision: position, velocity, attitude quaternion, body rate, oxygen and kerosene mass, first lateral slosh mode of
both tanks, throttle, gimbal and fins.

- Axial force from a table over Mach number, normal force from slender-body plus cross-flow terms on four body segments, grid fins with a dip in effectiveness near Mach 1.
- Thrust falls with ambient pressure; mass, centre of mass and inertia follow the tanks. Standard atmosphere with an offset per episode, a wind profile that has drifted since the balloon sounding, Dryden-type gusts.
- The deck heaves, rolls and pitches as second-order systems driven by JONSWAP waves; contact is found foot by foot.

Actuators respond late: throttle 0.25 s after a start transient of 0.8 s, gimbal 0.06 s, fins 0.05 s, all with limits on angle and rate.

**State reconstruction.** The network of `pg.learn` gets [part of these estimates](../state_reconstruction.md#what-reaches-the-network-on-the-rocket-and-the-balloon). `obs="belief"` adds mean and standard deviation of 16 quantities from an ensemble Kalman filter (64 members) that reads the accelerometers and carries the
twin's equations. On 256 episodes ([`reconstruction.json`](rocket_landing/reconstruction.json), like all result files):

| Quantity | RMSE | without the filter | 90 % interval covers |
|---|---:|---:|---:|
| propellant, t | 0.62 | 0.95 | 95 % |
| ln axial force | 0.080 | 0.135 | 98 % |
| ln normal force | 0.178 | 0.111 | 82 % |
| ln thrust, during the burn | 0.0144 | 0.0162 | 83 % |
| wind east, m/s | 2.12 | 1.82 | 87 % |
| wind north, m/s | 1.96 | 1.60 | 89 % |
| oxygen slosh, body x, m | 0.065 | 0.209 | 79 % |
| oxygen slosh, body y, m | 0.064 | 0.201 | 78 % |

**The filter makes wind and normal force worse than the sounding and the prior alone.** On twin episodes it improves them. Most of it comes from the wind: at ignition the error of the normal force is 1.41
times that without corrections, and 0.92 times if the plant gets the twin's wind, without drift since the sounding and without Dryden gusts. The twin's force law or accelerometer position change little (`reconstruction_causes.json`).
The filter does not draw twin states from its ensemble, so `cem` and `mppi` do not run on this environment.
Its random numbers come from the keys of the episode: `fold_in(split(key, 6)[5], 7)` at a reset and `fold_in(key, 7)` at a step. Scores with `obs="belief"` were computed with the same numbers. On a GPU the standard deviation at the
start of an episode can differ from theirs in the last digit, depending on how the program is compiled.

## Validation card

| Compared with | Quantity | Error | Tolerance set beforehand | Result file |
|---|---|---|---|---|
| RocketPy 1.14.0, **ascent** in still air, same drag table | height of the apogee | 0.24 % | 1 % | `validation_rocketpy.json`, passed |
| same | time of the apogee | 0.13 % | 1 % | same, passed |
| same | speed at burnout; largest Mach number | 0.47 %; 0.44 % | 1 % each | same, passed |
| same | speed over time, rms over largest speed | 0.25 % | 1 % | same, passed |
| Fuel-optimal landing of a point mass without air, solved with cvxpy and Clarabel, its thrust replayed here | end point | 0.89 m; 0.07 m/s | 1 m; 0.2 m/s | `validation_powered_descent.json`, passed |
| Finite-element solution of the first slosh mode, six fill levels | frequency; slosh mass | 2e-5; 5e-5 | 0.5 %; 2 % | `validation_slosh.json`, passed |
| Second implementation of the same equations by the same author, not independent | position over whole flights, double precision | 1.1e-11 m | 1e-5 m | `second_implementation.json`, passed |
| same | the same in single precision | 0.06 m | none set | same |
| Central differences, double precision | gradient of 1 s of flight | below 1e-5 | 1e-5 | `tests/test_rocket_landing.py`, passed |

Validation level: **V2** where an independent program exists: ascent, powered descent of a point mass, slosh. **V1** for the rest.

Not validated: **the aerodynamics of the descent**. RocketPy was compared nose first, up to the apogee; its drag convention means something else once the vehicle falls engine first, and
no independent source for the axial table, the grid fins and the legs was found. Gusts, waves, deck motion and contact have no outside comparison either.

## Plant and twin

Both share integrator, actuators, instruments and scoring. `env.MISMATCH` holds this table. The version of the twin starts at 2: v1 was an earlier one and has never been released.

| What differs | Plant | Twin | Source |
|---|---|---|---|
| Axial force | 10-point Mach table × cos²α, more with legs out | 4-point curve | chosen |
| Normal force | slender body plus cross-flow on four segments | 2 sin α plus one cross-flow term | chosen; form after NACA Report 1048 |
| Grid fins | slope depends on Mach number, saturates | constant slope | chosen; trend after AIAA 93-0035 |
| Air density | standard × (1 + N(0.03, 0.03)) | standard | chosen |
| Slosh | oxygen and kerosene | oxygen only, more damping | chosen |
| Accelerometer | 16 m above the engine | at the centre of mass | chosen |
| Wind | drifted sounding plus gusts | sounding plus a random walk, 1.5 m/s | chosen |
| ln multipliers: axial, normal, thrust | N(0.07, 0.08), N(-0.06, 0.10), N(-0.012, 0.010) | N(0, 0.12), N(0, 0.20), N(0, 0.015) | chosen |
| Propellant at the start | 13.1 ± 0.9 t | 13.5 ± 1.1 t | chosen |
| Deck | moves with the waves | fixed and level | chosen |

**The twin is the harder of the two**: `rule_twin_cem` lands 77.5 % of 1024 twin episodes and 92.6 % on the plant. The main reason is the wide prior of the normal force. With a
spread of 0.15 instead of 0.20 the same rule lands 83.0 % on the twin, with 0.12 85.0 % (`rules_on_the_twin.json`).

The smooth landing objective differs from the official verdict even at zero smoothing width. It multiplies by leg deployment
instead of requiring more than 99 %. The tip-over margin uses at least 0.05 m of rise and omits the separate tipping angle check.

**Gradients.** `pg.make("rocket-landing-twin-v2", smooth=True)` replaces ignition, contact and the pass/fail verdict by continuous versions; the plant refuses the option. Reverse mode through
the last 200 decisions, 32 episodes, single precision, against central differences (`reverse_gradient.json`): median error 1.7 % and 2.1 % for the two tilts, 21 % for the throttle, sign right in 100 %,
97 % and 91 %. Over 400 decisions the errors are 6 %, 4 % and 27 %. Without `smooth` the throttle error is 75 %. Do not back-propagate over more than 200 decisions.

## Baselines

**Development set** (seed 8800001, instances 0 to 511, the same for every row; `baselines_dev.json`). Brackets: 95 % bootstrap intervals, differences paired by instance. The official evaluation has its own seeds.

| Policy | Tuned on | Landed | Return | Worst 5 % | Return minus `rule_over_cap` |
|---|---|---:|---:|---:|---:|
| reference (sees the true state) | plant equations and true state | 98.6 % | -6.52 [-6.64, -6.41] | -10.4 | 1.07 [0.85, 1.31] |
| `rule_over_cap` | plant, 1120 settings | 94.5 % | -7.58 [-7.83, -7.36] | -18.8 | 0 |
| `rule_cem` | plant, 432 settings | 93.0 % | -7.80 [-8.06, -7.54] | -19.1 | -0.21 [-0.36, -0.07] |
| `rule_twin_cem` | twin, 432 settings | 92.6 % | -8.11 [-8.39, -7.86] | -19.3 | -0.53 [-0.73, -0.34] |
| `rule_twin_over_cap` | twin, 960 settings | 92.0 % | -8.20 [-8.47, -7.94] | -19.1 | -0.61 [-0.84, -0.39] |
| `twin_mpc` | twin, 36 settings | 88.1 % | -8.64 [-9.11, -8.20] | -26.7 | -1.06 [-1.55, -0.58] |
| `rule` | plant, 36 settings | 81.6 % | -9.24 [-9.63, -8.86] | -19.8 | -1.66 [-2.00, -1.33] |
| `rule_twin` | twin, 36 settings | 81.6 % | -9.56 [-9.95, -9.17] | -20.6 | -1.97 [-2.31, -1.64] |
| `random` |  | 0.0 % | -36.11 [-36.48, -35.73] | -42.1 | -28.52 [-28.97, -28.07] |

- `rule` computes when a constant-throttle burn stops the vehicle at deck height, ignites there and steers the predicted touchdown point to the deck. 12 gains. The variants differ in how the gains
  were found: `rule` 36 settings and 25 million simulator steps, `_cem` 432 settings and 28 million, `_over_cap` about 70 million (plant) or 59 million (twin), above our common limit of 28 million.
- Rules without `twin` in their name carry the plant's aerodynamic tables and were tuned on plant episodes. The `rule_twin` family knows only the twin.
- **The opponent to beat is `rule_over_cap`.** `rule` is weak because 36 settings are few for 12 gains. Algorithms that learn a correction start from `rule`.
- `twin_mpc` replans a guidance law by Gauss-Newton through the smooth twin, from the reconstructed state (36 settings, tuned on an earlier revision of the twin). It loses to `rule_over_cap`. One replanning takes 0.65 s on an L40S and
  comes every 0.3 to 0.5 s, so it could not fly in real time. Its flights repeat exactly only with
  `XLA_FLAGS=--xla_gpu_deterministic_ops=true`, because the compiler otherwise picks some GPU operations by timing them. The table was made without it: 64 of the instances flown again gave 60 landings
  instead of 58, a mean return of -7.81 instead of -8.32, and another verdict in 8 flights. The table keeps the first run.

`pg.learn("rocket-landing-v1", "ppo", steps=...)` trains with the settings in `LEARNER_DEFAULTS`; tuned settings and their scores are in the [leaderboard](../../leaderboard/README.md).

`python scripts/measure_speed.py --env rocket-landing-v1` measures the speed on your machine.

## Known limitations

- Assumed, no source found, not calibrated with flight data: thrust (845 kN at sea level, 914 kN in vacuum), chamber pressure 9.7 MPa, throttle floor 40 %, stage length 47.7 m, dry mass 25.6 t, mixture ratio 2.36,
  leg span 18 m, deck 91 × 52 m. They follow what is commonly said about a Falcon 9 first stage and its drone ship. This is not a model of any operator's vehicle or software.
- Chosen as well: every point of the aerodynamic tables, mass distribution, actuator limits and lags, slosh damping, instrument noise, initial scatter, sea states, wind ranges. [sources.md](rocket_landing/sources.md) lists them.
- Not modelled: the exhaust plume against the oncoming flow, which changes the drag during a real landing burn; bending of the body; rotation of the Earth; nonlinear slosh; the legs after contact;
  surge, sway and yaw of the ship.
- The dynamic pressure peaks at 105 to 140 kPa, which is high, because the entry burn is over when the episode starts. The slosh mass then moves by up to 1 m in a tank of 1.83 m radius, beyond the linear theory.
- The filter's settings assume errors of the twin's tables of a size set by hand.

## Sources and licences

[sources.md](rocket_landing/sources.md) gives the origin of every number. No outside data are used. Code and result files are under the licence of this repository.

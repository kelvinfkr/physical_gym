# Adaptive optics (`adaptive-optics-v1`, `adaptive-optics-modal14-v1` and their twins)

*Hold the image of a star sharp: turbulent air bends the light, 60 electrodes behind a mirror bend it back, 500 times a second. The quantity
you are paid for, the shape of the light wave, has no sensor.*

![One episode: mirror held flat for 160 ms, then the baseline rule closes the loop](../media/adaptive_optics.gif)

*One simulated telescope (seed 0), every third frame, about 12 times slower than real time. The mirror is held flat for 160 ms, then `rule` takes over. Every panel is computed from the
simulated wave (`scripts/render_adaptive_optics.py`), with tip and tilt removed; the image is at 2.2 µm, on a square-root scale of brightness. The policy sees none of
these pictures, only the slopes. This telescope is a good one: its Strehl ratio is above the mean in the table below.*

| | |
|---|---|
| Control interval, episode length | 2 ms; 1000 steps (2 s), always the full length |
| Observation, action dimension | 256, 60 (`adaptive-optics-v1`); 42, 14 (`adaptive-optics-modal14-v1`, the small version) |
| Differentiable | yes, plant and twin |
| Validation level | V2 for the telescope simulator; the twin was compared with slopes recorded on the sky. No controller here has run on a telescope |

```python
import physical_gym as pg

rule = pg.baselines("adaptive-optics-modal14-v1")["rule"]      # also "random", "integrator", "lqg", "twin_mpc"
s = pg.evaluate("adaptive-optics-modal14-v1", rule, episodes=16)
print(s["return_mean"])
```

**The task to report is `adaptive-optics-v1`**, the full mirror. The version with 14 mirror modes is for debugging a learner: it is small and quick, but most of the remaining error lies in modes the
mirror is not asked to correct, so little can be gained over the rule. The result files named below are in
[`docs/envs/adaptive_optics/`](adaptive_optics/).

## Task

An 8 m telescope looks at a star. Behind it, 68 lenslets measure the slope of the arriving light wave once per frame. The policy reads them and moves
the mirror; the new command acts one frame later, plus a hidden extra delay. In every episode the winds, the strength of the turbulence, the
noise and the small errors of the mirror are different. A good policy keeps the residual wavefront small, and for that it has to look ahead:
the pattern has moved on by the time the mirror does.

## Action

| Name | Range | Unit | Meaning |
|---|---|---|---|
| `electrode_0` to `electrode_59` | -1 to 1 | 1 | increment of the command of one electrode, 1 = 0.2 of its stroke per frame |
| `mode_0` to `mode_13` (small version) | -1 to 1 | 1 | increment along one mirror mode, 1 = half the turbulent rms of that mode |

`command = clip(0.99 command + scale * action, -1, 1)`. The factor 0.99 is a leak, as in the mirror computers of telescopes.

## Observation

| Name | Unit | Sampling, delay, noise | Meaning |
|---|---|---|---|
| `slope_x0` to `slope_y67` | pixels of 0.5 arcsec | every step; white noise 0.03 to 0.09 px, different in every episode | mean slope of the residual wave over each lenslet, tip and tilt removed |
| `command_0` to `command_59` | stroke | exact | last command |
| `previous_command_0` to `previous_command_59` | stroke | exact | the command before |

In the small version all three are given as amplitudes of the 14 modes, in um.

Hidden from the policy: the wavefront itself, the turbulence strength r0 and outer scale, three winds with gusts, the read noise, the extra delay, the
gain error of every electrode and a shift of the mirror. `obs="full"` adds the true wavefront now and when the next command acts, r0, wind, noise and
delay, as a reference (sees the true state) only.

## Reward and constraints

| Term | Weight | Unit | Source of the weight |
|---|---|---|---|
| `wavefront_rad2` | 1 | rad² | mean square residual wavefront over the pupil at 2.2 um, tip and tilt removed; the quantity that sets the sharpness of the image |

The reward is minus this term. **No instrument measures it**: it exists because the plant is simulated. Two other rewards can be chosen:
`pg.make(..., reward="strehl")`, the peak brightness against a perfect telescope, and `reward="slopes"`, minus the mean square measured slope,
which a real telescope can compute. `info["costs"]` always holds all three quantities (`wavefront_rad2`, `strehl_loss`, `slope_px2`); only the chosen one
is in the reward.

Constraints in `info["violations"]`: `stroke` (an electrode was asked beyond its limit; the command is clipped) and `sensor_range` (a slope beyond
2 px, where the spot leaves its field). They are reported and not part of the reward.

Episodes end only by the time limit (`truncated`), so failing early cannot pay. The score is undiscounted; learners use `env.gamma` = 0.99, which is
the memory of the leaky command (100 frames). `env.gamma_alternative` = 0.97.

## Physics

- **Turbulence**: three layers of von Karman turbulence that drift with their own winds. Plant: periodic phase screens of 115 m, moved with bicubic
  interpolation.
- **Sensor**: mean gradient of the wave over each lenslet plus read noise.
- **Mirror**: 60 shapes recovered from the interaction matrix that was measured on telescope UT1 of the VLT, times the command.
- **Image**: Strehl ratio at 2.2 um from the phase over the pupil.

Equations, their sources and what has none: [sources](adaptive_optics/sources.md). In short: Jolissaint 2010 (arXiv:1009.1581) and Tokovinin 2007 (arXiv:0704.0470) for the spectrum, Doelman 2019 (arXiv:1906.03128) for the
drift, Ono et al. 2018 (arXiv:1806.07938) for slopes and minimum-variance reconstruction, Gilles 2005 for pseudo-open-loop control. The shapes of the mirror
are our own reconstruction from the interaction matrix; no source gives them.

Everything runs in 32 bit, and no global JAX flag is changed. The matrix products of the simulator are at full 32-bit precision (GPUs shorten them by default). The
estimator follows JAX's setting: with the default, in a batch on a GPU, it states the standard deviation of the wavefront up to 0.6 % too low, and returns change by less than 0.01 %.
The scores in the tables were made at full precision. For the same numbers on every device set `jax.config.update("jax_default_matmul_precision", "float32")`. The default was
used for choosing the numbers inside the estimator.

## Validation card

| Compared with | Quantity | Error | Tolerance set beforehand | Result file |
|---|---|---|---|---|
| HCIPy 0.7.1 (independent program) with its own turbulence, mirror and loop and a geometric sensor, 3 closed loops | Strehl ratio; residual and uncorrected wavefront; slope spectra to 100 Hz | **14 of 15 pass**; the uncorrected wavefront is 14 % too small in one case | Strehl 0.04, wavefront 10 %, spectra x1.5 | `v2_hcipy_r2.json` |
| HCIPy with a diffractive sensor (first round) | the same | **failed, 9 of 15**: slope power above 10 Hz is too low, down to a few percent above 100 Hz | the same | `v2_hcipy.json` |
| Slopes recorded on three VLT telescopes, at lenslets hidden from the twin | error of the reconstructed slope | 0.163 px, best baseline 0.177 px (difference 0.0134 [0.0109, 0.0158]); the 90 % interval covers 90.0 % | difference above 0 | `twin_eval.json` |
| The original double-precision simulator, 6 telescopes, 3 controllers | residual wavefront; Strehl ratio | below 0.5 nm of 190 to 240 nm; below 0.001 | none | `env_vs_plant.json` |
| Central differences, return of 20 steps, 32 bit | action gradient | below 1e-6 for the wavefront and slope rewards, 2e-4 for the Strehl ratio | none | `env_gradient.json` |

The second round against HCIPy, case by case:

| Case | Strehl ratio, here / HCIPy | Residual wavefront, nm | Uncorrected wavefront, nm |
|---|---|---|---|
| like UT1 | 0.600 / 0.597 | 252 / 253 | 720 / 840 |
| fast jet | 0.441 / 0.438 | 319 / 322 | 851 / 875 |
| calm good | 0.744 / 0.749 | 191 / 189 | 560 / 591 |

Validation level: **V2** (agrees with an independent program within a tolerance set beforehand, with one registered check missed and with the
geometric sensor only).

Not validated: any wavefront of a real telescope (none was recorded), and control of a real telescope.

## Plant and twin

| What differs | Plant | Twin | Source |
|---|---|---|---|
| Turbulence (structural) | drifting phase screens, frozen flow | 348 plane waves per layer that also lose memory while they drift | fixed before the original control experiment |
| Wind | speed oscillates by 2.4 to 8 % | constant | the same |
| Electrode gains | 1 + 0.05 N(0, 1) | nominal | the same |
| Delay of a command | 1 to 2 frames | 1 frame | size assumed; Nousiainen et al. 2024 (arXiv:2401.00242) report about 1.3 frames on a laboratory bench |
| Position of the mirror | shifted by N(0, 0.05) lenslet per axis, at most 0.15 | aligned | size assumed; shifts up to 0.22 are treated in arXiv:2406.15336 |
| Error of the sensor | white noise | white noise plus a slow error of every lenslet | twin: fitted to the telemetry of UT1 |
| Strength, scale and speed of the turbulence | r0 0.10 to 0.20 m, outer scale 15 to 30 m, winds 0.5 to 38 m/s | wider prior around r0 0.14 m and 22 m | chosen values |

The full list is `pg.mismatch("adaptive-optics-v1")`. `pg.make("adaptive-optics-v1", mismatch="registered")` removes the two assumed rows.

## State reconstruction

```python
import jax, physical_gym as pg

env, params = pg.make("adaptive-optics-modal14-v1", obs="belief")
obs, state = env.reset(jax.random.PRNGKey(0), params)
print(obs["belief_mean"].shape, obs["belief_std"].shape)       # mode amplitudes now and one step ahead, then r0, wind, noise, delay
```

From the slopes that have arrived and the commands that were sent, the estimator reconstructs the wavefront along the mirror modes now and at the moment
the next command acts, r0, the mean wind, the read noise and the extra delay, each with a standard deviation. It never sees the plant: scrambling the
hidden state under an unchanged record leaves its output bit-identical (`tests/test_adaptive_optics.py`). It fits the atmosphere again after 50, 100, 200, 400 and
700 frames. The outer scale is not estimated.

Its settings (length of the memory, weight of the prior) were chosen on episodes of the twin by a rule written down before the run
(`env_estimator_choice.json`). Repeating that choice with every plant sealed gave the same numbers. One
choice did look at the plant: the first way of estimating the delay was replaced after its bias had been seen on plant episodes; no number was fitted to them.
The centres of the prior, r0 0.14 m, outer scale 22 m and read noise 0.03 px, are chosen values.
How much such choices matter, on twin episodes (`env_estimator_sensitivity.json`):

| One assumption changed, the rest as chosen | Error of the predicted wavefront on the twin, nm: 60 electrodes | 14 modes |
|---|---|---|
| as chosen | 109.8 | 81.3 |
| r0 of the prior 20 % smaller | 109.8 | 81.4 |
| r0 of the prior 20 % larger | 109.8 | 81.5 |
| outer scale x 0.7 | 110.1 | 81.3 |
| outer scale x 1.4 | 109.7 | 81.3 |
| wind speeds of the bank x 0.7 | 110.1 | 82.1 |
| wind speeds of the bank x 1.4 | 110.6 | 81.7 |
| read noise x 0.5 | 110.0 | 82.0 |
| read noise x 2 | 109.7 | 82.2 |
| slow error x 0.5 | 109.9 | 81.8 |
| slow error x 2 | 112.4 | 85.9 |
| slow rate x 0.5 | 110.3 | 81.4 |
| slow rate x 2 | 110.0 | 81.5 |
| decorrelation x 0.5 | 109.8 | 81.3 |
| decorrelation x 2 | 109.8 | 81.3 |
| covariance lags halved | 109.9 | 81.3 |
| covariance lags doubled | 110.0 | 81.3 |
| refits at 50 only | 112.1 | 81.3 |
| refits at 50 and 400 | 110.5 | 81.3 |

Errors on 128 plant episodes of a development key with the loop closed by `rule`, frames 700 to 1000 (`env_estimator.json`). Bold: the interval covers less than
80 %, so do not trust it.

| Wavefront along the mirror modes, rms error in nm | This estimator | Last frame alone, no twin | 90 % interval covers |
|---|---|---|---|
| 60 electrodes, now | 100 | 127 | 89 % |
| 60 electrodes, when the next command acts | 105 | 128 | 89 % |
| 14 modes, now | 60 | 81 | 97 % |
| 14 modes, when the next command acts | 65 | 81 | 96 % |

| Parameter | 60 electrodes: rms error (bias) | 90 % interval covers | 14 modes: rms error (bias) | covers | Error of the prior centre |
|---|---|---|---|---|---|
| r0, m | 0.0092 (−0.00089) | 92 % | 0.034 (−0.018) | **79 %** | 0.032 |
| mean wind x, m/s | 1.1 (+0.05) | 84 % | 7 (+0.4) | **63 %** | 7 |
| mean wind y, m/s | 0.99 (+0.15) | 92 % | 6.7 (+0.27) | **70 %** | 6.7 |
| mean wind speed, m/s | 2.8 (+2.4) | **79 %** | 3.7 (−0.68) | **77 %** | 3.7 |
| read noise, px | 0.02 (−0.02) | **0 %** | 0.025 (−0.019) | **56 %** | 0.029 |
| extra delay, frames | 0.11 (−0.1) | 97 % | 0.15 (−0.14) | 99 % | 0.59 |

- The wavefront is what the estimator is for, and its intervals are close to what they claim.
- **Do not use the read noise.** It comes out too low and its interval misses the true value. The likely reason is that the twin explains part of the noise
  as a slow error of the lenslets, which the plant does not have.
- The wind speed comes out too high and the delay too short, by the biases in the table.
- **With 14 modes r0, wind and read noise are not estimated**: on the twin the best choice is to stay at the prior, so these entries are in effect constants. Use the
  full mirror if you need them. The same warnings are in the code: `[(f.name, f.description) for f in pg.core.make("adaptive-optics-v1").estimator().fields]`.
- In one of 640 fits on the twin the 32-bit factorisation failed. The estimator then keeps its previous fit and does not return NaN.

How estimators plug in: [state_reconstruction.md](../state_reconstruction.md).

## Baselines

The same 512 plant episodes for every policy, from a development key on which nothing was tuned (`env_baselines.json`); **not a benchmark score**. Returns are
negative, closer to 0 is better. Every controller was allowed 36 settings from a list written before the run, 4,608,000 steps in all (`env_tuning36.json`); ‡ marks the
one row above that cap (180 settings, `env_baseline_tuning.json`).

**`adaptive-optics-v1`, 60 electrodes**

| Policy | Return [95 % interval] | Worst 5 % | Residual wavefront, nm | Strehl ratio | Return minus `rule`, same episodes | Plant steps used to choose settings |
|---|---|---|---|---|---|---|
| `random` | −103,876 [−105,054, −102,751] | −136,156 | 3569 | 0.002 |  |  |
| `integrator`: leaky integrator, the standard of working telescopes | −446 [−459, −434] | −781 | 234 | 0.650 | −37.2 [−38.6, −35.8] | 4,608,000 |
| `rule` with settings chosen on the twin | −414 [−427, −402] | −752 | 225 | 0.670 | −5.2 [−6.5, −3.9] | 0 |
| `rule`: pseudo-open-loop minimum-variance control | −409 [−421, −398] | −711 | 224 | 0.672 |  | 4,608,000 |
| `rule_more_tuning` ‡ | −401 [−413, −390] | −699 | 222 | 0.677 | +7.8 [+7.5, +8.0] | 23,040,000 |
| **`twin_mpc`**: predictive control on the reconstructed state, settings chosen on the twin | −375 [−386, −365] | −654 | 214 | 0.694 | +34.0 [+32.9, +35.1] | 0 |
| the same, settings chosen on the plant | −375 [−385, −364] | −654 | 214 | 0.694 | +34.6 [+33.5, +35.7] | 4,608,000 |
| *reference, not ranked: is told the future wavefront* | −318 [−328, −309] | −569 | 198 | 0.733 | +91.0 [+88.7, +93.2] |  |

On the same episodes `twin_mpc` gains +26.2 [+25.2, +27.2] over `rule_more_tuning`; the reference is a further +57.0 [+55.6, +58.4] above it.

**`adaptive-optics-modal14-v1`, 14 mirror modes**

| Policy | Return [95 % interval] | Worst 5 % | Residual wavefront, nm | Strehl ratio | Return minus `rule`, same episodes | Plant steps used to choose settings |
|---|---|---|---|---|---|---|
| `random` | −18,734 [−19,047, −18,435] | −28,190 | 1515 | 0.008 |  |  |
| `integrator`: leaky integrator, the standard of working telescopes | −913 [−940, −886] | −1,635 | 335 | 0.425 | +0.1 [+0.1, +0.1] | 4,608,000 |
| `rule` with settings chosen on the twin | −916 [−943, −889] | −1,636 | 335 | 0.424 | −2.5 [−2.9, −2.1] | 0 |
| `rule`: pseudo-open-loop minimum-variance control | −913 [−940, −886] | −1,635 | 335 | 0.425 |  | 4,608,000 |
| `rule_more_tuning` ‡ | −913 [−940, −886] | −1,635 | 335 | 0.425 | +0.0 [+0.0, +0.0] | 23,040,000 |
| **`twin_mpc`**: predictive control on the reconstructed state, settings chosen on the twin | −910 [−937, −883] | −1,631 | 334 | 0.426 | +3.1 [+3.0, +3.3] | 0 |
| the same, settings chosen on the plant | −910 [−937, −883] | −1,631 | 334 | 0.426 | +3.2 [+3.0, +3.4] | 4,608,000 |
| *reference, not ranked: is told the future wavefront* | −885 [−911, −858] | −1,596 | 329 | 0.436 | +28.3 [+27.5, +29.2] |  |

On the same episodes `twin_mpc` gains +3.1 [+2.9, +3.3] over `rule_more_tuning`; the reference is a further +25.2 [+24.5, +25.9] above it.

- `rule` adds the mirror's own contribution back to the slopes, reconstructs the wavefront by minimum variance and moves a fraction of the way. It does
  not predict. A method beats the rule only if it also beats `rule_more_tuning`.
- `twin_mpc` uses the wavefront predicted for the moment the command acts and minimises the expected error within the limits of the electrodes.
  It is the strongest controller here and its settings cost no plant step.
- The reference is told the future wavefront and the errors of its mirror. Part of the next frame cannot be predicted from the past, so no controller that sees
  only the sensors can reach it. It plans one frame at a time, so it is not a proven upper limit either.

**Against other predictors.** Two linear predictors, tuned in a separate run and compared on 512 other development episodes (`env_linear_predictors.json`):

| Controller | Plant steps used to choose settings | Return minus `rule`, 60 electrodes | Return minus `rule`, 14 mirror modes |
|---|---|---|---|
| `rule` | 4,608,000 | 0 | 0 |
| fixed predictor, settings chosen on the twin | 0 | +15.3 [+14.1, +16.5] | +0.3 [+0.0, +0.5] |
| fixed predictor, settings chosen on the plant | 4,608,000 | +23.9 [+22.8, +25.0] | +2.6 [+2.5, +2.7] |
| LQG, settings chosen on the twin | 0 | +13.3 [+11.9, +14.7] | −3.7 [−4.2, −3.1] |
| LQG, settings chosen on the plant | 4,608,000 | +17.9 [+17.3, +18.6] | −0.1 [−0.2, −0.0] |
| **`twin_mpc`** | 0 | +34.0 [+32.9, +35.1] | +3.1 [+2.9, +3.3] |
| *reference, not ranked: LQG that is told the true parameters* |  | +55.2 [+53.6, +56.8] | +9.0 [+8.5, +9.3] |
| *reference, not ranked: is told the next wavefront* |  | +95.4 [+93.0, +97.9] | +28.3 [+27.5, +29.2] |

- *Fixed predictor*: a Wiener filter for the average atmosphere of the twin; it does not identify the atmosphere of the episode. *LQG*: a steady-state Kalman
  filter on a second-order model of the slopes. With its settings from the twin it is `pg.baselines("adaptive-optics-v1")["lqg"]`, and a learner can start from it:
  `pg.learn("adaptive-optics-v1", "shac", on="lqg", ...)`.
- `twin_mpc` is the strongest controller here that uses only the sensors, so **it is the one to beat**. With 14 modes, LQG with settings from the twin loses to the rule.
- Each search had 36 settings. For these two, 24 were fixed before the first run and 12 were drawn around the best five of them.
- The last row and the reference of the first tables are two implementations; this one also respects the limits on stroke and increment. Do not compare them to the decimal.

**Learning methods on 60 electrodes**: the official evaluation is being run on 23 December 2026. No numbers are given before it.

**PPO on the small version with 14 mirror modes: development episodes, not an official result. It does not reach the rule.** PPO sees only the sensors; the episodes are the 512 of
the first tables; steps and number of training seeds are in the table (`env_ppo_tuned.json`):

| Plant steps per run | Seeds | Return, mean (worst to best seed) | The same networks with exploration noise | `rule`, same episodes |
|---|---|---|---|---|
| 1,998,848 | 5 | −954.4 (−957.2 to −951.5) | −1141.7 | −913.1 |
| 19,996,672 | 3 | −977.9 (−979.1 to −976.4) | −1046.0 | −913.1 |

```bash
python scripts/train_ppo_adaptive_optics.py      # the settings of the first row, one seed; about half a minute of training on a free L40S
```

- The settings come from 24 random ones with 2 million steps and two seeds each, the best eight again with five new seeds on separate episodes: 176 million
  plant steps, far more than any controller above. They are for the small version only.
- Ten times the steps with the same settings score lower. The search was for the shorter run, so this says nothing about what PPO can reach.
- Use a discount of 0.97. In the search every setting with 0.99 failed unless the reward was centred (next point).
- `--center-neg-reward` of the PPO trainer subtracts the running mean of the reward during learning. Every episode here has exactly 1000 frames, so it favours no policy; it
  made PPO less fragile but, after the same search, not better.

**Speed**: being measured again. To measure it on your card: `python scripts/measure_speed.py --env adaptive-optics-v1 --num-envs 256 1024`.

## Known limitations

- **All recordings are from one night, the same 30 seconds and one star**, on four telescopes. Nothing here says how the model does on another night or at another site.
- **On the recorded turbulence prediction gains almost nothing**: when the telemetry is replayed, the original predictive controller lowers the residual slope by 0.8 %.
  Larger gains exist on synthetic telescopes only.
- The sensor is geometric: no diffraction, no photon noise model, too little power above 10 Hz.
- Extra delay and mirror shift are assumptions, not measurements of this instrument.
- The commands are assumed to arrive on time. The time `twin_mpc` needs for one telescope was not measured, so it is not shown to be fast enough for 500 Hz.
- Not modelled: mirror dynamics, errors outside the light path of the sensor, the tip-tilt loop, scintillation, heights of the layers. The stroke limit of 1 is set by
  us; the largest recorded command is 0.81.
- The arrangement of the 68 lenslets on the 9 x 9 grid is our reading of the data; we found no publication that gives it.

## Sources and licences

- Interaction matrix of the mirror, and the recordings used for the fits: T. Gomes, P. J. V. Garcia, C. Correia, N. Morujão, "Proof-of-concept AO telemetry data
  using the AOT standard format", https://zenodo.org/records/8192742, doi:10.5281/zenodo.8192742, **CC BY 4.0**. Changes made: only the interaction matrix of UT1 is included
  (30 kB, unchanged values). The recordings themselves are not included.
- Instrument (68 lenslets of 0.9 m, pixels of 0.5 arcsec, up to 500 Hz, 60 electrodes): GRAVITY Collaboration 2017, arXiv:1705.02345.
- HCIPy (MIT) was used for the comparison only and is not included.
- Code: [Physical Gym Academic and Research License 1.0](../../LICENSE).

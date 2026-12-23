# Adaptive optics (`adaptive-optics-v1`, `adaptive-optics-modal14-v1` and their twins)

*Keep the image of a star sharp. Turbulence distorts the wavefront. The policy uses measured slopes to drive a mirror with 60 electrodes at 500 Hz.*

![Opening frames with a flat mirror, then the baseline rule](../media/adaptive_optics.gif)

*This excerpt uses seed 0 and shows every third frame at about 12 times slower than real time.
The mirror stays flat for 160 ms, then `rule` takes over. The image shows square-root brightness at 2.2 µm with tip and tilt removed.
The policy sees slopes and command history. [The rendering script](../../scripts/render_adaptive_optics.py) needs Matplotlib and Pillow.*

| | |
|---|---|
| Control interval, episode length | 2 ms; 1000 steps (2 s), always the full length |
| Observation, action dimension | 256, 60 (`adaptive-optics-v1`); 42, 14 (`adaptive-optics-modal14-v1`, the small version) |
| Differentiable | yes, plant and twin |
| Validation level | V2 for the telescope simulator; the twin was compared with slopes recorded on the sky. No controller here has run on a telescope |

```python
import physical_gym as pg

rule = pg.baselines("adaptive-optics-modal14-v1")["rule"]      # also "random", "integrator", "lqg", "wiener", "twin_mpc"
s = pg.evaluate("adaptive-optics-modal14-v1", rule, seed=1000, episodes=16)
print(s["return_mean"])
```

Report `adaptive-optics-v1` for the full mirror. Use `adaptive-optics-modal14-v1` to test a learner with fewer modes.
The smaller task leaves more modes uncontrolled. [Result files](adaptive_optics/) cover both tasks.

## Task

An 8 m telescope looks at a star. Behind it, 68 lenslets measure the slope of the wave that the mirror has left over, once per frame. The policy reads them and moves
the mirror; the new command acts one frame later, plus a hidden extra delay. In every episode the winds, the strength of the turbulence, the
noise and the small errors of the mirror are different. A good policy keeps the residual wavefront small, and for that it has to look ahead:
the pattern has moved on by the time the mirror does.

## Action

Pass a flat action vector in the order below. The names are space metadata.

| Name | Range | Unit | Meaning |
|---|---|---|---|
| `electrode_0` to `electrode_59` | -1 to 1 | 1 | increment of the command of one electrode, 1 = 0.2 of its stroke per frame |
| `mode_0` to `mode_13` (small version) | -1 to 1 | 1 | increment along one mirror mode, 1 = half the turbulent rms of that mode |

`command = clip(0.99 * command + increment, -1, 1)`. In the small task the scaled modal increments are mapped to 60 electrodes before clipping. The factor 0.99 is a leak, as in the mirror computers of telescopes.

## Observation

| Name | Unit | Sampling, delay, noise | Meaning |
|---|---|---|---|
| `slope_x0` to `slope_y67` | pixels of 0.5 arcsec | every step; white noise 0.03 to 0.09 px, different in every episode | mean slope of the residual wave over each lenslet, tip and tilt removed |
| `command_0` to `command_59` | stroke | exact | last command |
| `previous_command_0` to `previous_command_59` | stroke | exact | the command before |

The observation is a vector. It lists x slopes, y slopes, the last command and the previous command in that order.
The smaller task uses 14 amplitudes in µm per group. The groups are `residual_mode_`, `command_mode_` and `previous_command_mode_`.
Inspect `env.observation_space(params).names` for the full order.

Hidden from the policy: the wavefront itself, the turbulence strength r0 and outer scale, three winds with gusts, the read noise, the extra delay, the
gain error of every electrode and a shift of the mirror. `obs="sensors_ideal"` removes read noise. The twin keeps its slow random slope error when enabled.
`obs="full"` also adds r0, wind, read noise level, delay and current modal amplitudes.
The plant includes the amplitudes when the next command acts. The twin gives their conditional mean one frame ahead.

## Reward and constraints

| Term | Weight | Unit | Source of the weight |
|---|---|---|---|
| `wavefront_rad2` | 1 | rad² | mean square residual wavefront over the pupil at 2.2 um, tip and tilt removed; the quantity that sets the sharpness of the image |

The default reward is minus this term. It uses the simulated wavefront.
With `pg.make(..., reward="strehl")`, the reward is on-axis intensity relative to a perfect telescope.
With `reward="slopes"`, it is minus the mean square measured slope.
`info["costs"]` includes `wavefront_rad2`, `strehl_loss` and `slope_px2`. The Strehl reward equals `1 - strehl_loss`.
Both `slope_px2` and `sensor_range` use the 136 slopes before modal projection, with read noise only on the sensor path (including belief).

Constraints in `info["violations"]`: `stroke` (an electrode was asked beyond its limit; it counts as asked, the mirror gets the clipped command) and `sensor_range` (a slope beyond
2 px, where the spot leaves its field). They are reported and not part of the reward.

Episodes truncate at the time limit. Scores sum undiscounted rewards. The pair discount is 0.99 (`env.core.gamma`).
It matches the leaky command's 100-frame memory. The alternative is 0.97 (`env.core.gamma_alternative`).

## Physics

- **Turbulence**: three layers of von Karman turbulence that drift with their own winds. Plant: periodic phase screens of 115 m, moved with bicubic
  interpolation.
- **Sensor**: mean gradient of the wave over each lenslet plus read noise.
- **Mirror**: 60 shapes recovered from the interaction matrix that was measured on telescope UT1 of the VLT, times the command.
- **Image**: Strehl ratio at 2.2 um from the phase over the pupil.

Equations, their sources and what has none: [sources](adaptive_optics/sources.md). In short: Jolissaint 2010 (arXiv:1009.1581) and Tokovinin 2007 (arXiv:0704.0470) for the spectrum, Doelman 2019 (arXiv:1906.03128) for the
drift, Ono et al. 2018 (arXiv:1806.07938) for slopes and minimum-variance reconstruction, Gilles 2005 for pseudo-open-loop control. The shapes of the mirror
are our own reconstruction from the interaction matrix; no source gives them.

The simulator steps use float32. Setup also uses NumPy double precision. Simulator matrix products request full precision.
The estimator follows JAX's setting: with the default, in a batch on a GPU, it states the standard deviation of the wavefront up to 0.6 % too low, and returns change by less than 0.01 %.
The scores in the tables were made at full precision. To request this precision set `jax.config.update("jax_default_matmul_precision", "float32")`. The default was
used for choosing the numbers inside the estimator.

## Validation card

| Compared with | Quantity | Error | Tolerance set beforehand | Result file |
|---|---|---|---|---|
| HCIPy 0.7.1 (independent program) with its own turbulence, mirror and loop and a geometric sensor, 3 closed loops | Strehl ratio; residual and uncorrected wavefront; slope spectra to 100 Hz | **14 of 15 pass**; the uncorrected wavefront is 14 % too small in one case | Strehl 0.04, wavefront 10 %, spectra x1.5 | `v2_hcipy_r2.json` |
| HCIPy with a diffractive sensor (first round) | the same | **failed, 9 of 15**: slope power above 10 Hz is too low, down to a few percent above 100 Hz | the same | `v2_hcipy.json` |
| Slopes recorded on three VLT telescopes, at lenslets hidden from the twin | error of the reconstructed slope | 0.163 px, best baseline 0.177 px (difference 0.0134 [0.0109, 0.0158]); the 90 % interval covers 90.0 % | difference above 0 | `twin_eval.json` |
| The original double-precision simulator, 6 telescopes, 3 controllers | residual wavefront; Strehl ratio | below 0.5 nm of 190 to 240 nm; below 0.001 | none | `env_vs_plant.json` |
| Central differences, return of 20 steps, 32 bit | action gradient | Best relative error across the tested step sizes in each case was below 1e-6 for wavefront, 2e-6 for slopes and 2e-4 for Strehl | none | `env_gradient.json` |

The second round against HCIPy, case by case:

| Case | Strehl ratio, here / HCIPy | Residual wavefront, nm | Uncorrected wavefront, nm |
|---|---|---|---|
| like UT1 | 0.600 / 0.597 | 252 / 253 | 720 / 840 |
| fast jet | 0.441 / 0.438 | 319 / 322 | 851 / 875 |
| calm good | 0.744 / 0.749 | 191 / 189 | 560 / 591 |

The V2 comparison passed 14 of 15 checks with a geometric sensor and 9 of 15 with a diffractive sensor.
The geometric case missed the tolerance for the uncorrected wavefront in the UT1 case.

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
| Turbulence strength, scale and speed | r0 0.10 to 0.20 m, outer scales at bin centres between 15 and 30 m, winds 0.5 to 38 m/s | prior around r0 0.14 m and 22 m | chosen values |

The full list is `pg.mismatch("adaptive-optics-v1")`. `pg.make("adaptive-optics-v1", mismatch="registered")` removes the two assumed rows.

## State reconstruction

```python
import jax, physical_gym as pg

env, params = pg.make("adaptive-optics-modal14-v1", obs="belief")
obs, state = env.reset(jax.random.PRNGKey(0), params)
print(obs["belief_mean"].shape, obs["belief_std"].shape)              # (28,) each, now and ahead
print(obs["belief_param_mean"].shape, obs["belief_param_std"].shape)  # (6,) each, r0, wind x/y/speed, read noise, latency
```

The filter estimates modal amplitudes now and when the next command acts. It also reports r0, wind, read noise and delay.
The 14-mode fit keeps most atmospheric parameters close to the prior. Delay updates separately.
The filter refits on readings 50, 100, 200, 400 and 700. Reset counts as reading 1. Outer scale stays fixed.
[Isolation tests](../../tests/test_adaptive_optics.py) replay the same readings with different hidden data.

Its settings (length of the memory, weight of the prior) were chosen on episodes of the twin by a rule written down before the run
(`env_estimator_choice.json`). Repeating that choice with every plant sealed gave the same numbers. One
choice did look at the plant: the first way of estimating the delay was replaced after its bias had been seen on plant episodes; no number was fitted to them.
The twin uses nominal r0 0.14 m, outer scale 22 m and read noise 0.03 px. The estimator converts prior weights to initial physical estimates. See `prior_centre` in `env_estimator.json`.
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

Errors on 128 plant episodes of a development key with the loop closed by `rule`, frames 700 to 1000 (`env_estimator.json`). Bold: the 90 % interval covers less than 80 %. The prior centre is what the estimator says before its first fit.

| Wavefront along the mirror modes, rms error in nm | This estimator | Last frame alone, no twin | 90 % interval covers |
|---|---|---|---|
| 60 electrodes, now | 96 | 125 | 89 % |
| 60 electrodes, when the next command acts | 101 | 125 | 89 % |
| 14 modes, now | 60 | 81 | 97 % |
| 14 modes, when the next command acts | 65 | 81 | 96 % |

| Parameter | 60 electrodes: rms error (bias) | 90 % interval covers | 14 modes: rms error (bias) | covers | Error of the prior centre |
|---|---|---|---|---|---|
| r0, m | 0.0092 (−0.00063) | 92 % | 0.034 (−0.018) | **79 %** | 0.034 |
| mean wind x, m/s | 1.1 (+0.049) | 84 % | 7 (+0.4) | **63 %** | 7 |
| mean wind y, m/s | 0.99 (+0.15) | 93 % | 6.7 (+0.27) | **70 %** | 6.7 |
| mean wind speed, m/s | 2.8 (+2.4) | **79 %** | 3.7 (−0.68) | **77 %** | 3.7 |
| read noise, px | 0.02 (−0.02) | **0 %** | 0.025 (−0.019) | **56 %** | 0.025 |
| extra delay, frames | 0.096 (−0.09) | 100 % | 0.14 (−0.13) | 99 % | 0.59 |


- The 90% wavefront intervals cover 89% of full-mirror cases and 96% to 97% in the small task.
- The read noise estimate is low. Its interval misses every full-mirror case in this sample.
- Wind speed is biased high on the full mirror and low on the small task. Both delay estimates are low.
- The 14-mode fit strongly favours the prior for r0, wind and read noise.
  Inspect field descriptions with `[(f.name, f.description) for f in pg.core.make("adaptive-optics-v1").estimator().fields]`.
- In one of 640 fits on the twin the 32-bit factorisation failed. The estimator then keeps its previous fit and does not return NaN.

On a GPU the reconstruction differs by rounding from the version behind the scores: 99 % of the values by less than 5 % of the stated error, the largest by a third of it.
Plant, twin, the rules and LQG give the same bits. The actions of `twin_mpc` differ slightly from frame 50 on, after the first refit of the estimator: by at most about 0.006 in the 60 frames compared.

How estimators plug in: [state_reconstruction.md](../state_reconstruction.md).

## Baselines

The next tables use 512 plant episodes with development key 2102 (`env_baselines.json`). Higher returns are better.
The standard tuning search used 36 settings and 4,608,000 steps (`env_tuning36.json`).
‡ marks a larger search with 180 settings (`env_baseline_tuning.json`).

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
| *reference, not ranked: is told the future wavefront* | −318 [−328, −309] | −569 | 198 | 0.733 | +91.0 [+88.7, +93.2] | 896,000 |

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
| *reference, not ranked: is told the future wavefront* | −885 [−911, −858] | −1,596 | 329 | 0.436 | +28.3 [+27.5, +29.2] | 896,000 |

On the same episodes `twin_mpc` gains +3.1 [+2.9, +3.3] over `rule_more_tuning`; the reference is a further +25.2 [+24.5, +25.9] above it.


- `rule` removes the mirror contribution from the slopes, estimates the wavefront and moves partway towards a correction.
  Use `rule_more_tuning` to check how much extra tuning changes the comparison.
- `twin_mpc` predicts the wavefront when the command will act. Its default settings came from the twin.
- The reference receives future wavefront and mirror errors. It plans one frame at a time, so a better policy may exist.
  The tuning run chose its weight from seven candidates.

**Other predictors.** A separate comparison used 512 development episodes with seed 52014 (`env_linear_predictors.json`). The README uses this set.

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

- *Fixed predictor*: a Wiener filter for the average atmosphere of the twin; it does not identify the atmosphere of the episode. With its settings from the plant it is `pg.baselines("adaptive-optics-v1")["wiener"]`. *LQG*: a steady-state Kalman
  filter on a second-order model of the slopes. With its settings from the twin it is `pg.baselines("adaptive-optics-v1")["lqg"]`, and a learner can start from it:
  `pg.learn("adaptive-optics-v1", "shac", on="lqg", steps=1_000_000)`.
- Of the sensor-only controllers in this comparison, `twin_mpc` has the highest mean return. With 14 modes the twin-tuned LQG scores below the rule.
- Each search had 36 settings. For these two, 24 were fixed before the first run and 12 were drawn around the best five of them.
- The last reference also enforces stroke and increment limits. The first tables use a different implementation.

**PPO on 14 mirror modes.** The tuned runs are being repeated after the [correction of PPO](../../CHANGELOG.md); their numbers follow. `python scripts/train_ppo_adaptive_optics.py` trains with the tuned settings and a shorter budget.

### Speed

Speed of the environment alone, million steps per second on one GPU: 32 bit, without a policy, all commands zero, with auto-reset (`env_throughput_h100.json`, `env_throughput_l40s.json`,
`env_throughput_rtx4090.json`). Every observation, reward and end flag is used, so the compiler leaves none out. Median of 5 timings; no other program was on the card.

| GPU | Environment | 256 at once | 1,024 at once | 4,096 at once | 16,384 at once |
|---|---|---|---|---|---|
| H100 | `adaptive-optics-v1` | 1.41 | 2.28 | 2.91 | 3.29 |
| H100 | `adaptive-optics-twin-v1` | 1.26 | 2.33 | 2.88 | 3.47 |
| H100 | `adaptive-optics-modal14-v1` | 1.36 | 2.26 | 2.92 | 3.30 |
| H100 | `adaptive-optics-modal14-twin-v1` | 1.24 | 2.32 | 2.88 | 3.47 |
| L40S | `adaptive-optics-v1` | 1.29 | 1.25 | 0.96 | 1.00 |
| L40S | `adaptive-optics-twin-v1` | 1.16 | 2.06 | 1.47 | 1.49 |
| L40S | `adaptive-optics-modal14-v1` | 1.28 | 1.25 | 0.97 | 1.00 |
| L40S | `adaptive-optics-modal14-twin-v1` | 1.14 | 2.05 | 1.48 | 1.50 |
| RTX 4090 | `adaptive-optics-v1` | 1.35 | 1.41 | 1.24 | 1.29 |
| RTX 4090 | `adaptive-optics-twin-v1` | 1.26 | 2.21 | 1.64 | 1.84 |
| RTX 4090 | `adaptive-optics-modal14-v1` | 1.32 | 1.41 | 1.25 | 1.30 |
| RTX 4090 | `adaptive-optics-modal14-twin-v1` | 1.23 | 2.21 | 1.65 | 1.84 |

The H100 gains up to 16,384 episodes at once; the L40S and the RTX 4090 are slower at 4,096 than at 1,024. The state reconstruction (`obs="belief"`) costs, in the same run:

| GPU | Environment | At once | `sensors`, million steps/s | `belief`, million steps/s | Ratio |
|---|---|---|---|---|---|
| H100 | `adaptive-optics-v1` | 256 | 1.41 | 0.227 | 6.2 |
| H100 | `adaptive-optics-v1` | 1,024 | 2.28 | 0.254 | 9.0 |
| H100 | `adaptive-optics-modal14-v1` | 256 | 1.36 | 0.672 | 2.0 |
| H100 | `adaptive-optics-modal14-v1` | 1,024 | 2.26 | 1.026 | 2.2 |
| H100 | `adaptive-optics-modal14-v1` | 4,096 | 2.92 | 1.239 | 2.4 |
| L40S | `adaptive-optics-v1` | 256 | 1.29 | 0.076 | 17.0 |
| L40S | `adaptive-optics-v1` | 1,024 | 1.25 | 0.077 | 16.1 |
| L40S | `adaptive-optics-modal14-v1` | 256 | 1.28 | 0.678 | 1.9 |
| L40S | `adaptive-optics-modal14-v1` | 1,024 | 1.25 | 0.537 | 2.3 |
| L40S | `adaptive-optics-modal14-v1` | 4,096 | 0.97 | 0.487 | 2.0 |
| RTX 4090 | `adaptive-optics-v1` | 256 | 1.35 | 0.101 | 13.4 |
| RTX 4090 | `adaptive-optics-v1` | 1,024 | 1.41 | 0.104 | 13.6 |
| RTX 4090 | `adaptive-optics-modal14-v1` | 256 | 1.32 | 0.671 | 2.0 |
| RTX 4090 | `adaptive-optics-modal14-v1` | 1,024 | 1.41 | 0.634 | 2.2 |
| RTX 4090 | `adaptive-optics-modal14-v1` | 4,096 | 1.25 | 0.617 | 2.0 |

With 60 electrodes the reconstruction sets the speed, not the telescope: every frame multiplies a record of eight frames of 136 slopes, and every new fit solves a dense system.
To measure your card: `python scripts/measure_speed.py --env adaptive-optics-v1 --num-envs 256 1024`. It times in the same way but draws random commands, where the tables hold them at zero.

## Known limitations

- **All recordings are from one night, the same 30 seconds and one star**, on four telescopes.
- **On the recorded turbulence prediction gains almost nothing**: when the telemetry is replayed, the original predictive controller lowers the residual slope by 0.8 %.
  Larger gains exist on synthetic telescopes only.
- The sensor is geometric: no diffraction, no photon noise model, too little power above 10 Hz.
- No mask for the light: 28 of the 68 lenslets lie partly outside the pupil, 24 at its edge and 4 at the central hole, and the sensor still averages the slope over the whole lenslet. What this does to the scores was not measured.
- Extra delay and mirror shift are assumptions, not measurements of this instrument.
- The commands are assumed to arrive on time. The time `twin_mpc` needs for one telescope was not measured; 500 Hz leaves 2 ms.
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

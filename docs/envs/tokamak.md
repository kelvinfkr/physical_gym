# Tokamak (`tokamak-v2`, `tokamak-lsn-v2` and their twins)

*Hold a hot ring of plasma in place with 18 magnets, 10,000 times a second. An elongated plasma is unstable: without feedback it moves up or down and is lost
within tens of milliseconds. No instrument shows its boundary; it is computed from magnetic measurements at the wall.*

| | |
|---|---|
| Control interval, episode length | 0.1 ms; 2000 steps (0.2 s), shorter if the plasma is lost |
| Observation, action dimension | 114, 18 |
| Differentiable | yes, plant and twin, forward and reverse mode |
| Validation level | **V1**. Four comparisons with independent programs, none passed. In the last one 85 of 92 items are within tolerance; one equilibrium of twelve fails in all 7 of its items |

```python
import physical_gym as pg

lqg = pg.baselines("tokamak-v2")["lqg"]      # also "random", "rule", "rule_over_cap", "twin_mpc"
s = pg.evaluate("tokamak-v2", lqg, episodes=8)
print(s["return_mean"], s["violation_rate"])      # the rate is a dictionary, one entry per limit
```

`tokamak-v2` is a plasma that leans on the wall ("limited"). `tokamak-lsn-v2` is diverted, with its lower end drawn out to an X-point ("lower single null"): it grows
unstable about four times faster and one coil runs at 92 % of its limit. The result files named below are in [`docs/envs/tokamak/`](tokamak/).

## Task

A plasma of 250 kA in a compact, strongly shaped machine (major radius 0.88 m, field 1.43 T). Once per period the policy reads the magnetic diagnostics and sets the voltages of all coil supplies. A
good episode keeps the plasma boundary on its target points and the plasma current at 250 kA, stays inside the coil-current limits, and never loses the plasma. Resistances and profiles differ from
episode to episode, and the profiles drift during the episode.

The size and field are those of a machine of the TCV class. The coordinates of coils, vessel and sensors are our own design; they are **not** those of TCV or any other machine.

## Action

| Name | Range | Unit | Meaning |
|---|---|---|---|
| `OH` | -1 to 1 | 1 | voltage of the central solenoid, as a fraction of the supply limit |
| `E1` to `E8` | -1 to 1 | 1 | inner column of shaping coils, top to bottom |
| `F1` to `F8` | -1 to 1 | 1 | outer column of shaping coils, top to bottom |
| `G` | -1 to 1 | 1 | fast coil pair inside the vessel, up-down antisymmetric, for the vertical position |

The limits in volts per turn are in `env.action_space(params).meta`. Zero action means zero volts: the coil currents then decay.

## Observation

| Name | Unit | Sampling, delay, noise (standard deviation) | Meaning |
|---|---|---|---|
| `magnetics`: `Bp0` to `Bp37` | T | every step, one step late, 0.5 mT | poloidal field along the vessel wall |
| `magnetics`: `FL0` to `FL37` | Wb | the same, 0.2 mWb | poloidal flux loops at the same places |
| `magnetics`: `I_OH` to `I_G` | A (ampere-turns) | the same, 100 A | coil currents |
| `magnetics`: `Ip` | A | the same, 500 A | plasma current |
| `v_last` | 1 | exact | last action |
| `time` | 1 | exact | share of the episode that has passed |

Hidden from the policy: position and shape of the plasma, the distances to the target points, the currents in the vessel wall, the current profile and its drift, the resistances of plasma and vessel.
`obs="belief"` adds the reconstructed state. `obs_level="full"` shows the true state and is a reference (sees the true state), not a setting to report.

## Reward and constraints

| Term | Weight | Unit | Source of the weight |
|---|---|---|---|
| `gap_cm` | 1 | cm | mean distance of the boundary from the target points; chosen |
| `ip_pct` | 0.5 | % | deviation of the plasma current from 250 kA; chosen |
| `overcurrent` | 10 | 1 | sum over the coils of the relative excess over the current limit; chosen |
| `lost_plasma` | 20 for every step that remains | 1 | charged at once when the plasma is lost; losing it early does not pay as long as a period costs less than 20; chosen |

The reward is minus the sum of the four. The gap is not measured by any instrument. Constraints in `info["violations"]`: `plasma_lost` and `coil_overcurrent`. The plasma counts as lost if its axis is more than 15 cm
from the design height or leaves 0.70 to 1.05 m in radius, if the plasma current is off by more than half, or if no equilibrium is found. The score is undiscounted. Learners use `env.gamma` = 0.9995,
one episode; `env.gamma_alternative` = 0.998.

## Physics

- **Equilibrium.** The plasma is quasi-static: at every instant it satisfies the Grad-Shafranov force balance with a free boundary, set by the wall or by an X-point. The current density is
  proportional to `(beta0 R/R0 + (1 - beta0) R0/R) (1 - psiN^alpha_m)^alpha_n` inside the boundary, on a grid of 33 x 65 points.
- **Circuits.** 18 coils and 64 bands of the vessel wall obey `d/dt (M I + M_p J) + R I = V`, with all mutual inductances from the field of circular rings. Implicit Euler, 0.1 ms.
- **Plasma current.** The flux linked by the plasma falls at the rate `R_p I_p`.
- **Drift.** `beta0` (pressure) and `alpha_n` (peaking) follow first-order random processes with 20 and 100 ms.

The vertical instability is not put in by hand; it follows from these equations and the shape of the field. Not modelled: temperature, density and their transport, heating, power-supply dynamics
beyond a voltage limit, three-dimensional structures, disruptions after the loss of control.

## Validation card

| Compared with | Quantity | Error | Tolerance set beforehand | Result file |
|---|---|---|---|---|
| FreeGSNKE 4.0.0 (independent program), 8 new equilibria, 5 diverted and 3 limited | axis, boundary, X-point, flux, beta_p, l_i | all 53 items within tolerance; axis at most 0.35 mm, boundary at most 1.34 mm rms | 5 mm, 5 mm rms, 10 mm, 3 %, 5 %, 5 % | `compare_freegsnke.json` |
| the same | vertical growth rate | 7 of 8 within tolerance, -5.8 to +16.0 %. **Not passed: equilibrium L5 (diverted), 92.1 here against 118.7 per second, +28.9 %** | 20 % for every equilibrium | the same |
| FreeGSNKE 4.0.0, fourth and last comparison, 12 more equilibria, 8 diverted and 4 limited, with a finer model: 49 x 97 points, boundary cells filled in fractions | the same quantities and the growth rate | 85 of 92 items within tolerance. 11 equilibria pass in every item: axis at most 0.33 mm, boundary 1.42 mm rms, growth rate -2.7 to +15.7 %. **Not passed: T4 (limited), all 7 items; growth rate 192 here against 704 per second, +267 %** | the same | `compare_freegsnke_4.json` |
| FreeGS 0.8.2, one diverted equilibrium, three grids | magnetic axis | **not passed: 5.16 mm** on the finest grids | 5 mm | `compare_freegs.json` |
| the same | boundary, X-point, flux, beta_p, l_i | all within tolerance; boundary 4.68 mm rms | as above | the same |
| Biot-Savart integral, inductance of a round wire | ring field, self-inductance | below 1e-6 and 0.5 % | the same, in the test | `tests/test_tokamak.py` |
| Conservation: no resistance, no voltage | flux linked by plasma and conductors over 20 steps | below 1e-9 Wb | the same, in the test | `tests/test_tokamak.py` |
| Central differences, 3 to 30 steps | derivative of the return along one direction | 0.1 to 2 % with the better of two step sizes | none | `gradient.json` |

Growth-rate differences are FreeGSNKE / this model - 1. The tolerances were not changed after the runs. For L5 a grid of 65 x 129 points brings the growth rate to 115.7 per second, so the coarse grid is the likely
cause; this was looked at after the result was known and does not count as a pass. FreeGSNKE descends from FreeGS, so the two are not independent of each other.
Four comparisons were made and none was passed. In the first two the magnetic axis was outside its tolerance, and in the second the way of reading the growth rate was chosen after the reference values
were known. The third is the one with 8 equilibria above (60 of 61 items). The fourth was declared the last one before it ran. Its finer grid is not the one of the environment, which keeps 33 x 65 points.
Looked at after the result was known, so not a pass: for the coil currents of T4 the equation has two equilibria, and the two programs were at different ones. T1, T2 and C3, a case
of the third comparison, have a second equilibrium, too; for C3 it is there on the 33 x 65 grid of the environment as well. For the default equilibrium of `tokamak-v2` we found none from 12 starting shapes;
three of them led to a degenerate plasma of 0.01 m3, which we did not count. For `tokamak-lsn-v2` this was not examined. Validation level: **V1**. Not validated: anything against measurements of a real tokamak. Do not read results as predictions for one.

## Plant and twin

| What differs | Plant | Twin | Source |
|---|---|---|---|
| Current profile (structural) | exponent `alpha_m` uniform in 1.4 to 1.8 per episode | fixed at 2.0, outside that range | chosen |
| Vessel resistance | nominal x 1.25 (log-sd 0.10), outer wall a further x 1.30 | nominal x 1.0 (log-sd 0.30) | chosen; ports and bellows raise it above a closed shell |
| Plasma resistance | median 3.0 micro-ohm (log-sd 0.3) | median 4.0 micro-ohm (log-sd 0.5) | chosen |
| Drift of `beta0` / `alpha_n` | sd 0.08 in 20 ms / 0.15 in 100 ms | sd 0.10 in 30 ms / 0.20 in 60 ms | chosen |
| Equilibrium solver | 40 relaxed Picard sweeps | 8 accelerated sweeps, closer to convergence | numerical; growth rate of the diverted plasma about 4 % higher |

The values were fixed before any controller was compared. The same list in code: `pg.mismatch("tokamak-v2")`.

## State reconstruction

```python
import jax, physical_gym as pg

env, params = pg.make("tokamak-v2", obs="belief")
obs, state = env.reset(jax.random.PRNGKey(0), params)
print(obs["belief_mean"].shape, obs["belief_std"].shape)
```

The estimator reconstructs the equilibrium from the latest readings and feeds it to an observer built on the linearised twin. It is fitted on twin discharges only and sees nothing but readings and actions; a test replaces
every hidden quantity of the plant and finds the belief unchanged to the last bit. Errors on the plant after the first 20 periods, development episodes, nine kinds of control plus `twin_mpc` (`estimator_development.json`):

| Quantity | Limited: rms error | 90 % interval covers | Diverted: rms error | covers |
|---|---|---|---|---|
| Boundary at the target points | 0.65 mm | 93 % | 0.47 mm | 88 % |
| Magnetic axis, radius / height | 0.48 / 0.15 mm | 81 / 90 % | 0.40 / 0.39 mm | 91 / 92 % |
| Plasma current | 0.66 kA | 98 % | 0.54 kA | 93 % |
| Poloidal beta | 0.0098 | 90 % | 0.013 | 81 % |
| Plasma resistance | 1.1 micro-ohm | **55 %** | 1.6 micro-ohm | 81 % |

- Do not rely on the plasma resistance, nor on `beta0` and `beta_p` in the first 20 periods. `estimator.unreliable` lists such quantities with the condition.
- The reported standard deviations depend on the time since the start only. They hold for the controllers above; if a policy lets the plasma wander, the errors are larger than stated.
- For the diverted plasma under the two rules, only the time before the boundary error reached 3 cm is counted, 19 to 37 % of the samples.

## Baselines

**Development scores**: 128 episodes that were used while these controllers were being built, the same for every row (`baselines_development.json`). They are not benchmark results. Closer to 0 is better.

| Policy | `tokamak-v2`: return [95 % interval] | Mean gap | Steps over a coil limit | `tokamak-lsn-v2`: return [95 % interval] | Mean gap | Steps over a coil limit |
|---|---|---|---|---|---|---|
| `rule` | -1337 [-1350, -1324] | 0.27 cm | 0 % | -6329 [-6540, -6129] | 0.78 cm | 35 % |
| `rule_over_cap` ‡ | -1160 [-1169, -1150] | 0.23 cm | 0 % | -2126 [-2164, -2089] | 0.75 cm | 2.4 % |
| `lqg` ‡ | -561 [-566, -556] | 0.12 cm | 0 % | -437 [-443, -432] | 0.09 cm | 0.65 % |
| `twin_mpc` ‡ | -558 [-563, -553] | 0.11 cm | 0 % | -444 [-449, -438] | 0.09 cm | 0 % |
| `lqg` ‡, action one period late | -621 [-627, -615] | 0.12 cm | 0 % | -556 [-582, -534] | 0.11 cm | 1.7 % |
| `twin_mpc` ‡, action one period late | -609 [-615, -603] | 0.11 cm | 0 % | -538 [-545, -531] | 0.11 cm | 0 % |

No plasma was lost in any row. ‡ more tuning than the 36 settings that a learner gets.

- `rule`: loops for coil currents, plasma current and position, and shape control on the reconstructed boundary, as used on machines of this class. Best of 36 settings on full twin episodes; its structure came from about 60 trials by hand on the twin.
- `rule_over_cap` ‡: the same with two extensions, 72 settings and about 60 trials by hand on the twin.
- `lqg` ‡: linear-quadratic feedback on the state of the estimator, 384 settings per shape on the twin. The range of the search for the limited plasma came from about 50 settings tried on the plant (at most 1.1 million steps); the search for the diverted plasma started from its result.
- `twin_mpc` ‡: predictive control on the same linear model over 60 periods, with the reward of the environment and the coil limits; 60 settings per shape on the twin, and the tuning of `lqg` for the cost beyond the horizon.

A method that beats `rule` alone has shown little here: compare it with `lqg` and `twin_mpc`. Computing time is not charged. On an RTX 4090 the rules and `lqg` need about 0.17 ms per period and `twin_mpc` 15 to 18 ms, so
**none of them keeps up with the 0.1 ms period of a real machine** as written; the rows "one period late" show what a small lag costs.

```python
import physical_gym as pg

policy, log = pg.learn("tokamak-v2", "ppo", steps=100_000)
```

`python scripts/measure_speed.py --env tokamak-v2` measures the speed on your machine.

## Known limitations

- The grid of 33 x 65 points underestimates the growth rate of some diverted plasmas (validation card).
- Controllers and estimator are shipped for this grid and 0.1 ms. Other grids run (`grid="17x33"`) without them.
- Gradients agree with finite differences but grow with the instability: without feedback a perturbation of the limited plasma grows by a factor e in about 11 ms, and beyond about 100 steps one gradient sample is mostly noise (`gradient.json`). Differentiate through a stabilising controller or over short windows.
- Losing the plasma at once scores slightly more (-40,331) than random actions (-40,441): random actions hold it for 83 periods on average instead of 9 and pay about 25 for each of them, more than the 20 charged for a period that is lost. A policy at the start of its training is therefore not told that holding on longer is better. This may be one reason why model-free methods find this task hard; it was not tested. (`tokamak-v2`, 32 development episodes.)
- The solver of the twin has one line that the code behind the published scores did not have: a sweep whose 3 x 3 system is singular in single precision becomes an ordinary sweep. Without it 32 of 20.5 million random steps gave a derivative that is not finite, 14 of them also a plasma wrongly counted as lost. All other results are the same to the last bit; the plant does not use this solver.
- An equilibrium counts as not found when the last of the 40 sweeps still changes it by more than 0.05. In the development episodes this never happened to a controller that keeps the plasma. It ends some episodes of other policies early: solved again with 200 sweeps, 4 to 11 % of the episodes of policies trained from scratch would have lasted more than 5 further periods. Their mean return would have changed by 0.3 % at most, and no violation rate. Whether training without these early ends finds better policies was not tested.
- White noise on the actions is harmful under the rules: with a standard deviation of 0.1 the coils of `tokamak-v2` exceed their limits in 71 % of the steps under `rule` and 50 % under `rule_over_cap`. Under `lqg` they do not (`baselines_development.json`).
- On a GPU two processes can differ in the last digit and the feedback loop amplifies this. Compare over many episodes. On a CPU a run repeats bit for bit.
- The environment computes in single precision. On a CPU with JAX 0.12.2 the rounding errors are several times larger than on a GPU or with JAX 0.5.0: after 8 periods the plasma current differs from a double-precision run by up to 56 A of 250 kA, elsewhere by up to 8 A.

## Reference equilibrium

The design equilibria of the 33 x 65 grid were solved on a GPU and are stored in `physical_gym/envs/tokamak/data/reference_*_33x65.npz`, so every computer uses the same one. Solving again on a CPU changes the last digits (relative
difference about 1e-13). Other grids are solved at the first `make`, which then takes minutes. To solve one again, for `"limited"` or `"lsn"`:

```python
import numpy as np
from physical_gym.envs.tokamak.env import solve_reference

d = solve_reference(33, 65, 1e-4, "limited")
np.savez("reference_limited_33x65.npz", **{k: np.asarray(d[k], np.float64) for k in ("I", "w", "axis", "Ip", "Psi")})
```

## Sources and licences

The profile formula is that of Jeon, J. Korean Phys. Soc. 67, 843 (2015), arXiv:1503.03135. The task, magnetic control at 10 kHz with voltages as actions, follows Degrave et al., Nature 602, 414 (2022),
doi:10.1038/s41586-021-04301-9, whose machine has 19 coils and other coordinates. Ring fields and circuit equations are textbook formulas, checked numerically in the tests. The coil limits, the noise levels, the weights and the differences between plant and twin are chosen
values. FreeGS (https://github.com/freegs-plasma/freegs) and FreeGSNKE (Amorisco et al., Phys. Plasmas 31, 042517 (2024), doi:10.1063/5.0188467), both LGPL-3.0, were run for the comparison only; no code, geometry or data of theirs is included. All data
files are our own computations.

# Network environments: physics by a neural network trained on the equations (experimental)

In these models a neural network takes the place of the numerical solver of the twin, or of a part of it. It was trained on the equations of the twin, as a physics-informed neural network (PINN), and not on
solutions. Sensors, noise, reward, limits and the end of an episode are the code of the twin, so spaces and signatures are the same, and the controllers and estimators of the twin run in it unchanged.
The step can be differentiated.

| Model | Of | Registered test | Weights |
|---|---|---|---|
| `battery-fastcharge-pinn-v1` | `battery-fastcharge-v1` | [not passed](#battery) | 0.4 MB |
| `adaptive-optics-pinn-v1` | `adaptive-optics-v1` | [no limit broken, some items with too few episodes to judge](#adaptive-optics) | 0.03 MB |
| `rocket-landing-pinn-v1` | `rocket-landing-v1` | [not passed](#rocket) | 0.34 MB |
| `tokamak-pinn-v2` | `tokamak-v2` | [not passed](#tokamak) | 2.6 MB |
| `loon-balloon-pinn-v2` | `loon-balloon-v2` | [no limit broken, missed events too few to judge](#balloon) | 0.6 MB |

Get one with `pg.make("<model>")`, or train and plan in it with `pg.learn("<environment>", ..., model="<model>")`. The weights come with the package.

**Purpose: training and planning, not scoring.** Train or plan in one and score on the environment it is a model of; `evaluate` refuses the network itself.

```python
import jax, physical_gym as pg

env, params = pg.make("battery-fastcharge-pinn-v1")                       # comes with trained weights
obs, state = env.reset(jax.random.PRNGKey(0), params)

policy, log = pg.learn("battery-fastcharge-v1", "ppo", model="battery-fastcharge-pinn-v1", steps=200_000)
print(log["surrogate_steps"], log["plant_steps"])                         # steps in the network; 0 on the plant
print(pg.evaluate("battery-fastcharge-v1", policy, episodes=64)["return_mean"])
```

`model=` takes `"ppo"`, `"ppo_recurrent"`, `"sac"`, `"td3"`, `"shac"`, `"cem"`, `"mppi"` and methods of your own.

## Battery

Purpose: training and planning, not scoring. Registered tests: **not passed.** In the common test of the network environments it missed 14 of 519 charges in which the rule goes over the plating
limit (2.7 %, allowed 2 %). An earlier test, with five networks of the same recipe, failed on the accuracy of the cost (1.13 %, allowed 1 %) and on speed. Details below.

**When not to use it.** Not to save time: the twin is as fast or faster, except for gradients with few cells (1.3 times at 1,024). Not to tell whether a charge that just touches the plating limit goes over it: the network is off by about 0.3 mV
there, and the rule charges right along the limit. Not for cells outside the range in the table. It is here to study what a learner loses, or does not lose, in a learned model.

| | |
|---|---|
| Equations | one time step of 4 s of the single-particle model with electrolyte, as the twin discretises it: diffusion in both electrodes and in the electrolyte (backward Euler), two temperatures, the voltage limit of the charger, the side reactions |
| Loss | the predicted step is put into these equations; the loss is what is left over. No solved step is used |
| Input | concentrations, two temperatures, the commanded current, ten parameters of the cell; 256 × 256 hidden units |
| Output | the change of the state, the applied current, voltage, plating margin, side currents |
| Exact by construction | charge and lithium balance, total salt, current between 0 and the command |
| Training | 200,000 iterations, one seed, not selected; states from charges that the network runs itself and states written down without a simulation |
| Range | cells within 2.5 standard deviations of the twin's prior in every parameter, currents from 0 to 8 C |

### The common test

1,024 charges per case with new cells and new noise, network and twin side by side from the same starts, one RTX 4090. The network, the cases, the seeds and the limits were written down before the
test; it ran once. A limit counts as broken where the plating margin falls below 0. At most 2 % of these charges may be missed, and at most 2 % of the others reported wrongly.

| Case | Over the plating limit | Missed | False alarms | Voltage, one step | Voltage, 100 steps | Return of the twin, mean error | |
|---|---|---|---|---|---|---|---|
| the rule | 519 | 14 | 0 of 505 | 0.7 mV | 0.7 mV | -25.0, 0.12 | **not passed** |
| the rule with noise of 0.1 on the action | 901 | 13 | 1 of 123 | 0.6 mV | 0.6 mV | -26.0, 0.12 | passed |
| the rule with noise of 0.5 | 1024 | 0 | none possible | 1.1 mV | 1.2 mV | -36.7, 0.12 | passed |
| random currents | 1024 | 0 | none possible | 1.1 mV | 1.2 mV | -39.1, 0.10 | passed |

- The 14 missed charges went over the limit by 0.01 to 0.29 mV.
- Voltage: 95 % of the errors are smaller than the number given, which is at most 1.2 mV: over all four cases and 1, 10 and 100 steps from the same start.
- The gradient of the return over 8 steps points the same way as the twin's: cosine 0.9999 in nine cases of ten or better.
- Which charges end early, end uncharged or get too hot agreed in every case; only one got too hot and none ended uncharged, so nothing can be said about missing those.

### The earlier test

Errors of this network over whole charges, 1,024 charges per case. Here a limit counts as broken where the plating margin of the twin falls below −2 mV; missed means that the network never went
below 0 in that charge.

| Case | Charges that break the limit | Missed | False alarms | Error of the margin, RMS | Error of the cost |
|---|---|---|---|---|---|
| random current plans | 981 | 0 | 0 | 0.8 mV | 0.3 % |
| the rule, current scaled by 1 to 1.3 | 646 | 0 | 0 | 0.5 mV | 0.8 % |
| plans optimised in the network | 16, too few to judge | 0 | 0 | 0.5 mV | 0.1 % |
| a policy trained in the network, run in the twin | 25, too few to judge | 0 | 0 | not reported | not reported |
| every parameter at the edge of the range | 956 | 0 | 0 | 1.7 mV | 0.7 % |
| every parameter 1.4 times outside the range | 932 | 1 | 2 | 5.5 mV | 4.1 % |

What it did not pass:

- **Accuracy of the cost.** The rule asked for at most 1 % for the median of five training seeds. With the rule controller in closed loop the median was 1.13 %: not passed. The network that comes
  with the package happens to be better than the median there (0.8 %).
- **Outside its range.** Two of the five networks went over the line of 2 % missed violations; the five missed between 1 and 20 of 932. The network that comes with the package missed 1 of 101 charges that got too hot and reported
  22 that did not. Do not use it for cells outside the range.
- **Speed.** Alone on an RTX 4090 the network makes 0.92 times as many steps per second as the twin with 1,024 cells at once and 0.63 times with 4,096; with gradients 1.28 and 0.84 times. Training
  takes about a minute on a GPU. Forwards it never earns that back, with gradients and 1,024 cells after about 1.5 billion steps. The rule asked for 1 billion forwards or 100 million with gradients.
  (Stretches of 64 steps from new starts with random currents, median of five; not comparable with the table on the [battery page](battery_fastcharge.md), which runs 1,000 steps with restarts.)

## Adaptive optics

Purpose: training and planning, not scoring. Registered test: **no limit broken, but not everything could be judged**. 22 of 29 items passed; the other 7 had fewer than 50 episodes that could show the event, which by the rule is not a pass. A second program with 256 episodes: 12 of 21 passed, none failed, 9 could not be judged. Details below.

**When not to use it.** The twin is faster: on one RTX 4090 with 1,024 episodes at once the network takes 0.86 million steps a second and the twin 3.27 million, 3.8 times as many (2.8 times with 4,096 episodes; 2.7 and 2.4 times with the gradient with respect to the actions). This environment does not save time. The twin takes this step with an exact formula, so the network cannot be more accurate. It is here as an example of a physics-informed network for a transport equation, and to study
what a learner loses, or does not lose, in a learned model. Do not use it when `info["converged"]` is False.

| | |
|---|---|
| Equations | three layers of turbulence. Each drifts with its wind v and slowly loses its memory: ∂φ/∂t + v·∇φ = Λζ, ∂ζ/∂t + v·∇ζ = −Λ(φ + 2ζ), Λ = γ\|∇/2π\|^p. With γ = 0 this is frozen flow |
| Loss | what is left over when the network is put into these equations, for one plane wave, with the derivative in time by automatic differentiation. No solved step is used |
| Input | two numbers per plane wave: the angle 2πk·vτ by which it turns in a step and the memory γ\|k\|^p τ that it loses; 32 × 32 hidden units |
| Output | the 2 × 2 complex matrix that carries the wave over the step |
| Exact by construction | superposition, translation, no change in a step of length 0 |
| The twin's own code | random forcing, sensor and its slow error, mirror, reward. The mirror of the twin is a matrix product with a delay of one frame, so there is no equation to train on |
| Training | 200,000 iterations in 26 s on one GPU, one seed, not selected |
| Range | angles up to 2.5 and memory up to 0.6 per step, about four times what the twin uses in one frame |

Registered test against the twin with the same draws, starts, actions and random numbers, 512 episodes per case. The limits were written before the test; the test ran once.

| | Result | Limit |
|---|---|---|
| One-step error over the change in one step, median; 95th percentile | 0.0068 %; 0.0105 %, passed | 1 %; 2 % |
| Largest growth of a wave in one frame, range of one frame | 1.00012, passed | 1.0005 |
| Error over the wavefront after 1,000 frames, 95th percentile, worst of four cases | 0.33 %, passed | 10 % |
| Difference of the mean return, worst of four cases | −0.07 %, passed | ±1 % |
| Cosine with the twin's gradient over 50 frames, 5th percentile, worst of three sets of actions | 0.9999997, passed | 0.99 |
| Episodes with a missed or invented violation, worst (9 items can be judged, 7 have too few episodes) | 0 %, passed | 2 % |

One step changes the wavefront by 22 nm (median) and the network misses it by 0.0015 nm. Classical explicit steps of the same length miss it by 1.8 nm (Euler), 0.15 nm (second order) and 0.001 nm (fourth order); rounding in
the twin's formula is 0.0002 nm. Under the rule controller the error after 1, 10, 100, 300 and 1,000 frames is 0.0015, 0.012, 0.093, 0.24, 0.57 nm (median).
The twin itself is much farther from the telescope: the same rule scores −409 on the telescope and −422.5 in the twin (their draws of the atmosphere differ, too), while the network is 0.26 away from the twin.

Known faults:

- **Outside its range it fails.** At 1.5 times the range a wave can grow by a factor of 1.29 in one frame, at twice the range by 2.14. With winds and loss of memory six times faster, 268 of 512 episodes had waves outside the range and
  90 had an error above 10 % of the wavefront; in 40 the return was no longer a finite number. `info["converged"]` was False in all 268, so it missed none of the 90.
- **Nothing guarantees that a wave does not grow.** Inside the range the largest factor per frame is 1.0005. Episodes longer than 1,000 frames were not tested.
- **Limits.** Under random actions all 512 episodes broke both limits and the network missed none; in strong turbulence 246 reached the stroke of the mirror and none was missed. Under the rule controller only 9 reached the stroke and none left the range of the sensor, so there is no evidence on missed violations there.
- **What only the telescope has is missing**: gusts, wrong gains of the mirror, extra delay, misalignment. The twin does not know them either.
- During the training the products in the residual ran at the reduced default precision of the GPU; the test and the environment use full 32 bit.

## Rocket

Purpose: training and planning, not scoring. Registered test: **not passed.** 12 of the 88 items that could be judged are over their limit; 37 more had too few episodes to judge. The worst:

| Case | Event | Network | Allowed |
|---|---|---|---|
| the rule, disturbed | propellant runs out | missed in 13 of 129 episodes (10.1 %) | 2 % |
| the rule | touchdown too fast vertically | missed in 15 of 159 (9.4 %) | 5.8 % |
| the rule, disturbed | touchdown too fast sideways | reported wrongly in 16 of 185 (8.6 %) | 5.2 % |
| the rule, disturbed | landing | missed in 4 of 55 (7.3 %) | 3.8 % |
| the rule | landing | reported wrongly in 13 of 315 (4.1 %) | 3.3 % |

**When not to use it.** Not to decide whether a landing that just touches a limit is inside it. Not to tell whether the booster touches down or stops just above the deck: with little
propellant left even the lowest throttle lifts it, so a booster that stops too high climbs again, comes back and often runs its tanks dry. That is probably what lies behind the 13 missed cases (see below). Not when an
accurate and equally fast model is wanted: a classical step with four evaluations of the equations is as fast forwards with 4,096 vehicles and about seven times as accurate under the rule. Not for other vehicles: `physics=` is refused.

| | |
|---|---|
| Equations | rigid body with variable mass in six degrees of freedom, and the slosh of the oxygen, as the twin writes them: thrust, drag, normal force, cross flow, four fins, cold gas thrusters, slosh springs |
| Loss | the path that the network gives over a step is differentiated in time by automatic differentiation and put into these equations, 8 for the forces and 8 for the motion; the loss is what is left over. No solved step is used |
| Input | 57 numbers: flow in body axes, Mach number, the hidden multipliers of drag, normal force and thrust, mass properties, body rate, slosh, actuators, direction of gravity, propellant left, time since the start of the step; 256 × 256 hidden units |
| Output | 16 numbers: the mean specific force, angular acceleration and slosh acceleration from the start of the step to that time, once for the velocities and once for the positions, as a correction to their values at the start |
| Exact by construction | the start of the step, the unit quaternion |
| The twin's own code or closed form | propellant, throttle, gimbal and fins in closed form with ignition, cut-off and empty tanks at their exact times; wind, guidance, ignition logic, instruments, touchdown limits and reward are the code of the twin |
| Training | 1,500,000 iterations of 2,048 states in 12 minutes on an RTX 4090 shared with other jobs, one seed, not selected; the states are written down without a simulation |
| Range | the released vehicle; multipliers and propellant from the twin's prior; speeds up to 1,300 m/s, any attitude, body rates up to about 3 rad/s |

The network does not map a state to the next state. That would leave the start of the step, the unit quaternion and the actuators only approximately right. A network that gives the mean forces themselves,
instead of a correction, was about five times less accurate in development. The price is one evaluation of the twin's equations per step; the twin needs 20.

### The registered test

1,024 episodes per case with new vehicles, winds and noise, network and twin from the same starts with the same actions and random numbers, one RTX 4090. The network, the cases, the seeds and the limits were
written down before the test; it ran once. An event may be missed, or reported wrongly, in 2 % of the episodes concerned, plus the share in which the twin with half its time step differs from the twin.

| Case | Over the limit | Landings of the twin | Missed | False | Return, twin | Return, network | Mean difference per episode |
|---|---|---|---|---|---|---|---|
| the rule | 4 items | 709 | 3 | 13 of 315 | -12.2 | -12.1 | 0.21 |
| the rule, disturbed | 7 items | 55 | 4 | 3 of 969 | -23.2 | -23.0 | 0.42 |
| a new random action every step | 1 item | 0 | none possible | 0 of 1024 | -33.7 | -33.7 | 0.10 |
| random actions held for 2 s | none | 0 | none possible | 0 of 1024 | -34.5 | -34.5 | 0.07 |
| one random action for the whole flight | none | 0 | none possible | 0 of 1024 | -40.1 | -40.1 | 0.08 |

Error against the twin, root mean square; in brackets the twin with half its time step, which shows how exact the twin itself is:

| Case | Velocity, m/s: 0.1 s | 1 s | 10 s | 30 s | Position, m: 10 s | 30 s |
|---|---|---|---|---|---|---|
| the rule | 0.0036 (0.0022) | 0.039 (0.038) | 0.23 (0.11) | 0.27 (0.18) | 1.2 (0.72) | 4.9 (2.9) |
| the rule, disturbed | 0.0040 (0.0026) | 0.041 (0.038) | 0.22 (0.11) | 1.3 (0.31) | 1.1 (0.7) | 12 (2.8) |
| a new random action every step | 0.0031 (0.0034) | 0.029 (0.0057) | 0.5 (0.046) | 2.2 (0.26) | 1.4 (0.15) | 16 (1.7) |
| random actions held for 2 s | 0.0072 (0.0032) | 0.062 (0.021) | 0.48 (0.068) | 2.9 (0.35) | 1.8 (0.32) | 26 (2.6) |
| one random action | 0.0091 (0.0051) | 0.086 (0.015) | 2.5 (0.18) | 6.5 (1.3) | 7.8 (0.58) | 85 (8.3) |

One step for comparison: under the rule (27,426 states of development episodes) the network is off by 0.0034 m/s, the twin's own step by 0.0001 m/s, a classical step with four evaluations by 0.0005 m/s, and forces frozen at the start of the
step by 0.030 m/s. The equations of the plant, from the same state with the same multipliers, differ from the twin's by 0.15 m/s. All against 20 substeps of the twin's equations with the engine
switching at the same times, which is why the twin's own error is smaller here than in the table above. The network adds little to the
difference between twin and plant; so does the classical step.

The three moments at which the forces jump, two steps before to two steps after, development episodes:

| | States | Velocity error, 99 % and largest | Verdicts that differ |
|---|---|---|---|
| ignition | 23,467 | 0.020 and 0.054 m/s | none |
| touchdown | 14,739 | 0.013 and 0.124 m/s | touchdown 1, landing 1 |
| tanks run dry | 4,840 | 0.44 and 1.57 m/s | "tanks empty" 137, always by one step |

Gradients over 8 steps point the same way as the twin's: the cosine is 0.997 or better in nine cases of ten for every quantity and phase of flight that could be compared, and none was infinite. No start fell on the moment at which
the tanks run dry, so there is no evidence for that.

Speed, environment steps per second, alone on an RTX 4090, stretches of 64 steps with random actions, median of five:

| | 1,024 vehicles | 4,096 vehicles | with gradients, 1,024 | with gradients, 4,096 |
|---|---|---|---|---|
| twin | 2.5 million | 7.0 million | 0.069 million | 0.27 million |
| network | 6.1 million | 19.4 million | 0.65 million | 2.0 million |
| network over twin | 2.4 | 2.7 | 9.4 | 7.4 |
| classical step, four evaluations | 5.0 million | 19.3 million | 0.43 million | 1.5 million |

Most of the gain is not due to the network: it comes from the closed form for engine and actuators, which allows one long step in place of five short ones. The classical step in the last row uses the same closed form; the network
is 1.4 to 1.5 times faster than it with gradients only. The 12 minutes of training are earned back against the twin after about 8 billion steps, or 230 million with gradients (4,096 vehicles).

What the wrong verdicts look like, from 4,096 further development episodes per case, which are not part of the registered test:

- **Touchdown under the rule.** The vertical speed at touchdown differs by 0.24 m/s in the median episode and by 0.54 m/s in one of ten. 31 of 543 touchdowns above 6 m/s were missed; where the verdicts differ, the twin was typically 0.22 m/s
  from the limit. Some are not close calls: the largest distance was 4.2 m/s. Landings: 18 of 2,880 missed, 26 of 1,216 reported wrongly.
- **Propellant under disturbances.** 19 of 497 cases of empty tanks were missed. The consumption is not to blame: in 17 of the 19 the twin's booster stopped 0.5 to 7 m above the height at which the network's touched down, and climbed
  again until a tank was empty; the network's touched down, mostly at 7 to 12 m/s.
  The total propellant at the end differs by 4 kg or less in half of the landings under the rule.

Known faults:

- **Tumbling vehicles.** Under random actions errors grow fast: with one random action held, 2.5 m/s and 7.8 m after 10 s (twin with half its step 0.18 m/s and 0.58 m). When the tanks run dry in a tumble at several g,
  one step can be off by 1.6 m/s.
- **The step at which the tanks run dry** can come one step early or late. About 0.15 m/s of the difference there is the twin's own, which does not resolve the moment inside a substep of 0.02 s.
- **Slosh** is the least exact quantity: with one random action held, 0.6 m after 10 s.
- **Vehicles twice as far from nominal as the prior** were tried without being judged: after 10 s 0.33 m/s and 1.5 m; 11 of 437 landings missed and 12 of 587 reported wrongly.
- `info["converged"]` is True when the equations are met to better than half the natural size of each force at the end of the step; it does not say that the landing is right.
  `env.equation_residual(state, action, key, params)` gives the number.

## Tokamak

Purpose: training and planning, not scoring. Registered test: **not passed**. In 3 of 6 cases it missed or invented too many losses of the plasma, and the plasma in it is 21 % more unstable than it should be (allowed: 20 %). Details below.

**When not to use it.** Not for the diverted plasma: there is no network for `tokamak-lsn-v2` (`config="lsn"` is refused), because the one we trained took the unstable plasma
for a stable one. Not to certify a controller: count losses on `tokamak-v2` only. Not with strong exploration noise, and not for discharges outside the training range. Discharges
longer than 50 ms (`episode="short"`) were not tested.

| | |
|---|---|
| Equations | force balance of the plasma (Grad-Shafranov equation) with the linked flux of the coils and the vessel at every time step of 0.1 ms, in integral form as the twin solves it |
| Loss | the predicted flux goes through one sweep of the equation; the loss is how far it moves. The twin supplies the conditions, not the solutions |
| Input | 29 numbers: currents in coils and vessel seen through 24 coil combinations, linked flux, three numbers of the current profile, vessel resistance |
| Output | normalised flux on 1,897 grid cells inside the wall; branch 512 × 512 × 512, trunk 128 × 128, 128 functions |
| Not learned | circuit equations of coils and vessel, sensors, power supplies, reward, limits: the code of the twin |
| Training | 60,000 iterations in 4 minutes on one GPU, one seed; conditions from 256 discharges of the twin under the rule controller with noise 0.15 on the action and initial kicks up to 400 times the nominal one (102,400 steps of the twin), and random variations of them that nobody solved |
| Range | conditions like these; nominal resistances and nominal drift of the current profile |
| End of an episode | the twin declares a plasma lost if its solver is left with more than 5 % of the current out of place; the network is held to the same number, so a poor prediction ends the discharge |

### The registered test

| Discharges of 50 ms, 1,024 per case | Lost in truth | Missed | False losses | Allowed: missed, false | Gap error after 10 ms, RMS |
|---|---|---|---|---|---|
| noise 0.15, kicks up to 400 times | 198 | **6 (3.03 %)** | 0 (0.0 %) | 3.01 %, 2.0 % | 2.3 mm |
| kicks 400 to 1,500 times | 959 | 2 (0.2 %) | 0 (0.0 %) | 2.0 %, 2.0 % | 7.1 mm |
| noise 0.5 | 611 | **39 (6.4 %)** | **120 (29.1 %)** | 5.3 %, 12.2 % | 11.1 mm |
| no feedback, random voltages | 1007 | 1 (0.1 %) | 14 (82.4 %), too few to judge | 2.0 %, 13.8 % | 20.8 mm |
| drift of the current profile doubled | 191 | **8 (4.2 %)** | 0 (0.0 %) | 3.0 %, 2.0 % | 3.8 mm |
| vessel and plasma resistance 1.6 times | 221 | 8 (3.6 %) | 2 (0.2 %) | 3.8 %, 2.0 % | 4.7 mm |
| rule alone, nothing disturbed (not judged) | 0 | 0 (0.0 %) | 0 (0.0 %) |  | 0.3 mm |

One step from the same state: gaps 0.29 mm, plasma current 0.17 %, coil currents 2.5 A (RMS); for the twin's own solver 0.004 mm, 0.0003 % and 0.106 A. Growth rate of the vertical instability: 88 per second, 72 for the converged solver; outside the 20 % that the test allows.

In bold: over the limit. At most 2 % of the losses may be missed and at most 2 % of the other discharges reported as lost, or the share of the twin's own solver stopped after five sweeps plus 2 percentage points. "Truth" is the same
model with a solver that is run to convergence. The network, the cases, the seeds and the limits were written down before the test; it ran once, on an RTX 4090.

- **What it leaves over in the equation.** `info["picard_residual"]` was 0.0012 in the median step under the rule (development discharges) and 0.0071 with noise of 0.5 on the action; `info["converged"]`, which asks for less than 0.01 as in the twin, was
  True in every step of the first and in 68 % of the second.
- **Noise is the weak point.** With noise of 0.5 on the action it ends three in ten of the discharges that the converged solver keeps. A learner that explores that widely sees many losses that are not real.
- **The first network failed, too.** It had been trained in an earlier version of the environment, and in the same test with other seeds it declared 623 of 824 good discharges lost in the first case. We retrained in the present version and chose the best of
  four recipes on development seeds, where all four broke a limit, so we expected it to fail. Discharges with larger kicks, more noise and changed resistances in the training did not make it better there, nor did a million iterations.

- **Gradients.** Over 8 steps the gradient of the return points roughly the same way as the twin's: median cosine 0.95, but below 0.69 in one case of ten, and it is 1.4 times too long (median). For the positions of the gaps the cosine is 0.997.

A second program, with 256 other discharges per case and up to 0.5 of noise, found no item over its limit: 12 of 21 were within, 9 had too few discharges to judge. The mean return under the rule was −535 in the network and −542 in the twin,
with noise 0.5 it was −14,800 and −15,300. That does not undo the result above.

Speed, environment steps per second, alone on an RTX 4090, stretches of 64 steps with random actions, median of five:

| | 1,024 plasmas | 4,096 plasmas | with gradients, 1,024 | with gradients, 4,096 |
|---|---|---|---|---|
| twin | 0.136 million | 0.116 million | 0.065 million | 0.054 million |
| network | 1.30 million | 1.20 million | 0.47 million | 0.45 million |
| network over twin | 9.6 | 10.3 | 7.3 | 8.4 |
| the twin's solver stopped after five sweeps | 0.201 million | not measured | 0.083 million | out of memory |

The 4 minutes of training are earned back after about 36 million steps, or 18 million with gradients. No other network of the package gains as much forwards, but this one is not accurate enough to pass. The solver stopped after five
sweeps is only 1.5 times as fast as the twin, but in the test above it missed or invented far fewer losses than the network.

## Balloon

Purpose: training and planning, not scoring. Registered test: **no limit broken, missed events too few to judge.** It gave at most 1 false alarm in 1,009 flights
(allowed 2 %). But a limit was crossed in at most 15 of the 1,024 flights of a judged case, too few to say how often the network misses one: of those 15 flights with an empty battery it missed 3.

**When not to use it.** Not to save time: the twin is faster, 1.8 times with 4,096 balloons. Not to tell whether a balloon close to its burst limit survives: there one half hour can be wrong by up to 1.2 km of altitude. Not to count rare events such as an empty battery. Not for vehicles
outside the range in the table. And not to reproduce the twin number for number: the network solves the same equations more exactly than the twin's steps of ten minutes do, and most of the difference
between the two comes from those steps.

| | |
|---|---|
| Equations | half an hour of the vehicle: air in the ballonet (pump and valve behind the smoothed safety layers), heat balance of the gas, battery charge; the pressure follows from buoyancy |
| Loss | the derivative of the prediction in time, by automatic differentiation, minus the right-hand side of these equations. No step of the twin is used |
| Input | state at the start, target, sun at three moments, temperature profile, four constants of the vehicle, time; 3 × 256 hidden units |
| Output | air, gas temperature and charge at any time of the half hour; the environment reads it after 10, 20 and 30 minutes |
| Exact by construction | the state at the start; kinks where the sun rises or sets and where the reserve for the night begins |
| Code of the twin | command of the pump and battery account at the predicted states, winds and drift, sensors, reward, limits. The same flight earns the same reward in both |
| Training | 60,000 iterations of 4,096 starts, one seed; one setting of the loss chosen from two short trainings on other starts |
| Range | pressure 46 to 149 hPa, any charge, any target; vehicles drawn with 1.4 times the spread of the twin's prior; up to 2,000 km from the station |

The yardstick is the solution of the same equations of the vehicle with steps of a few seconds. Winds, battery account and reward are taken at three times per half hour, in the yardstick as in the network and the twin. The twin itself takes steps of 600 s and overshoots its target altitude with them.

### The registered test

1,024 flights of two days per case with new vehicles, winds and noise, network and twin from the same starts with the same actions and random numbers. The network, the cases, the seeds and the limits were
written down before the test; it ran once. An event may be missed, or reported wrongly, in 2 % of the flights concerned, plus the share in which the twin with 60 steps differs from the twin. Fewer than 50 flights with an event
count as too few. In brackets the same number for the twin with 60 steps in place of 3: that much is due to the time step of the twin.

| Case | Flights with an event | Missed | False alarms | Pressure, Pa: 30 min | 48 h | Position, km: 3 h | 12 h | 48 h | Return, twin | Return, network | Mean difference per flight |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the rule | 2 without superpressure | 1 (0) | 0 | 77 (77) | 98 (98) | 8.2 (8.5) | 21 (21) | 73 (75) | 30.4 | 31.0 | 4.7 (5.0) |
| the rule with noise of 0.5 on the action | 3 without superpressure | 1 (1) | 0 | 49 (48) | 87 (98) | 5.4 (5.7) | 15 (14) | 49 (50) | 18.3 | 18.4 | 2.5 (2.7) |
| random actions | 7 with an empty battery | 1 (3) | 0 | 39 (39) | 97 (105) | 5.3 (5.6) | 16 (15) | 50 (50) | 8.8 | 8.9 | 0.43 (0.52) |
| top and bottom of the band in turns | 7 with an empty battery, 1 without superpressure | 1 (4), 0 (0) | 0 | 27 (25) | 120 (101) | 5.6 (5.7) | 17 (13) | 48 (48) | 9.1 | 9.1 | 0.34 (0.40) |
| random actions, 4 to 7 % too much or too little helium | 15 with an empty battery, 1 without superpressure | 3 (7), 0 (0) | 1 | 39 (38) | 140 (136) | 6.0 (6.2) | 24 (20) | 76 (81) | 8.7 | 8.7 | 0.57 (0.62) |
| not judged: vehicles twice as far from nominal | 10 with an empty battery, 4 burst, 33 without superpressure | 2 (2), 0 (0), 2 (1) | 1 | 51 (47) | 156 (151) | 6.1 (6.1) | 25 (22) | 80 (71) | 8.1 | 8.1 | 0.48 (0.53) |

Pressure and position: root mean square of the difference from the twin.

### Against a fine solution of the vehicle

16,384 half hours, new starts drawn as in the training. Error of the pressure at the end, and what it means in altitude:

| | Half of the errors below | 90 % | 99 % | Largest |
|---|---|---|---|---|
| network | 1.6 Pa (1 m) | 8.6 Pa (6 m) | 45 Pa (33 m) | 2,398 Pa (1,195 m) |
| twin, 3 steps of 600 s | 29 Pa (19 m) | 134 Pa (88 m) | 265 Pa (165 m) | 1,255 Pa (670 m) |
| fine solution, slightly different vehicle | 12 Pa | 113 Pa | 212 Pa | 1,210 Pa |

The last row changes pump and valve by 10 % and the heat exchange with the air by 20 %: one standard deviation of the hidden errors of the device in `loon-balloon-v2`.

1,024 flights with random targets, distance from the flight with the finely solved vehicle, half of the flights and 90 % below. This is the error of the vehicle alone: the three wind samples per half hour are the same in all rows, and
what they cost is not in the table. The twin with 60 steps, winds included, is 12 km (median) from the yardstick after 48 h.

| | 12 h | 48 h |
|---|---|---|
| network | 1.3 and 4.6 km | 4.0 and 15 km |
| twin | 10 and 25 km | 27 and 72 km |
| slightly different vehicle | 14 and 44 km | 48 and 168 km |

**Gradients.** Return of 8 steps with respect to the actions, 512 starts. Against the gradient through the finely solved vehicle, with the same three wind samples, the cosine of the network is 0.998 in the median and 0.73 in the worst tenth; that of the twin is 0.57 and -1.00. Against each
other network and twin agree poorly (median 0.43; in the registered test 0.15 for the return and 0.94 for the pressure). As a model of the vehicle the network has the better gradient of the two.

Speed, environment steps per second, alone on an L40S, stretches of 64 steps with random actions, median of five:

| | 1,024 balloons | 4,096 balloons | with gradients, 1,024 | with gradients, 4,096 |
|---|---|---|---|---|
| twin | 6.7 million | 20.6 million | 0.65 million | 1.3 million |
| network | 4.5 million | 11.2 million | 0.58 million | 1.1 million |
| network over twin | 0.67 | 0.54 | 0.90 | 0.81 |

The network is slower than the twin, whose three coarse steps cost very little; the 11 minutes of training are not earned back. What it buys is a more accurate vehicle.

**A twin with five steps is the better environment.** Against a twin with 360 steps per half hour, winds and reward included; medians, position and gradient over 1,024 flights and 512 starts:

| | Position after 48 h | Cosine of the gradient, 8 steps | Pressure of the vehicle after 30 min | Million steps per second, 1,024 and 4,096 balloons | with gradients |
|---|---|---|---|---|---|
| twin, 3 steps (as released) | 26.9 km | 0.579 | 30 Pa | 6.8, 20.7 | 0.65, 1.3 |
| twin, 5 steps | 9.3 km | 0.958 | 7.7 Pa | 4.2, 12.9 | 0.41, 0.87 |
| twin, 10 steps | 4.0 km | 0.997 | 2.3 Pa | 2.2, 6.7 | 0.23, 0.46 |
| twin, 20 steps | 1.6 km | 0.999 | 1.2 Pa | 1.1, does not fit | 0.12, does not fit |
| network | 14.7 km | 0.911 | 1.6 Pa | 4.5, 11.2 | 0.58, 1.1 |

Speed as above, alone on an L40S; "does not fit": the gradient needs more memory than the card has, and the forward run was not kept either. The network asks for the wind only three times per half hour, like the released twin, and that alone costs 13.3 km.

- **As an environment the network does not pay.** Five steps of the twin are more accurate and about as fast. With gradients the network is 1.4 and 1.2 times as fast, but less accurate.
- **As a solution of the vehicle alone it is faster at the same accuracy**: about twice as fast as ten steps, which are slightly less exact, and four times as fast as twenty, which are slightly more exact. This is an upper bound: the steps of the
  twin also look up the wind each time, and a twin that does so only three times was not timed.

The number of steps is fixed in this release.

What it gets wrong:

- **Balloons close to bursting.** 21 of the 16,384 half hours were wrong by more than 200 Pa. In 18 of them the superpressure passed 2,130 Pa, where the pump is cut off and soon after the emergency valve opens; the balloons flew low, at 104 to 143 hPa, and most
  were told to go lower still. The twin is often wrong there too, by up to 1,160 Pa in the same half hours.
- **What a large error does afterwards.** In 512 flights under the rule the worst 1 % of the steps were wrong by 21 Pa or 12 m in the median, 150 m in one of a hundred of these and 287 m at most. 94 % of them were descents. The next action of the
  rule was the same in nine cases of ten. Four hours later the balloon was 1.3 km from where it would have been, in one case of ten 17 km; the return over these four hours, 2.7 on average, changed by 0.004 in the median and by 0.16 or more in one of ten.
- **Vehicles outside the range.** Drawn from twice the spread, 1 % of the half hours are wrong by more than 660 Pa.
- **`info["converged"]` is no alarm for the altitude.** It is false in 5 % of the drawn half hours, and in flights 45 times of 46 because of the battery equation, which has little to do with the pressure error.
  `env.equation_residual(state, action)` gives the number behind it.

## Train one yourself

```bash
python -m physical_gym.envs.pinn battery --out mine.npz
python -m physical_gym.envs.pinn loon --out mine_loon.npz
```

`optics`, `rocket` or `tokamak` in place of `battery` trains the other networks (26 s, 12 minutes and 4 minutes on one GPU; `loon` takes 11). `--iterations 2000` gives a poor network quickly. Use the file with `weights=`; the same in Python:

```python
import physical_gym as pg
from physical_gym.envs import pinn

pinn.save("mine.npz", "battery", *pinn.train_battery(iterations=2000))
env, params = pg.make("battery-fastcharge-pinn-v1", weights="mine.npz")
print(env.core.network)                                                   # how it was trained
```

The loss is in `physical_gym/envs/pinn/battery.py` (`residual`), the training in `battery_fit.py`, and `battery_fit.errors` compares a
network with the twin. For the balloon both are in `loon.py`. A complete small example with the pendulum is [`examples/physics_pendulum.py`](../../examples/physics_pendulum.py).

`pg.mismatch("battery-fastcharge-pinn-v1")` lists the differences between plant and twin, and the network as one more.

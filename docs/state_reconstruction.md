# Observation, state reconstruction and assimilation

An environment of this package is the whole chain an operator works with:

    real plant  ->  instruments (noise, delay, gaps)  ->  mechanistic twin assimilates  ->  state and uncertainty

```python
from physical_gym import assim
env = assim.make("toy-tank-v1", obs="sensors")   # raw instrument readings
env = assim.make("toy-tank-v1", obs="belief")    # readings + reconstructed state
env = assim.make("toy-tank-v1", obs="full")      # reference (sees the true state), not ranked
```

`obs="belief"` adds to the observation dict

| key | shape | content |
|---|---|---|
| `belief_mean`, `belief_std` | [states] | reconstructed state and its standard deviation, physical units |
| `belief_param_mean`, `belief_param_std` | [params] | slowly varying or constant unknown parameters |
| `belief_ensemble` (with `outputs=(..., "ensemble")`) | [members, fields] | the members, for planners |

`env.twin_states(state, key, n)` returns `n` full twin states drawn from the belief: planners and model-based learners
start rollouts there. The wrapper steps the inner environment with an unchanged key, so `sensors` and `belief` episodes
with the same key and actions have the same plant, disturbances and instrument noise. `BeliefEnv` goes inside
`AutoReset`; the belief then restarts with every episode.

## Attaching an estimator to an environment

Give the environment one method (parameters are the TWIN's, `None` meaning its defaults):

The signature only (a sketch, it does not run on its own):

```python
def estimator(self, params=None, **options) -> assim.BeliefEstimator
```

It must build its own twin environment; never pass the plant instance or plant parameters in. Two routes:

**1. Describe the twin, use a generic estimator.** Fill in `assim.TwinModel`:

| entry | meaning |
|---|---|
| `init(key, params, context) -> x` | one draw from the prior; `x` is any pytree, normally the twin's own env state |
| `step(x, action, w, params) -> x` | one control interval. `w` is standard normal [n_w]: process noise is explicit. Call the twin env's own transition |
| `vec(x)`, `set(x, v)` | estimated variables as a vector, and writing them back with physical bounds |
| `sensors(x, params) -> [S]` | noise-free reading of every sensor at the time of `x` |
| `fields`, `report(x, params)` | what is reported: names, units, `kind="state"` or `"param"` |
| `mean_prior(params, context) -> (x, P)` | Gaussian prior; only for the extended filter and the variational method |

plus `records(obs, t, params) -> ObsBatch`, which turns a policy observation into time-stamped records
(`assim.dense_records` for channels read together). `physical_gym/assim/toy_tank.py` is a complete example.

**2. Bring an existing assimilator.** Subclass `assim.BeliefEstimator`: `init`, `records`, `predict`, `update`,
`summary` (at least `mean` and `std`), and `ensemble` if planners need twin states. The belief is any fixed-shape pytree.

| kind of assimilator | how it fits |
|---|---|
| filter whose forecast needs the new readings (measured current, specific force) | `predict` stores the action in the belief; `update` does forecast and analysis |
| fixed gain (steady-state Kalman filter) | belief = state vector; `update` applies the gain; `std` from the stored covariance |
| windowed variational | belief = background + ring buffers of actions and records; `update` solves |
| analysis of a data set around the present (space-time interpolation) | belief = ring buffer of records; `summary` evaluates |

Information that is public before the episode (forecast, sounding, test certificate) goes through
`env.public_context(state, params)` and arrives as `init(key, params, context)`.

A sealed plant whose state cannot be wrapped: `assim.belief_policy(est, policy, env, params)` carries the belief
inside the policy and reads observations only.

## Rules

1. An estimator uses arrived records, applied actions and the twin. It has no argument for the plant's state or parameters.
2. Filtering, planning and gradients use one twin.
3. Intervals are not widened to reach a coverage target; a miss is reported as a miss.

4. Noise levels, priors and other settings of an estimator come from a published source, from the plant's readings, or from
   episodes of the twin. They are not chosen by comparing the estimate with the plant's hidden state, nor by the plant's reward
   or costs, which are computed from it. Tuning scripts must run under the guard below.

### Tuning without the plant's truth

```
python -m physical_gym.assim.blind path/to/tuning_script.py ARGS
python -m physical_gym.assim.blind --maker package.module:make_env path/to/tuning_script.py ARGS   # built without the registry
```

Every environment that is not a twin (`env.role != "twin"`) then gives its readings only. Reading its state, `belief_truth`,
`truth`, `privileged`, `frame` or an observation level that shows the state raises `PlantTruthError`; rewards and costs are NaN;
`info` is empty except for entries named with `--public-info`. Twins are untouched. In code: `with assim.no_plant_truth(): ...`
(build the environments inside the block). As a test: `assim.assert_blind_choice(tune)` runs `tune()` with and without the truth
and requires the same settings. This catches mistakes; it is no protection against code that sets out to defeat it.

### A short view of the belief

`assim.make(name, obs="belief", fields=("level",), scale=0.5)` shows the named fields only; the estimator still runs in
full. With `scale` (in the field's unit) the observation gets one bounded entry `belief_bounded` = [tanh(mean / scale),
tanh(std / scale)] instead of the physical values; without it, `belief_mean` and `belief_std`. `assim.register_view(name, view, fields,
scale)` gives such a view a name. The scale is taken from the distribution of the quantity in episodes of the twin, never from
returns or from the plant. Why bounded: see "A belief among a policy's inputs".

## Generic estimators

| class | method | checked against |
|---|---|---|
| `EnKF(analysis="serial")` | square-root ensemble filter, records one at a time, delayed records at their own time | exact posterior of a linear-Gaussian problem with delays, reordering and gaps: 1e-8 without process noise; 1/sqrt(members) with it |
| `EnKF(analysis="stochastic")` | perturbed observations, all records at once | same problem, 1/sqrt(members) |
| `EKF` | error-state extended filter; Jacobians by forward-mode differentiation of the twin; delayed records through the joint covariance with past states | same problem: 1e-6 |
| `Variational` | fixed window, weak constraint, Gauss-Newton; background carried by the extended filter; `solver="dense"` or matrix-free `"adjoint"` (reverse mode through the twin) | same problem: 1e-6, both solvers |

The reference posterior is obtained by conditioning the joint Gaussian of the whole trajectory and shares no code with
the filters (`assim/linear_gaussian.py`, `tests/test_assim_exact.py`).

Which one: `EnKF` needs no derivative and copes with clipping and thresholds, at the price of sampling error (few
members bias weakly observed parameters and shrink their spread). `EKF` is cheap for a handful of variables and a smooth
twin. `Variational` handles stronger nonlinearity and late records, and costs the most. The last two need a finite derivative
everywhere the estimate can go (an empty tank, `sqrt(0)`, does not have one).

## Scoring and isolation, one call each

A sketch: `plant`, `params`, `est`, `policy`, `key` and the parts written `...` are yours to fill in. Complete calls are in
`tests/test_assim_evaluate.py`.

```python
r = assim.evaluate_reconstruction(plant, params, est, policy, key, num_envs=1024, num_steps=200,
                                  sample_params=..., truth=..., hold=..., warmup=0)
print(r["table"])                        # RMSE, gain over last reading and ridge, 90 % coverage with interval
assim.assert_isolated(plant, params, est, policy)
```

`truth(state, params)` returns the true value of every field (or define `env.belief_truth`), `hold(obs)` the latest reading
of each field with NaN where nothing reads it (or `env.belief_hold`). The ridge baseline is trained on separate episodes with
true labels, which no real plant provides, so losing to it is not a failure of the filter by itself; it is reported either way.

`check_isolation` replays one recorded stream inside an environment whose hidden state and parameters are the true ones, NaN,
and random numbers, and requires bit-identical beliefs; it also checks that later readings cannot change earlier beliefs, that
readings do matter, and that the estimator holds no reference to the plant object. `tests/test_assim_evaluate.py` confirms that
deliberate leaks are caught.

Rewards and `info` are computed from the hidden state, so a policy may not read them while it is being scored. An estimator never
receives them. For the code that runs a policy, `assim.assert_feedback_ignored(env, run)` calls `run(env)` a second time with rewards and
`info` replaced by random numbers and compares the actions bit for bit. It does not notice an environment that puts its own reward among
the readings; test that in the environment.

`stats["nis"]` (normalised innovation squared) needs no truth: about 1 when the believed noise and model error are right, well
above 1 when the twin is overconfident. Tune the twin's model error with it on tuning seeds.

## Checking a new estimator, in order

1. Identical twin: draw the plant from the twin's own prior. Coverage must come out near 90 % and `nis` near 1. If not, the
   implementation is wrong or there are too few members; do not tune.
2. Registered mismatch on tuning seeds: adjust model error and start-of-episode uncertainty only.
3. Evaluation seeds, once.


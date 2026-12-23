# Observation, state reconstruction and assimilation

On a physics task, `obs="belief"` adds a filter to the sensor path.
The filter combines arrived readings with past actions and a model. It estimates hidden quantities and reports uncertainty.

```python
import jax
import physical_gym as pg
from physical_gym import assim

name = "toy-tank-v1"
env = assim.make(name, obs="belief")
key = jax.random.PRNGKey(1000)
state, obs = env.reset(key, env.default_params())
print(obs["belief_mean"], obs["belief_param_mean"])
```

`assim.make` returns a core environment. Choose `obs="sensors"` for readings or `obs="full"` for an unranked reference.
For the public interface use `env, params = pg.make(name, obs="belief")` and `obs, state = env.reset(key, params)`.
The tank defaults to a 128-member serial EnKF. Pass `estimator_options={"method": "ekf"}` or
`{"method": "variational"}` to either factory for the other tank filters.

By default the observation retains each sensor key. Array observations such as optics go under `sensors`.
Inspect `env.est.fields` on the tank belief wrapper for names, units and order. The tank reports level and inflow as states, leak and valve capacity as parameters.
Only nonempty groups appear.

| key | shape | content |
|---|---|---|
| `belief_mean`, `belief_std` | [states] | reconstructed state and its standard deviation, physical units |
| `belief_param_mean`, `belief_param_std` | [params] | slowly varying or constant unknown parameters |
| `belief_ensemble` (EnKF, `outputs=("mean", "std", "ensemble")`) | [members, fields] | reported quantities for each member |

The wrapper keeps the simulator's key and derives a separate filter key. Matching keys and actions give the same underlying sensor record.
Put `BeliefEnv` inside core `AutoReset` to restart the filter on reset.

## Learning from the estimates alone

These options choose what a policy sees. The filter itself always runs in full.

| Option | Default | Effect |
|---|---|---|
| `keep_sensors=False` | `True` | leaves the raw readings out |
| `outputs=("mean",)` | `("mean", "std")` | leaves the uncertainty out; `"ensemble"` adds the members |
| `fields=("level", "inflow")` | all | shows only these quantities. `env.est.fields` lists the names |
| `scale=(1.0, 0.01)` | none | gives one entry `belief_bounded` = [tanh(mean / scale), tanh(std / scale)] in place of the physical values, one scale per field in its unit |

For training, give the view a name. The rocket and the balloon accept [`obs="belief"` only](#what-reaches-the-network-on-the-rocket-and-the-balloon). Use it with `pg.learn`, `pg.evaluate` and `assim.make` for the paired task. Pass the options directly to `pg.make`.

```python
import physical_gym as pg
from physical_gym import assim

assim.register_view("toy-tank-v1", "two estimates", ("level", "inflow"), scale=(1.0, 0.01), keep_sensors=False)
policy, log = pg.learn("toy-tank-v1", "ppo", steps=10_000, obs="two estimates")
print(pg.evaluate("toy-tank-v1", policy, obs="two estimates")["return_mean"])
```

Train and score with the same name. [`examples/estimates_only.py`](../examples/estimates_only.py) compares PPO on the readings, on both and on two estimates.
Choose fields and scales from twin episodes. The name lasts as long as the Python process.

### What reaches the network on the rocket and the balloon

These two environments define the input of the network themselves (`learner_view`). It reads the instruments and a fixed set of estimates.
It does not know a choice made with `register_view`, so `pg.learn` and `pg.compare` stop with an error before training.
On the battery, adaptive optics and the tokamak every chosen estimate reaches the network.

| Environment | `obs="belief"` in `pg.learn`: the network gets | It does not get |
|---|---|---|
| `rocket-landing-v1` | the mean of propellant, `ln_axial`, `ln_normal`, `ln_thrust`, wind (2), slosh displacement (2) and slosh rate (2); the standard deviation of the first six | the standard deviation of the four slosh quantities; mean and standard deviation of position (3) and velocity (3). These means repeat the readings `nav_pos` and `nav_vel`. From the readings the network gets horizontal position, height and velocity. |
| `loon-balloon-v2` | the reconstructed wind in place of the forecast, for now and for 6 and 12 hours ahead; its uncertainty for now and for 12 hours ahead | the wind for 3 and 24 hours ahead and the wind gradients, as with `"sensors"`; `vehicle` and `vehicle_std`, the mean and the standard deviation of six quantities of the balloon |

`pg.make(name, obs="belief")` returns all of them, for a training loop of your own.

**Version 0.3.0 had a fault here.** On these two environments it did not check a choice made with `register_view`.

| Choice in 0.3.0 | What happened |
|---|---|
| balloon, readings kept; rocket, readings kept and `scale=` given | no message; the policy was trained on the readings alone |
| rocket, readings kept, no `scale=`, ten or more estimates | no message; the network read the estimates by their place in the full list, so it could take one quantity for another |
| rocket, readings kept, no `scale=`, a few estimates | `TypeError` that did not name the cause |
| either, `keep_sensors=False` | `KeyError` that did not name the cause |

Discard comparisons between such views on the rocket and the balloon. Policies trained with `obs="sensors"` or `obs="belief"` are not affected.
The official scores are not affected: all rows of learners use `obs="sensors"`.

### A loop of your own

For a loop of your own pass the options to `make`. The two factories return the same numbers in a different order:

| | `pg.make(name, obs="belief", keep_sensors=False)` | `assim.make(name, obs="belief", keep_sensors=False)` |
|---|---|---|
| gives | `env, params` | `env` |
| `reset` | `env.reset(key, params)` → `obs, state` | `env.reset(key, params)` → `state, obs` |
| `step` | `env.step(key, state, action, params)` → `obs, state, reward, terminated, truncated, info` | `env.step(state, action, key, params)` → `state, obs, reward, done, info` |
| list of estimated quantities | `env.core.est.fields` | `env.est.fields` |

```python
env, params = pg.make("toy-tank-v1", obs="belief", keep_sensors=False, outputs=("mean",), fields=("level", "inflow"))
print([(f.name, f.unit) for f in env.core.est.fields])
```

## Starting a planner

The built-in planners (`"cem"`, `"mppi"`, `twin_mpc`) do this themselves. For a planner of your own, `twin_start` returns the three things it needs:

```python
from physical_gym.mbrl import make_pair
from physical_gym.mbrl.planners import twin_start

est, start, params = twin_start(make_pair("toy-tank-v1"))
```

1. `belief, _ = est.start(key, obs)` after the reset, `belief, _ = est.advance(belief, action, obs, t, key)` after step number `t`. `action` is the one that was applied, in physical units.
2. `samples = est.ensemble(belief, key, n)` draws `n` possible states. Their form is up to the estimator.
3. `state, p = start(sample, params)` turns one sample into a state of the twin and matching parameters. From there call the `step` of the twin.

[`examples/own_planner.py`](../examples/own_planner.py) is a complete planner in 40 lines. It needs `ensemble`,
available on the tank, battery, balloon, adaptive optics and tokamak estimators.
The rocket filter has no `ensemble` method of its own. Use its dedicated `twin_mpc`.
`params` are the medians of the twin's prior; the plant's parameters are not available. Stop adding rewards at the end of an episode.

On an environment of your own, implement `state_from_obs(obs, params)` on a fully observed twin. Otherwise give it an estimator with `ensemble`, and `belief_start(sample, params)` if its samples
are not states of the twin.

In a loop of your own the plant and the estimator each need a key of their own. With a shared key the draws of the estimator could repeat the noise of the plant:

```python
env = assim.make("toy-tank-v1", obs="sensors")
params, est = env.default_params(), assim.get_estimator(env)
k_plant, k_est = jax.random.split(jax.random.PRNGKey(0))
state, obs = env.reset(k_plant, params)
belief, _ = est.start(k_est, obs)
action = env.action_space(params).sample(jax.random.PRNGKey(1))
for t in range(1, 6):
    state, obs, reward, done, info = env.step(state, action, jax.random.fold_in(k_plant, t), params)
    belief, _ = est.advance(belief, action, obs, t, jax.random.fold_in(k_est, t))
print(est.summary(belief)["mean"])
```

## Attaching an estimator to an environment

Define this method on each role. Pass twin parameters where supported. The optics estimator accepts only `params=None`.
The battery and tokamak filters use fixed priors. Omit `twin_params` when building their belief views.

```python
def estimator(self, params=None, **options) -> assim.BeliefEstimator: ...
```

Use a separate twin. Only public calibration and sensor schedules may come from the environment. Keep episode state and plant parameters out.
Alternatively call `assim.register_estimator(name, factory)` for each role. The factory takes `(env, params, **options)`.
An environment method takes precedence. See [the tank registration](../physical_gym/assim/__init__.py).

**1. Describe the twin, use a generic estimator.** Fill in `assim.TwinModel`:

| entry | meaning |
|---|---|
| `init(key, params, context) -> x` | one draw from the prior; `x` is any pytree, normally the twin's own env state |
| `step(x, action, w, params) -> x` | one control interval. `w` is standard normal [n_w]: process noise is explicit. Call the twin env's own transition |
| `vec(x)`, `set(x, v)` | estimated variables as a vector, and writing them back with physical bounds |
| `sensors(x, params) -> [S]` | noise-free reading of every sensor at the time of `x` |
| `n_w`, `n_sensors` | required sizes of the noise and sensor vectors |
| `fields`, `report(x, params)` | what is reported: names, units, `kind="state"` or `"param"` |
| `mean_prior(params, context) -> (x, P)` | Gaussian prior; only for the extended filter and the variational method |

plus `records(obs, t, params) -> ObsBatch`, which turns a policy observation into time-stamped records
(`assim.dense_records` for channels read together). Pass this separately as `records_fn`.
Times and delays in records use seconds. Set `dt_s` to the control interval. The EnKF and EKF default to `max_lag=0`
and discard delayed samples unless you allow enough steps. Variational needs `window` and `action_example`. `physical_gym/assim/toy_tank.py` is a complete example.

**2. Bring an existing assimilator.** Subclass `assim.BeliefEstimator` and set `params`, `fields` and `dt_s`.
Use a fixed-shape belief. Implement these methods.

- `init(key, params, context=None)` returns the prior.
- `records(obs, t, params)` returns the measurements that have arrived.
- `predict(belief, action, t_next, key, params)` returns the forecast.
- `update(prior, observed, key, params)` returns `(belief, stats)`.
- `summary(belief)` returns a dict with `mean` and `std` in field order. Include `ensemble` for that observation output.

The wrapper updates at reset time 0. Later it predicts and then updates. Times are in seconds.

| kind of assimilator | how it fits |
|---|---|
| filter whose forecast needs the new readings (measured current, specific force) | `predict` stores the action in the belief; `update` does forecast and analysis |
| fixed gain (steady-state Kalman filter) | belief = state vector; `update` applies the gain; `std` from the stored covariance |
| windowed variational | belief = background + ring buffers of actions and records; `update` solves |
| analysis of a data set around the present (space-time interpolation) | belief = ring buffer of records; `summary` evaluates |

Information that is public before the episode (forecast, sounding, test certificate) goes through
`env.public_context(state, params)` and arrives as `init(key, params, context)`.

A sealed plant whose state cannot be wrapped: `assim.belief_policy(est, policy, env, params)` carries the belief
inside the policy and reads observations only. Use the environment wrapper if the estimator needs public context.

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

Build plants inside the block with the registry or a named maker. Access to hidden state or truth methods raises `PlantTruthError`.
The plant still returns readings and an end flag. Reward becomes NaN. The guard drops `info` entries, including costs, unless explicitly allowed with `--public-info`.
Allow only information available to the operator. Twins remain open.

In Python use `with assim.no_plant_truth(): ...`. Objects created earlier and direct constructor calls outside the named makers remain open.
Check the reported count of sealed plants. `assim.assert_blind_choice(tune)` compares settings with and without the guard. This checks for accidental dependence.

## Generic estimators

| class | method | checked against |
|---|---|---|
| `EnKF(analysis="serial")` | square-root ensemble filter, records one at a time, delayed records at their own time | exact posterior of a linear-Gaussian problem with delays, reordering and gaps: 1e-8 without process noise, with the mean and covariance of the 16 starting members as the prior. With process noise, error fell as the ensemble grew. |
| `EnKF(analysis="stochastic")` | perturbed observations, all records at once | Same problem. The test checks error reduction against the expected 1/sqrt(members) trend. |
| `EKF` | error-state extended filter; Jacobians by forward-mode differentiation of the twin; delayed records through the joint covariance with past states | same problem: 1e-6 |
| `Variational` | fixed window, weak constraint, Gauss-Newton; background carried by the extended filter; `solver="dense"` or matrix-free `"adjoint"` (reverse mode through the twin) | same problem: 1e-6, both solvers |

The reference conditions the joint Gaussian of the whole trajectory independently of the filters (`assim/linear_gaussian.py`).
For the serial EnKF, `1e-8` is the absolute tolerance on means and standard deviations in [this test](../tests/test_assim_exact.py).

Which one: `EnKF` needs no derivative and copes with clipping and thresholds, at the price of sampling error (few
members bias weakly observed parameters and shrink their spread). `EKF` is cheap for a handful of variables and a smooth
twin. `Variational` handles stronger nonlinearity and late records, and costs the most. The last two need a finite derivative
everywhere the estimate can go (an empty tank, `sqrt(0)`, does not have one).

## Scoring and isolation, one call each

```python
import jax, jax.numpy as jnp
import physical_gym as pg
from physical_gym import assim, core
from physical_gym.assim.toy_tank import tank_estimator, tank_truth

plant = core.make("toy-tank-v1")
params, est = plant.default_params(), tank_estimator(plant)

def hold(obs):                                    # the only sensor reads the level; the other three fields are never read
    level = jnp.where(obs["level_valid"] > 0.5, obs["level"], jnp.nan)
    return jnp.stack([level, jnp.nan, jnp.nan, jnp.nan])

r = assim.evaluate_reconstruction(plant, params, est, pg.baselines("toy-tank-v1")["rule"], jax.random.PRNGKey(0),
                                  num_envs=256, num_steps=200, truth=tank_truth, hold=hold)
print(r["table"])                                 # RMSE, gain over last reading and ridge, 90 % coverage with interval
assim.assert_isolated(plant, params, est)
```

The example uses default parameters for 256 test episodes and 256 separate episodes to fit the baselines. Pass `sample_params=plant.sample_params` for a fresh draw per episode.
Use `policy_sees="belief"` if the policy needs belief inputs. For adaptive optics use `truth=lambda s, p: plant.truth(s)` on a raw core plant.

`truth(state, params)` returns the true value of every field (or define `env.belief_truth`), `hold(obs)` the latest reading
of each field with NaN where nothing reads it (or `env.belief_hold`). The ridge baseline uses true labels from separate simulated episodes.
The hold baseline uses the training mean for unmeasured fields.

`check_isolation` replays one stream with the original hidden state and parameters, then with NaNs and random values.
It compares every belief summary and the final belief by value. Matching floating-point NaNs count as equal.
It perturbs later floating-point readings and checks that earlier summaries stay equal and at least one later mean changes.
It also checks for references to the plant object.

Rewards and `info` are computed from the hidden state, so a policy may not read them while it is being scored. An estimator never
receives them. For the code that runs a policy, `assim.assert_feedback_ignored(env, run)` calls `run(env)` a second time with rewards and
`info` replaced by random numbers and requires equal actions. It does not notice an environment that puts its own reward among
the readings; test that in the environment.

When reported, `info["assim"]["nis"]` of the open environment (learners do not get it) (normalised innovation squared for Kalman filters, a cost statistic for Variational) needs no truth: about 1 when the believed noise and model error are right, well
above 1 when the twin is overconfident. Use tuning seeds for this check. `r["stats"]` contains averages from offline scoring. The optics estimator reports `refit` and `latency` instead.

## Checking a new estimator, in order

1. Start with matched dynamics and priors. Check coverage against the nominal interval and inspect mean `nis` where available.
   Investigate deviations, including sampling error, before tuning.
2. Registered mismatch on tuning seeds: adjust model error and start-of-episode uncertainty only.
3. Evaluation seeds, once.

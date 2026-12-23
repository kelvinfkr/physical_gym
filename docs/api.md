# Interface

## Using an environment

Start with `import physical_gym as pg`. The public API takes a key first and returns the observation first.
The [core API](#writing-an-environment) returns the state first. Use it when implementing a task.

| Call | Returns |
|---|---|
| `pg.make(id, *, role="plant", obs=None, randomize=False, max_episode_steps=None, **kwargs)` | `(env, params)`. Use `role="twin"` for a registered twin. |
| `pg.make_vec(id, num_envs, *, autoreset_mode="same_step", batched_params=False, **kwargs)` | `(envs, params)`. Other modes are `"next_step"` and `"disabled"`. |
| `env.reset(key, params=None)` | `(obs, state)` |
| `env.step(key, state, action, params=None)` | `(obs, state, reward, terminated, truncated, info)` |
| `env.observation_space(params=None)`, `env.action_space(params=None)`, `env.sample_action(key, params=None)` | spaces with units, a random action |
| `pg.model_state(model, obs, params=None, **kwargs)` | State consistent with one observation. Requires an unwrapped model with `state_from_obs`. Pass `t` for the current step on practice tasks. |
| `pg.rollout(model, state, actions, params=None, *, key=None, discount=1.0, reward_fn=None, terminal_value=None, remat=False)` | Open-loop predictions for one model without auto-reset. Actions have time first. The result includes `active` and `total`. |
| `pg.rollout_return(model, state, actions, params=None, **kwargs)`, `pg.rollout_value_and_grad(model, state, actions, params=None, **kwargs)` | The first returns the total. The second returns the total and action gradient. It needs a differentiable model and floating action leaves. |

With `same_step` resets, `obs` after an episode's last step belongs to the next episode and `info["final_obs"]` holds the last
observation of the old one. Bootstrap from it on truncation alone. Termination takes precedence if both flags are true.
In `next_step` mode the next call for a finished slot ignores its action and returns the reset observation with zero reward.
Exclude these slots (previous `state.needs_reset`) from training. In `disabled` mode handle resets yourself.

Plain `pg.make` uses the environment defaults. The tank fixes median inflow and valve capacity, but draws the initial state and leak.
Adaptive optics and battery resample by default. For a nominal instance pass `env.core.nominal_params()` to reset and step on a plain environment.
With `randomize=True`, reset calls `sample_params` and stores the draw in state. Classic plants have fixed physical constants.
`pg.learn` samples training instances at reset. `pg.evaluate` samples per episode unless you pass `params=`. This skips explicit sampling. The supplied parameters can still request a fresh draw at reset.

### End of an episode

| | `pg.make_vec`, `same_step` | `VecPlant`, for learners |
|---|---|---|
| End | `terminated \| truncated` | `done` |
| Last observation of the old episode | `info["final_obs"]` | `info["terminal_obs"]` |
| Value of the successor counts if | `truncated & ~terminated` | `~done`, or `info["truncated"]` where it is present |
| First observation of the new episode | `obs` | `obs` |

A policy gets `first`, true at the first step of each episode: reset its memory there.

### Wrappers

Public wrappers include `pg.Autoreset`, `ClipAction`, `FlattenObservation`, `NormalizeObservation`, `NormalizeReward`, `RecordEpisodeStatistics`,
`RescaleAction`, `TimeLimit`. Put normalisation and episode statistics outside `Autoreset`.

### Practice tasks

`CartPole-v1`, `Pendulum-v1`, `Acrobot-v1`, `MountainCar-v0` and `MountainCarContinuous-v0` have the constants, limits, rewards and spaces of the
Gymnasium tasks of the same id. In 64 bit, single steps agree with Gymnasium 1.4.0 to 4e-13 or better and every termination agrees
in the [saved comparison](envs/classic/parity.json). The continuous MountainCar trajectory check rounds both states to float32 between steps. In 32 bit, whole episodes of Pendulum and Acrobot can end up elsewhere, because these systems amplify rounding:
compare average returns across episodes. `pg.make("CartPole-v1", continuous=True)` enables continuous force.
The CartPole twin changes pole mass, half-length and force. The Pendulum twin changes mass and length.

Only Pendulum among the practice tasks has a pair for `pg.learn`. Use `against="random"` with `pg.compare` there.
CartPole has a twin for simulation only, even with continuous force. Acrobot and both MountainCars have no registered twin.
Pendulum reports cosine, sine and angular speed. It omits elapsed steps and the number of turns. Pass the current step as `t` to `pg.model_state` (default 0).

### NumPy adapters

Install the optional adapters with `python -m pip install -e ".[gymnasium]"` from the project root.

```python
import gymnasium, physical_gym as pg

env = pg.GymnasiumEnv("toy-tank-v1", obs="belief")            # passes gymnasium.utils.env_checker.check_env
envs = pg.GymnasiumVectorEnv("Pendulum-v1", num_envs=1024)
pg.register_gymnasium()
env = gymnasium.make("physical_gym/Pendulum-v1")
```

The vector adapter defaults to `next_step` and NumPy output. Use `output="jax"` to keep arrays on device.

### Actions outside the action space, and 64-bit mode

`pg.make`, `pg.make_vec`, `pg.assim.make`, `pg.evaluate` and the learners limit actions to the action space on the physics tasks of the package.
A number outside its bounds has the effect of the nearest bound, and `info` does not report it. Numbers inside pass unchanged.
`pg.core.make` and `env.core` do not limit: there you have to stay inside the space yourself.
The functional interface rounds `Discrete` and `MultiDiscrete` actions to the nearest valid choice, including on classic tasks.
Both Gymnasium adapters raise `ValueError` for invalid choices. Classic tasks keep Gymnasium behaviour for `Box` actions.
Custom environments handle their own `Box` bounds. You can use `ClipAction`.

The adaptive optics, balloon and tokamak tasks run only in JAX's default 32-bit mode. With `JAX_ENABLE_X64=1` these functions stop with an error.
The battery and the rocket also run in 64-bit mode, the built-in controllers of the rocket do not. JAX then draws other random numbers, so an episode differs from the one with the same key in 32-bit mode.
All published scores were computed in 32-bit mode.

## Writing an environment

An environment implements the lower-level contract in `physical_gym.core`; `pg.make` wraps it into the interface above.
It is a set of pure functions. The result depends only on the arguments, so `jit`, `vmap` and `lax.scan` work directly.
For gradients, differentiate a scalar function of continuous inputs.

Use `core = pg.core.make(name)` or `core = env.core` on a plain public environment.
Core reset returns `(state, obs)`. Core step takes the key after the action and returns one end flag.
The public wrapper splits that flag and removes `terminated` and `truncated` from `info`.
This sketch shows the core methods. See [adding an environment](adding_an_environment.md) for registration.

```python
import physical_gym as pg

class MyEnv(pg.Env):
    name = "my-env-v0"
    role = "plant"
    dt_s = 60.0
    obs_levels = ("full", "sensors_ideal", "sensors")
    obs_level = "sensors"
    differentiable = True

    def default_params(self): ...                  # include horizon in steps
    def sample_params(self, key): ...              # one instance
    def reset(self, key, params): ...              # state, obs
    def step(self, state, action, key, params): ...  # state, obs, reward, done, info
    def observation_space(self, params): ...
    def action_space(self, params): ...
    def observe(self, state, params, key): ...
    def privileged(self, state, params): ...       # optional, offline scoring
    def log_likelihood(self, obs, state, params): ...  # needed by pg.twin_mpc
```

### Rules

- **Fixed shapes.** `state`, `obs` and `info` have the same structure at every step.
- **Random numbers.** Use fresh keys. Core `VecEnv` splits a batch key. Use the resulting per-slot keys for matching single runs.
  `pg.core.rollout` gives different policies the same disturbances for the same key.
- **End of an episode.** `done = terminated | truncated`; `info["truncated"]` marks the time limit.
  Include `info["terminated"]` if both can coincide. Raw core steps return the final observation directly.
  `pg.core.AutoReset` adds `info["terminal_obs"]` for bootstrapping on truncation alone.
- **For a new physics task include** `truncated`, `converged` (False if an inner solver failed) and `costs`, a dict of nonnegative terms.
  The reward is minus their sum, unless the page of the environment names the terms that count. Environments with limits also give `violations`, a dict of booleans.
- **Units** are in the space metadata: `env.observation_space(params).to_dict()`.
- **Slow sensors.** A quantity that is not measured at every step comes with its age and a validity flag.
- **Batching.** Leave `step_batch` unset for `vmap` or implement `step_batch(states, actions, keys, params, batched_params=False)`.
  `pg.check_env` calls it with four arguments. Batch dispatch passes the fifth flag for per-environment parameters.

## Observation levels

Choose with `pg.make(id, obs=...)`; practice tasks have only `full`.

| Level | Contents |
|---|---|
| `sensors` (default) | what the instruments report, with noise, delay and missing readings |
| `sensors_ideal` | the same instruments without read noise. The optics twin retains its slow random slope error when enabled |
| `belief` | the readings plus the state a filter reconstructs from them with the twin, and its uncertainty; see [state_reconstruction.md](state_reconstruction.md) |
| `full` | task-specific hidden quantities for reference only on physics tasks. `pg.learn` rejects this level there |

## Plant and twin

The physics tasks and the CartPole and Pendulum practice tasks each have a registered twin. Its version is that of the plant unless the page of the task names another.

| | Plant `<name>-v<k>` | Twin `<name>-twin-v<m>` |
|---|---|---|
| Meaning | stands for the real system | an engineer's model of it |
| Default sensor and action spaces, scoring rule and time limit on paired physics tasks | shared | shared |
| Physics and parameters | the reference | different; listed in `pg.mismatch(name)` |
| A policy may use | observations, and that a new episode begins | everything, including state and gradients |

`pg.baselines(name)` takes a plant ID. Built-in physics tasks include `random`, `rule` and `twin_mpc`. Plugins need only `random` and `rule` for the checks. Practice tasks have only `random`.

Use `from physical_gym.mbrl import make_pair` and `pair = make_pair(name)` to inspect the learning interface.
Each reset of `pair.plant` draws an instance. Treat the returned state as opaque. The learner receives observations, reward, `done` and the available `truncated`, `costs` and `violations` entries.
A scored policy receives observations and an episode start flag. Use the open simulator from `pg.make` for inspection.

## Policies of your own

A function `fn(key, obs)` takes a batch of observations and returns a batch of native actions.
Pass it directly to `pg.evaluate`. For `pg.compare`, wrap it with `pg.core.as_policy` and use a label other than `random` or the reference name.

```python
import jax.numpy as jnp
import physical_gym as pg

def hold(key, obs):
    level = obs["level"]
    return {"valve": jnp.full_like(level, 0.6), "measure": jnp.zeros_like(level, dtype=jnp.int32)}

name = "toy-tank-v1"
mine, rule = (pg.evaluate(name, policy, seed=1000, episodes=256) for policy in (hold, pg.baselines(name)["rule"]))
print((mine["returns"] - rule["returns"]).mean())           # same seed, same episodes
```

For memory, use `pg.Policy(apply, init_carry)`. Call `init_carry(batch_size)` to create the initial memory.
`apply(theta, carry, obs, done, key)` returns `(action, carry)`. Observations, flags, memory arrays and actions have a batch axis.
The batch shares policy parameters and one key. Here `done` marks the first observation of an episode.

`evaluate` sums rewards without a discount. It returns `return_mean`, `return_std`, `worst_5pct` (mean of the lowest 5%, rounded up to whole episodes), `violation_rate`, `costs_per_episode`,
`length_mean`, `returns` (one per episode) and `scored_on` (`"plant"` or `"twin"`; a twin gives a warning). Use other seeds for training (`learn` starts at 0), for tuning and for
scoring (`evaluate` starts at 1000). It accepts a plain environment or `RandomizeParams` around one. Other public wrappers raise an error.
`complete` is false if `max_steps` cuts the time limit, even if every episode ends early. `evaluate` has no `success` field.
`pg.compare` keeps summaries only. Use `pg.evaluate` for individual episode returns.

## Training

For learners, `steps` is a ceiling. Read the actual counts in `log`. PPO needs a complete rollout and SHAC needs a complete update.

| `pg.learn` method | Environments × steps | Network |
|---|---|---|
| `ppo`, `ppo_twin` on tank and Pendulum | 64 × 128 | recurrent |
| Same methods on adaptive optics | 256 × 32 | feed-forward |
| Same methods on battery | 256 × 64 | feed-forward |
| `ppo_recurrent` | 32 × 128 before shrinking to fit the budget | recurrent |

`ppo_recurrent` clips Gaussian samples at the action limits.
Leave `asymmetric=False` in `pg.learn`. Both plant and twin PPO use a wrapper that refuses privileged observations.
For a separate reference experiment, the [standalone trainer](#tools) can use an open core environment that implements `privileged`.

## Tools

| Name | What it does |
|---|---|
| `pg.core.make`, `pg.core.VecEnv`, `pg.core.AutoReset`, `pg.core.EpisodeStats`, `pg.core.FreezeDone`, `pg.core.History` | Core factory and wrappers |
| `pg.core.rollout(env, params, policy, key, num_steps, num_envs=1, ...)` | Returns `(trajectory, last_state)`. Only the trajectory has a leading time axis before the environment axis. Its `obs` precedes each action. |
| `pg.evaluate(env, policy, *, seed=1000, episodes=64, ...)` | Whole episodes. Pass the same observation option used in training when supplying an ID. |
| `pg.compare(env, methods, *, steps, seeds=5, first_seed=0, episodes=256, episode_seed=1000, against="rule")`, `pg.table(result)` | Score on matched episodes and format an unofficial table. Pass a `Policy` to score it once on default observations. |
| `python -m physical_gym.leaderboard.recompute` | computes the tables of the leaderboard again from the score of every episode, see [leaderboard/README.md](../leaderboard/README.md) |
| `pg.register_env`, `pg.register_algo`, `pg.load_plugins` | your own [environment](adding_an_environment.md) or [method](adding_an_algorithm.md), without changing the package |
| `pg.check_env(name)`, `pg.check_algo(algo)` | Run sample checks. Pass `raise_error=False` for a report. See `python -m physical_gym.check --help`. |
| `pg.save(path, tree)`, `pg.load(path)` | a training state in a file, the sealed plant included |
| `pg.Policy(apply, init_carry)` | `apply(theta, carry, obs, done, key) -> (action, carry)`; recurrent policies are first-class |
| `pg.twin_mpc(twin, params=None, *, horizon=15, particles=1024, ...)` | Particle filter and cross-entropy planning. Pass a public or core twin with `log_likelihood`. The controller named `twin_mpc` in a task may use another implementation. |
| `pg.shooting_mpc(twin, config=None, params=None)` | CEM, iCEM or MPPI with `state_from_obs` and continuous actions. See [planning.py](../examples/planning.py). |
| `pg.learn(env, algo, *, steps=0, seed=0, obs=None, on=None, scale=1.0, stack=1, reward_shift=0.0, **config)` | Returns a policy and a log. See [methods and settings](algorithms.md). |
| `pg.learn(..., on="rule", scale=0.2, stack=4)` | A learner sees the controller action and recent readings. Its correction is bounded by `scale` times half the action range. The returned policy runs the controller too. |
| `python -m physical_gym.mbrl.train --help` | Separate checkpoint runner with a plant budget and JSON output. See the example below. |
| `from physical_gym.train import train_ppo, PPOConfig` | `theta, policy, history = train_ppo(core_env, cfg=PPOConfig())`. Supply `policy_params=theta` to `pg.evaluate`. |
| `pg.fit_surrogate`, `pg.learn(..., model=sur)`, `pg.check_surrogate`, `pg.Surrogate` | experimental: fit a network to the twin or the plant (or bring your own), train or plan inside it, check it; see [surrogates.md](surrogates.md) |
| `physical_gym.mbrl.shac` | the SHAC trainer itself |
| `physical_gym.core.twin` | lower-level sensor records and `EnsembleKalman`. For `obs="belief"` use `pg.assim`; `pg.assim.FromCore` adapts a filter written for this module |
| `python scripts/measure_speed.py --env ... [--obs belief]` | steps per second of an environment on your machine. `python -m physical_gym.compat.bench` times the classic tasks, with `--gymnasium` those of Gymnasium |
| `pg.assim` | estimators (`EnKF`, `EKF`, `Variational`), `evaluate_reconstruction`, `assert_isolated` |

### Logs and command line

`log["plant_steps"]` and `log["twin_steps"]` count training work. Read `model_steps` when present.
For `cem` and `mppi` in the twin, both training counts are zero. See `twin_steps_per_decision` for planning work.
With `model=`, the counts include the fit. See `surrogate_steps` for training in the network and `surrogate_steps_per_decision` for planning.
Training curves can include exploration. Score the returned policy with `pg.evaluate`.

PPO and twin PPO report `nonfinite_update_fraction`. Recurrent PPO checks the fraction during training.
They raise `FloatingPointError` above the configured threshold (default 1%).
SHAC and MBPO report `nonfinite_updates` with `skipped` and `total`. MBPO can also report `nonfinite_model_updates`.
These checks raise `NonFiniteGradientError`, a subclass of `FloatingPointError`.

```bash
python -m physical_gym.mbrl.train --env toy-tank-v1 --algo mpc --budget 0
```

This runner uses `mpc` with iCEM by default. Use `--override '{"planner":"mppi"}'` for MPPI.
It has its own PPO defaults and no `ppo_twin` entry. `--budget` counts plant steps. Use `--twin-steps` for SHAC.
Use `--out-dir` to save the full report.

On NVIDIA GPUs with TF32 (Ampere and later) the default single-precision matrix product is less accurate, which matters for some of
the physics and moves the actions of a network. `learn`, `evaluate` and the trainers switch to full 32-bit products by themselves. In code
of your own that calls `rollout` or `env.step`, set `jax.config.update("jax_default_matmul_precision", "float32")` first.

# Interface

## Using an environment

`import physical_gym as pg`. The names and meanings follow Gymnasium; the difference is that everything is a pure function.

| Call | Returns |
|---|---|
| `pg.make(id, role="plant", obs=None, randomize=False, max_episode_steps=None, **kw)` | `(env, params)`; `role="twin"` gives the model of the same task |
| `pg.make_vec(id, num_envs, autoreset_mode="same_step", ...)` | `(envs, params)`; also `"next_step"` and `"disabled"` |
| `env.reset(key, params)` | `(obs, state)` |
| `env.step(key, state, action, params)` | `(obs, state, reward, terminated, truncated, info)` |
| `env.observation_space(params)`, `env.action_space(params)`, `env.sample_action(key, params)` | spaces with units, a random action |
| `pg.model_state(model, obs, mparams)` | the model state behind an observation; fully observed tasks only |
| `pg.rollout(model, state, actions, mparams)` | open-loop prediction of an action sequence, differentiable |
| `pg.rollout_return(...)`, `pg.rollout_value_and_grad(...)` | its return, and the gradient with respect to the actions |

With `same_step` resets, `obs` after an episode's last step belongs to the next episode and `info["final_obs"]` holds the last
observation of the old one. Bootstrap from it when `truncated` is true, and use no bootstrap when `terminated` is true.

`make(id)` runs the nominal instance. `make(id, randomize=True)` draws a new instance at every reset, which is also what
`pg.learn` and `pg.evaluate` do.

Wrappers: `Autoreset`, `ClipAction`, `FlattenObservation`, `NormalizeObservation`, `NormalizeReward`, `RecordEpisodeStatistics`,
`RescaleAction`, `TimeLimit`.

### Practice tasks

`CartPole-v1`, `Pendulum-v1`, `Acrobot-v1`, `MountainCar-v0` and `MountainCarContinuous-v0` have the constants, limits, rewards and spaces of the
Gymnasium tasks of the same id. In 64 bit, single steps agree with Gymnasium 1.4.0 to 4e-13 or better and every termination agrees
(`docs/envs/classic/parity.json`). In 32 bit, whole episodes of Pendulum and Acrobot can end up elsewhere, because these systems amplify rounding:
compare average returns, not single episodes. `make("CartPole-v1", continuous=True)` has a continuous force. CartPole and Pendulum have twins with
wrong masses, lengths and force.

### NumPy adapters

With `pip install gymnasium`, environments can be used from any Gymnasium library:

```python
import gymnasium, physical_gym as pg

env = pg.GymnasiumEnv("toy-tank-v1", obs="belief")            # passes gymnasium.utils.env_checker.check_env
envs = pg.GymnasiumVectorEnv("Pendulum-v1", num_envs=1024)
pg.register_gymnasium()
env = gymnasium.make("physical_gym/Pendulum-v1")
```

They copy data to the host at every step, which costs most of the speed.

## Writing an environment

An environment implements the lower-level contract in `physical_gym.core`; `pg.make` wraps it into the interface above.
It is a set of pure functions. The result depends only on the arguments, so `jit`, `vmap`, `lax.scan` and (where the
environment says so) `grad` work on it directly.

```python
class MyEnv(pg.Env):                 # note the order: state first, key third
    name = "my-env-v0"
    role = "plant"                    # or "twin"
    dt_s = 60.0                       # control interval in seconds
    obs_levels = ("full", "sensors_ideal", "sensors")
    differentiable = True             # may step be differentiated with respect to state and action?

    def default_params(self) -> Params                          # NamedTuple of arrays; must have `horizon` (steps)
    def sample_params(self, key) -> Params                      # one random instance
    def reset(self, key, params) -> (state, obs)
    def step(self, state, action, key, params) -> (state, obs, reward, done, info)
    def observation_space(self, params), action_space(self, params) -> Space
    def observe(self, state, params, key) -> obs                # the sensor model; reset and step call it
    def privileged(self, state, params)                         # true hidden quantities, for offline scoring only
    def log_likelihood(self, obs, state, params) -> scalar      # optional; needed by pg.twin_mpc
```

### Rules

- **Fixed shapes.** `state`, `obs` and `info` have the same structure at every step.
- **Random numbers.** One key per environment per step. `VecEnv` splits its key, so a batch gives the same result as single runs.
  `rollout` gives different policies the same disturbances for the same key.
- **End of an episode.** `done = terminated | truncated`; `info["truncated"]` marks the time limit, where the value of
  `info["terminal_obs"]` should be bootstrapped.
- **`info` always has** `truncated`, `converged` (False if an inner solver failed) and `costs`, a dict of positive terms.
  The reward is minus their sum, unless the page of the environment names the terms that count. Environments with limits also give `violations`, a dict of booleans.
- **Units** are in the space metadata: `env.observation_space(params).to_dict()`.
- **Slow sensors.** A quantity that is not measured at every step comes with its age and a validity flag.

## Observation levels

Choose with `pg.make(id, obs=...)`; practice tasks have only `full`.

| Level | Contents |
|---|---|
| `sensors` (default) | what the instruments report, with noise, delay and missing readings |
| `sensors_ideal` | the same instruments without noise |
| `belief` | the readings plus the state a filter reconstructs from them with the twin, and its uncertainty; see [state_reconstruction.md](state_reconstruction.md) |
| `full` | the simulator state; reference (sees the true state), not ranked |

## Plant and twin

Every environment except Acrobot and the two MountainCars is registered twice.

| | Plant `<name>-v<k>` | Twin `<name>-twin-v<k>` |
|---|---|---|
| Meaning | stands for the real system | an engineer's model of it |
| Spaces, reward, episode length | the same | the same |
| Physics and parameters | the reference | different; listed in `pg.mismatch(name)` |
| A policy may read | observations, reward, `done` | everything, including state and gradients |

`pg.baselines(name)` returns a dictionary with at least the policies `random`, `rule` and `twin_mpc`; practice tasks have only `random`.

The learning functions get the plant through a sealed handle (`mbrl.make_pair(name).plant`): every reset draws a new instance, and
reading its state or parameters raises an error.

## Tools

| Name | What it does |
|---|---|
| `core.make`, `core.VecEnv`, `AutoReset`, `EpisodeStats`, `FreezeDone`, `History` | the same at the level of the contract |
| `core.rollout(env, params, policy, key, num_steps, num_envs)` | one compiled `scan`; every leaf is `[time, env, ...]` |
| `pg.evaluate(env, policy, seed, episodes)` | whole-episode statistics with paired seeds; `obs="belief"` for a policy that was trained on it |
| `pg.Policy(apply, init_carry)` | `apply(theta, carry, obs, done, key) -> (action, carry)`; recurrent policies are first-class |
| `pg.twin_mpc(twin)` | particle filter for the state and the parameters of the episode, plus cross-entropy planning inside the twin |
| `pg.shooting_mpc(twin, config)` | CEM, iCEM or MPPI for fully observed tasks |
| `pg.learn(name, algo, steps=...)` | train with `"ppo"`, `"ppo_recurrent"`, `"sac"`, `"td3"`, `"mbpo"`, `"pets"`, `"tdmpc2"`, `"dreamer"`, `"shac"` or `"ppo_twin"` (PPO in the randomised twin); `"cem"` (iCEM) and `"mppi"` plan in the twin and take no `steps`: iCEM applies the first action of the best candidate of its last iteration, MPPI the first action of the weighted mean of its plans; returns a policy and a log with the plant, twin and model step counts. `obs="belief"` trains on the readings plus the reconstructed state |
| `pg.learn(..., on="rule", scale=0.2, stack=4)` | the same methods as a correction: the learned action, at most `scale` of the action range, is added to that of a controller from `pg.baselines(name)`, which the learner sees. `stack` frames of readings instead of one. The policy that comes back contains the controller and is scored like any other. Building blocks: `correction.wrap`, `correction.plain` |
| `log["nonfinite_updates"]`, for PPO `log["nonfinite_update_fraction"]` | updates skipped because the gradient was NaN or infinite, `{"skipped", "total"}`; above 1 % (`max_nonfinite_fraction`) training stops with `NonFiniteGradientError` |
| `python -m physical_gym.mbrl.train --help` | the same from the command line, with a plant-step budget and a JSON report; `--algo mpc --budget 0` plans in the twin from the state the environment's own estimator reconstructs |
| `physical_gym.train.train_ppo(env, cfg=PPOConfig(...))` | the PPO trainer itself, feed-forward or recurrent |
| `physical_gym.mbrl.shac` | the SHAC trainer itself |
| `physical_gym.core.twin` | sensor records and an ensemble Kalman filter |
| `python scripts/measure_speed.py --env ... [--obs belief]` | steps per second of an environment on your machine. `python -m physical_gym.compat.bench` times the classic tasks, with `--gymnasium` those of Gymnasium |
| `pg.assim` | estimators (`EnKF`, `EKF`, `Variational`), `evaluate_reconstruction`, `assert_isolated` |

On NVIDIA GPUs with TF32 (Ampere and later), set `jax.config.update("jax_default_matmul_precision", "float32")`. The default
single-precision matrix product there is less accurate, which matters for some of the physics.

# Environment contract

An environment is a set of pure functions. The result depends only on the arguments, so `jit`, `vmap`, `lax.scan` and (where the
environment says so) `grad` work on it directly.

```python
class MyEnv(pgg.Env):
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
    def log_likelihood(self, obs, state, params) -> scalar      # optional; needed by pgg.twin_mpc
```

## Rules

- **Fixed shapes.** `state`, `obs` and `info` have the same structure at every step.
- **Random numbers.** One key per environment per step. `VecEnv` splits its key, so a batch gives the same result as single runs.
  `rollout` gives different policies the same disturbances for the same key.
- **End of an episode.** `done = terminated | truncated`; `info["truncated"]` marks the time limit, where the value of
  `info["terminal_obs"]` should be bootstrapped.
- **`info` always has** `truncated`, `converged` (False if an inner solver failed) and `costs`, a dict of positive terms.
  The reward is minus their sum. Environments with limits also give `violations`, a dict of booleans.
- **Units** are in the space metadata: `env.observation_space(params).to_dict()`.
- **Slow sensors.** A quantity that is not measured at every step comes with its age and a validity flag.

## Observation levels

| Level | Contents |
|---|---|
| `sensors` (default) | what the instruments report, with noise, delay and missing readings |
| `sensors_ideal` | the same instruments without noise |
| `full` | the simulator state; an upper reference, not a fair setting |

## Plant and twin

Every environment is registered twice.

| | Plant `<name>-v0` | Twin `<name>-twin-v0` |
|---|---|---|
| Meaning | stands for the real system | an engineer's model of it |
| Spaces, reward, episode length | the same | the same |
| Physics and parameters | the reference | different; listed in `pgg.mismatch(name)` |
| A policy may read | observations, reward, `done` | everything, including state and gradients |

`pgg.baselines(name)` returns the policies `random`, `rule` and `twin_mpc`.

The learning functions get the plant through a sealed handle (`mbrl.make_pair(name).plant`): every reset draws a new instance, and
reading its state or parameters raises an error.

## Tools

| Name | What it does |
|---|---|
| `pgg.make(name, **kw)` | build a registered environment; `obs_level` is accepted by all |
| `pgg.VecEnv`, `AutoReset`, `EpisodeStats`, `FreezeDone`, `History` | wrappers |
| `pgg.rollout(env, params, policy, key, num_steps, num_envs)` | one compiled `scan`; every leaf is `[time, env, ...]` |
| `pgg.evaluate(env, policy, seed, episodes)` | whole-episode statistics with paired seeds |
| `pgg.Policy(apply, init_carry)` | `apply(theta, carry, obs, done, key) -> (action, carry)`; recurrent policies are first-class |
| `pgg.twin_mpc(twin)` | particle filter plus cross-entropy planning inside the twin |
| `pgg.learn(name, algo, steps=...)` | train with `"ppo"` or `"shac"`; returns a policy and a log with the plant and twin step counts |
| `log["nonfinite_updates"]` | SHAC updates skipped because the gradient was NaN or infinite, `{"skipped", "total"}`; above 1 % (`max_nonfinite_fraction`) training stops with `NonFiniteGradientError` |
| `python -m physical_gym_gallery.mbrl.train --help` | the same from the command line, with a plant-step budget and a JSON report |
| `physical_gym_gallery.train.train_ppo(env, cfg=PPOConfig(...))` | the PPO trainer itself, feed-forward or recurrent |
| `physical_gym_gallery.mbrl.shac` | the SHAC trainer itself |
| `physical_gym_gallery.core.twin` | sensor records and an ensemble Kalman filter |

On NVIDIA GPUs with TF32 (Ampere and later), set `jax.config.update("jax_default_matmul_precision", "highest")`. The default
single-precision matrix product there is less accurate, which matters for some of the physics.

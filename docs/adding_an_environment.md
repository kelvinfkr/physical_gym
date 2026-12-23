# Adding an environment

Start with [the room example](../examples/own_environment.py). Run `python examples/own_environment.py` from the repository root.
It checks the task and compares PPO with controllers. Copy it into an importable module to change the physics.

## 1. Write the module

| Name in the module | What it is |
|---|---|
| `make_env(role="plant", obs_level="sensors")` | the environment, once as the plant and once as the twin; the methods it needs are in [api.md](api.md#writing-an-environment) |
| `MISMATCH` | A nonempty dict. Each difference needs `plant` and `twin` values. Document the `kind` and source or mark it chosen. |
| `baselines()` | `{"random": Policy, "rule": Policy}`; add `"twin_mpc": pg.twin_mpc(make_env("twin"))` if the twin has `log_likelihood` |
| `learner_view`, `learner_action`, `controller_executed` | Optional module functions. See [LearnerHooks](../physical_gym/envs/__init__.py). |
| `LEARNER_DEFAULTS` | optional: `{"ppo": {"num_envs": 256}}`, settings of `learn` for this environment. An entry `"ppo_on_rule"` replaces `"ppo"` when `on="rule"` |

Subclass `pg.Env`. Set `name` for each role, `role`, `dt_s`, `obs_level`, `obs_levels` and `differentiable`.
Keep `default_params()` and `sample_params(key)` compatible. Put the time limit in `params.horizon`, `params.max_steps` or `env.max_steps`, in that order of preference.
Use fixed-shape JAX pytrees for parameters and state. Both roles need the same time step and horizon.
Their spaces must match in `to_dict()`, including metadata and the order of nested fields.

Return `state, obs` from `reset(key, params)`. Return `state, obs, reward, done, info` from `step(state, action, key, params)`.
Draw randomness from the supplied key. Split it for independent draws. Return a scalar floating reward and scalar boolean flags.
Include `truncated`, `converged` and a dict of nonnegative scalar `costs` in `info`. Put limit flags in `violations`.
End the episode yourself and return the last observation. Set `truncated` for a time cut. If reaching a deadline is a failure in the task, terminate instead.
Keep privileged fields out of observations. See the [core contract](api.md#rules).

For `learn`, include a bounded floating `pg.spaces.Box` action. The pair flattens these actions into a vector in [-1, 1].
It fixes discrete leaves at their defaults. Baselines use batched native actions.
Optional settings include `gamma` (default 0.99), `reward_scale` and `costly_reset`.
`learner_view(obs)` returns a vector. `learner_action(u, obs)` changes a normalised action when there is no base controller.
`controller_executed(memory, action)` updates controller memory after a correction.

For `obs="belief"`, implement [an estimator](state_reconstruction.md#attaching-an-estimator-to-an-environment) for both roles.
For sampling planners, supply a way to [initialise the twin](state_reconstruction.md#starting-a-planner).
The particle controller `pg.twin_mpc` instead needs a scalar `log_likelihood(obs, state, params)`.

## 2. Register it

```python
import physical_gym as pg

pg.register_env("own-room-v0", __name__)
```

Put this call in your module. Choose a fresh plant ID matching `[A-Za-z0-9_-]+-v[0-9]+`. Reserve `-twin-vK` for the twin.
The twin takes the plant's version by default. Only the version may differ, as in `twin="own-room-twin-v2"`.
Leave `role` out of registration. Both `make_env` and `baselines` must accept any extra options. Import the module once per process.
For a module named `my_package.room`, use `--import my_package.room` with the check and comparison commands or install an [entry point](adding_an_algorithm.md#2-register-it).

Pass the plant ID to `pg.make`, `pg.baselines`, `pg.learn`, `pg.evaluate` or `pg.compare`.
For particle control pass the twin object, as in `pg.twin_mpc(pg.core.make("toy-tank-twin-v1"))`.

## 3. Check it

```python
import physical_gym as pg
import examples.own_environment            # registers own-room-v0

pg.check_env("own-room-v0")
```

```bash
python -m physical_gym.check own-room-v0 --import examples.own_environment
```

| Check | What the check samples |
|---|---|
| registration | plant, twin and the learner pair can be built and have a time limit; the line is shown only if this fails |
| interface | shapes and types stay the same, observations are finite and inside their space, `info` has `truncated`, `converged` and `costs`; flags are single booleans, costs single numbers that are not negative; `name` and `role` are right |
| pure functions | Repeated calls agree. Retracing gives close results. The environment retains no traced arrays. |
| jit and vmap | the same numbers with and without `jit`, alone, in a batch and in [`step_batch`](api.md#rules), up to rounding |
| same key, same episode | Repeating a key gives the same trajectory. Changing the key with actions fixed must change observations in both roles. A fully deterministic task fails this check. |
| time limit and reset | episodes end at the limit at the latest, `truncated` is set there only, steps are counted right, the next episode starts like a reset with the same key |
| plant and twin | Spaces, timing and trajectory structure agree. The plant is sealed. With default parameters and matched random actions, identical observations and `np.allclose` rewards fail. A difference in `sample_params` alone fails. |
| controllers are blind | On a plant replay, `random`, `rule` and any `twin_mpc` keep their actions when hidden data are scrambled and rewards randomised. |
| reconstruction is blind | If supplied, the plant estimator passes isolation and causality checks. |
| gradient | On a differentiable twin, the sum of five rewards has finite action derivatives. This sum or the sum of the final floating-point readings must respond to the five actions. The check enables smooth costs where available. |

`pg.check_env` targets paired physics tasks. A failure raises `pg.CheckFailed`. Use `raise_error=False` to inspect the report.
Inspect skipped checks. The checker samples short runs and cannot verify the physical meaning of a mismatch.

## 4. Compare methods on it

```bash
python -m physical_gym.compare own-room-v0 --import examples.own_environment --algo ppo --algo sac --steps 20000 --seeds 3 --json room.json
```

The command prints a table with your `random` and `rule` and the trained methods on the same episodes. `--json` keeps the numbers.
In Python: `print(pg.table(pg.compare("own-room-v0", {"PPO": "ppo", "SAC": "sac"}, steps=20_000, seeds=3)))`.

This table is yours alone. An environment gets into the official tables only as part of this repository, see [below](#what-we-ask-of-environments-that-join-this-repository).
Registering it submits nothing.

## 5. Test the physics

Test conservation laws and limiting cases. Check end flags at the horizon, sensor timing, and agreement with independent data or another program. Run a short training and evaluation with the observation levels you support.

## What we ask of environments that join this repository

- They register in `physical_gym/envs/__init__.py`, have tests in `tests/test_<name>.py` and a page `docs/envs/<name>.md` from [the template](envs/_template.md).
- Every parameter has a source or is marked as chosen.
- The plant has been compared with something independent: measured data or a separate program. The page gives the error.
- The reward is made of physical quantities and costs. Shaping terms are off by default.
- What was not modelled and what failed validation are written down.
- If the step cannot be differentiated, say `differentiable = False` and why.
- Every data file is listed in `DATA_LICENSES.md` with its source and licence, is small (under 1 MB) and may be redistributed. Third-party code or parameters go in
  `THIRD_PARTY_NOTICES.md`.

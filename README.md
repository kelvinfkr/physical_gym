# Physical Gym

Physical reinforcement-learning environments written in JAX; the whole training loop runs on the GPU. A controller sees only sensor readings. Each main
environment also comes with a twin, a model with known errors, which you may use to estimate the state, to plan or to train. [简体中文](README.zh.md)

**Who may use it.** Source-available, free for non-commercial research and teaching at universities and research institutions. Companies, and anyone else who is
not covered, need written permission first: please open an issue. Versions up to 0.1.1 were released under the MIT licence and stay under it. See [Licence](#licence-and-citation).

```
          action
   ┌─────────────────────────────────────────────────────────┐
   ▼                                                         │
 PLANT ──► INSTRUMENTS ──► STATE RECONSTRUCTION ──► POLICY ──┘
 scored,   noisy, late,    a mechanistic TWIN assimilates
 counted   incomplete      the readings
```

- **Plant and twin.** The plant is what a policy is scored on, and its steps are counted. The twin is free to use, and its errors are listed. The tutorial tank, CartPole
  and Pendulum have a twin too; Acrobot and the two MountainCars have none.
- **Learners.** PPO, SAC and TD3 learn on the plant; MBPO, PETS, TD-MPC2 and DreamerV3 learn a model from plant data; SHAC differentiates through the twin; iCEM and
  MPPI plan in the twin.
- **Observations.** `obs="sensors"` gives the raw readings, `obs="belief"` adds the state a filter reconstructs from them and its uncertainty, `obs="full"` the true state
  (a reference, not ranked). The classic tasks show their full state, as in Gymnasium.
- **Speed.** `reset` and `step` are pure functions, so environment and learner compile into one program. It also runs on a CPU.
- **Validation.** Each physics environment has a card that says what it was compared with, the error, and which checks failed. The tutorial tank is not validated; the
  classic tasks are compared with Gymnasium.

> **Status: early release.** Physics environments are added one at a time, each with its validation card and baselines; the [table](#environments)
> says which are here. A tutorial tank and five classic practice tasks come with them.

## Known faults of version 0.2.0

A review after the release found the faults below. They are corrected in 0.3.0. **Runs made with an affected method should be repeated then.** Except where the table says so, they concern
the training code and therefore every environment that `pg.learn` accepts: the two adaptive optics tasks, the tank and the pendulum. Smaller faults will be listed in the changelog of 0.3.0.

| Affected | What is wrong |
|---|---|
| `"ppo"`, `"ppo_twin"`, `train_ppo`; `"ppo_recurrent"` with `action_bound="tanh"` | With continuous actions, the entropy bonus is computed before the action is squashed into its range. It pushes actions towards the limits. This applies with the default settings, and so to the PPO results on this page and on the [adaptive optics page](docs/envs/adaptive_optics.md#baselines) |
| `"sac"` with `n_step` above 1 | Part of the entropy term is missing in the training target. The default, 1, is not affected |
| `"mbpo"` | Training starts on data from a model that has not been fitted yet. With `num_envs` above 1 it learns less per plant step than set. The entropy term can lose its gradient near the limits of the action |
| `"td3"` | The first update of the policy can come one update too early |
| `"sac"`, `"td3"` with a small replay buffer | The last observation of an episode that ends by the time limit can be replaced by that of another episode |
| `"shac"` | An update that is skipped because of a bad gradient still moves the policy slightly |
| `"ppo"`, `"sac"`, `"td3"`, `"mbpo"`, `"shac"` | In long runs with few parallel environments the normalisation of the observations can stop adapting |
| `"tdmpc2"` | A fractional `utd` is rounded in every iteration, so the number of updates is wrong. Where most rewards are tiny and a few are large, the large ones cannot be told apart. If every warm-up episode is shorter than the planning horizon, training windows cross episodes |
| `"dreamer"` | When two training windows overlap, runs with the same seed can differ. With `action_repeat` above 1 the warm-up is longer than set |
| `"pets"` | Every training epoch of the model misses part of the data. With a budget of one trial the returned model has never been fitted |
| `"dreamer"`, `"tdmpc2"`, `"pets"` | The number of checkpoints changes the length of the training |
| Adaptive optics, `"cem"` and `"mppi"` | In the first 14 frames of an episode the states that the estimator hands to the planner are wrong. `rule`, `lqg`, `twin_mpc` and `obs="belief"` are not affected |
| Adaptive optics, page | The table of the state estimator was measured with `rule_more_tuning`, not with `rule` as stated, and from another prior than the estimator's own; measured as stated, the errors are 96 and 101 nm instead of 100 and 105 (60 electrodes) |
| State estimators in `pg.assim` | `EnKF(taper=...)`: a sensor that is switched off for a variable can still move it. `EKF` and `Variational`: a quantity that is known exactly gets a small uncertainty |
| `python -m physical_gym.assim.blind`, `assert_blind_choice` | They miss a tuning script that imported `make` before the check began |
| `asymmetric=True` together with `on=` or `stack=` | The critic can read the hidden state of the plant. It is off by default |
| `pg.evaluate` | Its default seed, 0, is also that of `pg.learn`: pass another one, e.g. `seed=1000`. The name of a twin is scored without a warning, and wrappers around an environment are ignored |
| Loop example on this page | Bootstrap from `info["final_obs"]` only where `truncated` is true and `terminated` is not |
| Tables of the tank | One of the training seeds, 1, was also used to tune the rule. On the page of the tank, the PPO runs listed with 100,000 and 1,000,000 steps took 98,304 and 999,424 |

## Install

```bash
git clone https://github.com/kelvinfkr/physical_gym && cd physical_gym
pip install -e .            # needs jax, numpy and scipy (extra "gymnasium" for the NumPy adapters); for NVIDIA GPUs also: pip install "jax[cuda12]"
```

## Model-free: learn on the plant

```python
import physical_gym as pg

policy, log = pg.learn("toy-tank-v1", algo="ppo", steps=500_000)
print(pg.evaluate("toy-tank-v1", policy, episodes=256)["return_mean"], log["plant_steps"])
```

## Model-based: learn inside the twin, use no plant steps

```python
import physical_gym as pg

print(pg.mismatch("toy-tank-v1"))                                    # what the twin gets wrong
policy, log = pg.learn("toy-tank-v1", algo="shac", steps=1_000_000)  # gradients through the twin's physics
print(pg.evaluate("toy-tank-v1", policy, episodes=256)["return_mean"], log["plant_steps"])   # 0 plant steps
```

`python examples/model_free.py` and `python examples/model_based.py` run these two next to the baselines. On the same 256 plant
episodes, learned policies with five training seeds each, mean (range):

| Policy | Model | Plant steps to learn | Return | Worst 5% | Episodes with overflow |
|---|---|---|---|---|---|
| random | no | 0 | −37.3 | −50.4 | 56% |
| tuned rule | no | tuned on the plant, up to 3.6 million | −7.6 | −48.4 | 17% |
| twin MPC | twin | 0 | −8.5 | −49.9 | 20% |
| PPO | no | 499,712 | −9.8 (−13.0 to −7.8) | −49.6 (−50.0 to −48.8) | 24% (19% to 29%) |
| SHAC | twin | **0** (999,424 in the twin) | −7.4 (−7.5 to −7.4) | −49.1 (−49.2 to −49.0) | 17% (17% to 18%) |

This is a **demonstration on a toy problem**, not a benchmark result (`python scripts/measure_readme_table.py`). Learned policies are scored
without exploration noise. The table was measured with version 0.1.1; a second run with 0.2.0 gave −9.7 for PPO and −7.4 for SHAC (training does not repeat to the last digit). SHAC reaches the tuned rule without touching the plant; PPO differs from seed to seed and needs more steps. Twin MPC beats the rule on episodes of the twin (−4.9 against −5.7) but not on the plant, whose
valve differs from the one it plans with. Even good policies overflow in some episodes, because an unlucky
inflow can exceed what the valve lets out. Each script takes about a minute on a CPU.

## Write your own loop

The interface follows Gymnasium (names, wrappers; `step` returns its five values plus the `state`, in second place), written as pure functions: the key, the state and the
parameters are arguments, so `jit`, `vmap`, `scan` and `grad` work on it.

```python
import jax, physical_gym as pg

envs, params = pg.make_vec("toy-tank-v1", num_envs=4096)      # batched, resets itself
obs, state = envs.reset(jax.random.PRNGKey(0), params)
step = jax.jit(envs.step)
for t in range(100):
    k1, k2 = jax.random.split(jax.random.PRNGKey(t))
    action = envs.sample_action(k1, params)
    obs, state, reward, terminated, truncated, info = step(k2, state, action, params)
    # where an episode ended, obs is already the first one of the next; info["final_obs"] is the last one: bootstrap from it
```

## Plan with a model

```python
import jax, jax.numpy as jnp, physical_gym as pg

env, params = pg.make("Pendulum-v1")                      # the plant
model, mparams = pg.make("Pendulum-v1", role="twin")      # wrong mass, wrong length
obs, _ = env.reset(jax.random.PRNGKey(0), params)

state = pg.model_state(model, obs, mparams)               # what the observation says about the state
actions = jnp.zeros((20, 1))
value_and_grad = jax.jit(lambda a: pg.rollout_value_and_grad(model, state, a, mparams))
for _ in range(100):                                       # gradient ascent through the physics
    value, grad = value_and_grad(actions)
    actions = jnp.clip(actions + 0.05 * grad, -2, 2)
```

`python examples/planning.py` steers the pendulum with CEM, iCEM and MPPI through the same wrong twin (64 episodes, no learning,
one seed):

| Policy | Return | Worst 5% |
|---|---|---|
| random | −1269.7 | −1759.2 |
| CEM | −196.0 | −421.2 |
| iCEM | −162.2 | −332.7 |
| MPPI | −191.0 | −403.4 |

[docs/api.md](docs/api.md) has the details, including how to write an environment.

## Environments

![A turbulent wave, the wave added by the mirror, what is left, and the image of the star](docs/media/adaptive_optics.gif)

*`adaptive-optics-v1`, one simulated episode: the mirror is held flat for 160 ms, then the baseline rule closes the loop.*

| Environment | Status | Page |
|---|---|---|
| `adaptive-optics-v1`, `adaptive-optics-modal14-v1`: flatten a turbulent wavefront with a deformable mirror, 500 times a second | available; simulator checked against HCIPy, twin against slopes recorded on the sky | [adaptive_optics](docs/envs/adaptive_optics.md) |
| `toy-tank-v1` | available, tutorial only, not validated | [toy_tank](docs/envs/toy_tank.md) |
| `CartPole-v1`, `Pendulum-v1`, `Acrobot-v1`, `MountainCar-v0`, `MountainCarContinuous-v0` | available, practice; same constants as Gymnasium's tasks; the first two have a twin | [api](docs/api.md) |
| `loon-balloon` | in preparation | |
| `rocket-landing` | in preparation | |
| `battery-fastcharge` | in preparation | |
| `tokamak` | in preparation | |

To add an environment, see [docs/adding_an_environment.md](docs/adding_an_environment.md).

## Algorithms

| Kind | Algorithm | Model it uses | How to run it |
|---|---|---|---|
| Reference | random | no | `pg.baselines(env)["random"]` |
| Reference | rule, tuned on the plant | no | `pg.baselines(env)["rule"]` |
| Reference | rule, tuned in the twin only | twin | in development |
| Reference | do nothing | no | in development |
| Classical control | twin MPC with a state filter | twin | `pg.baselines(env)["twin_mpc"]`, `pg.twin_mpc(twin)` |
| Classical control | iCEM, MPPI | twin | `pg.learn(env, "cem")` (this is iCEM), `"mppi"`: no training; state visible: `pg.shooting_mpc(twin, config)`, also plain CEM |
| Classical control | LQG, for adaptive optics | twin | `pg.baselines("adaptive-optics-v1")["lqg"]` |
| Classical control | iLQR, gradient MPC, MPC after system identification | twin | in development |
| Model-free RL | PPO, feed-forward or recurrent | no | `pg.learn(env, "ppo", steps=...)`, `"ppo_recurrent"` |
| Model-free RL | SAC, TD3 | no | `pg.learn(env, "sac", steps=...)`, `"td3"` |
| Residual RL | any learner of this table as a correction on top of a controller | as the learner | `pg.learn(env, "td3", on="rule", scale=0.2, steps=...)` |
| Model-free RL | PPO in the twin with randomised parameters | twin | `pg.learn(env, "ppo_twin", steps=...)` |
| Model-free RL | DQN / PQN | no | in development |
| Model-based RL | SHAC: gradient through the twin | twin | `pg.learn(env, "shac", steps=...)` |
| Model-based RL | MBPO, PETS, TD-MPC2, DreamerV3 | learned | `pg.learn(env, "mbpo", steps=...)`, `"pets"`, `"tdmpc2"`, `"dreamer"` |
| Model-based RL | twin plus learned residual; physics-informed surrogate | twin + learned | in development |
| Reference (sees the true state), not ranked | MPC that knows the true state and parameters | the plant itself | in development |

End-to-end training speed has not been measured yet.

## Observations

| `obs` | What the policy sees | Status |
|---|---|---|
| `sensors` (default) | instrument readings, with noise, delay and gaps | available |
| `belief` | the readings plus the state a twin reconstructs from them, with its uncertainty | available |
| `full` | the simulator state; reference (sees the true state), not ranked | available |

`pg.make(name, obs="belief")`. How it works, how to add your own estimator and how to test it for leaks:
[docs/state_reconstruction.md](docs/state_reconstruction.md).

## Leaderboard

<!-- leaderboard:begin -->
*No official results yet.*
<!-- leaderboard:end -->

**The official evaluation is being run on 23 December 2026**; its results come with the next version. Until then only the controllers without learning
have numbers here, from 512 development episodes. **These are not official results.**

| `adaptive-optics-v1` | Return, development episodes, not official | Minus `rule`, same episodes | Plant steps used to choose settings |
|---|---|---|---|
| `twin_mpc`: predictive control in the twin | −376.2 [−387.5, −365.7] | +34.0 [+32.9, +35.1] | 0 |
| `lqg`: Kalman filter and prediction, settings from the twin | −396.9 [−408.5, −386.1] | +13.3 [+11.9, +14.7] | 0 |
| `rule`: minimum-variance control | −410.2 [−422.4, −398.8] |  | 4,608,000 |
| PPO, recurrent PPO, SAC, TD3, SHAC, MBPO, iCEM, MPPI | official evaluation in progress | | |
| TD-MPC2, DreamerV3, PETS | not run yet | | |

Brackets are 95% intervals over episodes. On the small version with 14 mirror modes PPO has a development result: it
[does not reach the rule](docs/envs/adaptive_optics.md#baselines). The rules of the evaluation: [leaderboard/README.md](leaderboard/README.md).

## Tests

```bash
pip install -e ".[test]" && pytest
```

They cover the interface, reproducibility, batching, gradients against finite differences, the sealed plant, SHAC and the planners
against the exact solution of a linear-quadratic problem, the estimators against the exact posterior of a linear problem, and the practice tasks step by step against Gymnasium.

Known deviation: `Pendulum-v1` against Gymnasium 1.4.0, whole episodes in 64 bit: on a CPU the state differs by up to 1.2e-9 and the reward by up to 4.3e-9, rounding that accumulates
over 200 steps; single steps agree to rounding. The limit of the test for this task is 1e-7 (1e-9 for CartPole and Acrobot), as in 0.1.0, and it passes.

## Licence and citation

[Physical Gym Academic and Research License 1.0](LICENSE), with a [Chinese translation](LICENSE.zh.md); the English text decides. Data files, where they come from and
their terms: [DATA_LICENSES.md](DATA_LICENSES.md). Work of others: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
To cite, use [CITATION.cff](CITATION.cff).

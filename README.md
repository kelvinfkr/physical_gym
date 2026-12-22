# physical_gym_gallery

**Physics environments in pure JAX for model-based and model-free reinforcement learning.** [简体中文](README.zh.md)

In a real plant every step is expensive, the state is hidden behind instruments, and engineers already have a model that is almost
right. This gallery keeps that structure:

```
          action
   ┌─────────────────────────────────────────────────────────┐
   ▼                                                         │
 PLANT ──► INSTRUMENTS ──► STATE RECONSTRUCTION ──► POLICY ──┘
 scored,   noisy, late,    a mechanistic TWIN assimilates
 counted   incomplete      the readings
```

- **Every environment is a pair**: the *plant* you are scored on, and a *twin* with registered errors that you may use freely.
- **Model-free or model-based from the first line.** PPO learns on the plant; SHAC differentiates through the twin; CEM, iCEM and MPPI plan in it.
- **The state is not handed out.** `obs="sensors"` gives the raw readings, `obs="belief"` adds the state a filter reconstructs from them with
  its uncertainty, `obs="full"` the truth, as an upper reference.
- **Runs entirely on the accelerator.** `reset` and `step` are pure functions; a whole training run is one `jit`. CPU works too.
- **Physics you can check.** Each environment has a validation card: what it was compared with, the error, and what failed.

> **Status: early release.** Physics environments are added one at a time, each with its validation card and baselines; the [table](#environments)
> says which are here. A tutorial tank and five classic practice tasks come with them.

<!-- website: link goes here once the page is online -->

## Install

```bash
git clone https://github.com/kelvinfkr/physical_gym_gallery && cd physical_gym_gallery
pip install -e .            # needs only jax and numpy (extra "gymnasium" for the NumPy adapters); for NVIDIA GPUs also: pip install "jax[cuda12]"
```

## Model-free: learn on the plant

```python
import physical_gym_gallery as pgg

policy, log = pgg.learn("toy-tank-v1", algo="ppo", steps=500_000)
print(pgg.evaluate("toy-tank-v1", policy, episodes=256)["return_mean"], log["plant_steps"])
```

## Model-based: learn inside the twin, use no plant steps

```python
import physical_gym_gallery as pgg

print(pgg.mismatch("toy-tank-v1"))                                    # what the twin gets wrong
policy, log = pgg.learn("toy-tank-v1", algo="shac", steps=1_000_000)  # gradients through the twin's physics
print(pgg.evaluate("toy-tank-v1", policy, episodes=256)["return_mean"], log["plant_steps"])   # 0 plant steps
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
without exploration noise. SHAC reaches the tuned rule without touching the plant; PPO differs from seed to seed and needs more steps. Twin MPC beats the rule on episodes of the twin (−4.9 against −5.7) but not on the plant, whose
valve differs from the one it plans with. Even good policies overflow in some episodes, because an unlucky
inflow can exceed what the valve lets out. Each script takes about a minute on a CPU.

## Write your own loop

The interface follows Gymnasium (names, five return values, wrappers), written as pure functions: the key, the state and the
parameters are arguments, so `jit`, `vmap`, `scan` and `grad` work on it.

```python
import jax, physical_gym_gallery as pgg

envs, params = pgg.make_vec("toy-tank-v1", num_envs=4096)      # batched, resets itself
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
import jax, jax.numpy as jnp, physical_gym_gallery as pgg

env, params = pgg.make("Pendulum-v1")                      # the plant
model, mparams = pgg.make("Pendulum-v1", role="twin")      # wrong mass, wrong length
obs, _ = env.reset(jax.random.PRNGKey(0), params)

state = pgg.model_state(model, obs, mparams)               # what the observation says about the state
actions = jnp.zeros((20, 1))
value_and_grad = jax.jit(lambda a: pgg.rollout_value_and_grad(model, state, a, mparams))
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

| Environment | Status | Page |
|---|---|---|
| `toy-tank-v1` | available, tutorial only, not validated | [toy_tank](docs/envs/toy_tank.md) |
| `loon-balloon-v0`: keep a stratospheric balloon on station by choosing winds | coming next | |
| `rocket-landing-v0`: land a booster on a moving deck | coming next | |
| `adaptive-optics-v1`: flatten a turbulent wavefront with a deformable mirror | coming next | |
| `battery-fastcharge-v1`: charge a lithium-ion cell fast without plating | coming next | |
| `tokamak-v2`: hold the shape and position of a fusion plasma | coming next | |
| `CartPole-v1`, `Pendulum-v1`, `Acrobot-v1`, `MountainCar-v0`, `MountainCarContinuous-v0` | available, practice; same constants as Gymnasium's tasks; the first two have a twin | [api](docs/api.md) |

To add an environment, see [docs/adding_an_environment.md](docs/adding_an_environment.md).

## Algorithms

| Kind | Algorithm | Model it uses | How to run it |
|---|---|---|---|
| Reference | random | no | `pgg.baselines(env)["random"]` |
| Reference | rule, tuned on the plant | no | `pgg.baselines(env)["rule"]` |
| Reference | do nothing | no | in development |
| Classical control | twin MPC with a state filter | twin | `pgg.baselines(env)["twin_mpc"]`, `pgg.twin_mpc(twin)` |
| Classical control | CEM, iCEM, MPPI | twin | state visible: `pgg.shooting_mpc(twin, config)`; hidden: `python -m physical_gym_gallery.mbrl.train --algo mpc` |
| Classical control | LQR / LQG, iLQR, gradient MPC, MPC after system identification | twin | in development |
| Model-free RL | PPO, feed-forward or recurrent | no | `pgg.learn(env, "ppo", steps=...)` |
| Model-free RL | SAC, TD3, DQN / PQN, residual RL, domain randomisation in the twin | no / twin | in development |
| Model-based RL | SHAC: gradient through the twin | twin | `pgg.learn(env, "shac", steps=...)` |
| Model-based RL | MBPO, PETS, TD-MPC2, DreamerV3 | learned | in development |
| Model-based RL | twin plus learned residual; physics-informed surrogate | twin + learned | in development |
| Upper limit, not ranked | MPC that knows the true state and parameters | the plant itself | in development |

End-to-end training speed has not been measured yet.

## Observations

| `obs` | What the policy sees | Status |
|---|---|---|
| `sensors` (default) | instrument readings, with noise, delay and gaps | available |
| `belief` | the readings plus the state a twin reconstructs from them, with its uncertainty | available |
| `full` | the true simulator state; an upper reference only | available |

`pgg.make(name, obs="belief")`. How it works, how to add your own estimator and how to test it for leaks:
[docs/state_reconstruction.md](docs/state_reconstruction.md).

## Leaderboard

<!-- leaderboard:begin -->
| Environment | random | tuned rule | MPC on the twin | PPO | SAC | SHAC | MBPO | TD-MPC2 | DreamerV3 | knows the true state (not ranked) |
|---|---|---|---|---|---|---|---|---|---|---|
| `battery-fastcharge-v1` | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| `loon-balloon-v0` | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| `rocket-landing-v0` | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| `adaptive-optics-v1` | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| `tokamak-v2` | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
<!-- leaderboard:end -->

No official results yet; the evaluation program comes with the first ones. Rules: [leaderboard/README.md](leaderboard/README.md).

## Tests

```bash
pip install -e ".[test]" && pytest
```

They cover the interface, reproducibility, batching, gradients against finite differences, the sealed plant, SHAC and the planners
against the exact solution of a linear-quadratic problem, the estimators against the exact posterior of a linear problem, and the practice tasks step by step against Gymnasium.

## Licence and citation

Code: [MIT](LICENSE). Data: [DATA_LICENSES.md](DATA_LICENSES.md). Third-party work: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
To cite, use [CITATION.cff](CITATION.cff).

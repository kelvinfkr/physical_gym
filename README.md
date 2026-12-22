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
 counted   incomplete      the readings (coming next)
```

- **Every environment is a pair**: the *plant* you are scored on, and a *twin* with registered errors that you may use freely.
- **Model-free or model-based from the first line.** PPO learns on the plant; SHAC differentiates through the twin; MPC plans in it.
- **Runs entirely on the accelerator.** `reset` and `step` are pure functions; a whole training run is one `jit`. CPU works too.
- **Physics you can check.** Each environment has a validation card: what it was compared with, the error, and what failed.

> **Status: first release, framework only.** It contains one tutorial environment, a toy tank. The five physics environments
> below are being ported and are added one at a time, each with its validation card and baselines.

## Install

```bash
git clone https://github.com/kelvinfkr/physical_gym_gallery && cd physical_gym_gallery
pip install -e .            # needs only jax and numpy; for NVIDIA GPUs also: pip install "jax[cuda12]"
```

## Model-free: learn on the plant

```python
import physical_gym_gallery as pgg

policy, log = pgg.learn("toy-tank-v0", algo="ppo", steps=500_000)
print(pgg.evaluate("toy-tank-v0", policy, episodes=256)["return_mean"], log["plant_steps"])
```

## Model-based: learn inside the twin, use no plant steps

```python
import physical_gym_gallery as pgg

print(pgg.mismatch("toy-tank-v0"))                                    # what the twin gets wrong
policy, log = pgg.learn("toy-tank-v0", algo="shac", steps=1_000_000)  # gradients through the twin's physics
print(pgg.evaluate("toy-tank-v0", policy, episodes=256)["return_mean"], log["plant_steps"])   # 0 plant steps
```

`python examples/model_free.py` and `python examples/model_based.py` run these two next to the baselines, on the same 256 plant
episodes:

| Policy | Model | Plant steps to learn | Return | Worst 5% | Episodes with overflow |
|---|---|---|---|---|---|
| random | no | 0 | −37.3 | −50.4 | 56% |
| tuned rule | no | tuned on the plant, up to 3.6 million | −7.6 | −48.4 | 17% |
| twin MPC | twin | 0 | −9.8 | −50.1 | 24% |
| PPO | no | 499,712 | −9.8 | −49.8 | 24% |
| SHAC | twin | **0** (999,424 in the twin) | −7.6 | −49.6 | 18% |

This is a **demonstration with one training seed on a toy problem**, not a benchmark result. SHAC reaches the tuned rule
without touching the plant; PPO and twin MPC do not reach it here. Even good policies overflow in some episodes, because an unlucky
inflow can exceed what the valve lets out. Each script takes about a minute on a CPU.

## Write your own loop

```python
import jax, physical_gym_gallery as pgg

env = pgg.VecEnv(pgg.AutoReset(pgg.make("toy-tank-v0")), num_envs=4096)
params = env.default_params()
step = jax.jit(env.step)
state, obs = jax.jit(env.reset)(jax.random.PRNGKey(0), params)
for t in range(100):
    k1, k2 = jax.random.split(jax.random.PRNGKey(t))
    state, obs, reward, done, info = step(state, env.sample_actions(k1, params), k2, params)
```

The full contract is in [docs/api.md](docs/api.md). A Gymnasium-style interface (`terminated` / `truncated`, same names for spaces and
wrappers) is coming next.

## Environments

| Environment | Status | Page |
|---|---|---|
| `toy-tank-v0` | available, tutorial only, not validated | [toy_tank](docs/envs/toy_tank.md) |
| `battery-fastcharge-v0`: charge a lithium-ion cell fast without plating | coming next | |
| `loon-balloon-v0`: keep a stratospheric balloon on station by choosing winds | coming next | |
| `rocket-landing-v0`: land a booster on a moving deck | coming next | |
| `adaptive-optics-v0`: flatten a turbulent wavefront with a deformable mirror | coming next | |
| `tokamak-shape-v0`: hold the shape and position of a fusion plasma | coming next | |
| CartPole, Pendulum and other practice problems | coming next | |

To add one, see [docs/adding_an_environment.md](docs/adding_an_environment.md).

## Algorithms

| Algorithm | Uses a model? | Status | End-to-end steps/s on one L40S |
|---|---|---|---|
| PPO (feed-forward or recurrent) | no | available | not measured |
| SHAC: gradient through the twin | the twin | available | not measured |
| Twin MPC: particle filter + cross-entropy planning | the twin, no learning | available | not measured |
| MBPO | learned from data | in development | not measured |
| CEM / MPPI, PETS, TD-MPC2, DreamerV3 | learned from data | in development | not measured |

## Observations

| `obs_level` | What the policy sees | Status |
|---|---|---|
| `sensors` (default) | instrument readings, with noise, delay and gaps | available |
| `belief` | the state a twin reconstructs from those readings, with its uncertainty | coming next |
| `full` | the true simulator state; an upper reference only | available |

## Leaderboard

<!-- leaderboard:begin -->
| Environment | random | tuned rule | twin MPC | PPO (model-free) | model-based RL |
|---|---|---|---|---|---|
| `battery-fastcharge-v0` | not run | not run | not run | not run | not run |
| `loon-balloon-v0` | not run | not run | not run | not run | not run |
| `rocket-landing-v0` | not run | not run | not run | not run | not run |
| `adaptive-optics-v0` | not run | not run | not run | not run | not run |
| `tokamak-shape-v0` | not run | not run | not run | not run | not run |
<!-- leaderboard:end -->

Rules and the submission format: [leaderboard/README.md](leaderboard/README.md).

## Tests

```bash
pip install -e ".[test]" && pytest
```

They cover the interface, reproducibility, batching, gradients against finite differences, the sealed plant, and SHAC against the
exact solution of a linear-quadratic problem.

## Licence and citation

Code: [MIT](LICENSE). Data: [DATA_LICENSES.md](DATA_LICENSES.md). Third-party work: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
To cite, use [CITATION.cff](CITATION.cff).

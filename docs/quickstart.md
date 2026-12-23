# From installation to your own method

Run shell commands from the repository root after cloning. Keep the Python blocks in one session.

## 1. Install

Use Python 3.10 or later. Skip the clone if you already have the project.

```bash
git clone https://github.com/kelvinfkr/physical_gym && cd physical_gym
python -m pip install -e .
python -m pip install "jax[cuda12]"     # only for an NVIDIA GPU
```

## 2. Run an environment

```python
import jax, physical_gym as pg

env, params = pg.make("toy-tank-v1")
reset_key, action_key, step_key = jax.random.split(jax.random.PRNGKey(0), 3)
obs, state = env.reset(reset_key, params)
action = env.sample_action(action_key, params)
obs, state, reward, terminated, truncated, info = env.step(step_key, state, action, params)
print(obs, reward)
```

Give each random operation a fresh key. Pass `state` back to `step`. The policy may read `obs` and the episode start signal.
Reset when `terminated` or `truncated` is true. Overflow terminates the tank episode. The time limit truncates it.

The gauge first reports after step 2. Check `level_valid` before using `level`. Its age is in seconds.
The valve controls outflow. A positive `measure` requests a paid sample. The learning interface holds it at 0.
For a filtered estimate, use `pg.make("toy-tank-v1", obs="belief")`.

Here `params` fixes median inflow and valve capacity. Reset still draws the initial level, inflow and leak.
Use `randomize=True` to draw new parameters too. For a batch, try `pg.make_vec("toy-tank-v1", num_envs=4096)`.
JAX can compile and batch steps. To differentiate a return, use floating actions and a scalar objective as in [planning](algorithms.md#plan-with-a-model-yourself).

## 3. Train with a budget of 10,000 steps

```python
policy, log = pg.learn("toy-tank-v1", "ppo", steps=10_000)
score = pg.evaluate("toy-tank-v1", policy, episodes=256)
print(log["plant_steps"], score["return_mean"], score["worst_5pct"], score["violation_rate"])
```

`violation_rate` is a dictionary: for each limit the share of episodes that broke it, here `{"overflow": ...}`. The score is `return_mean`.

PPO takes one rollout here (8,192 steps). The battery needs at least 16,384 with its defaults. For a policy trained with `obs="belief"`, pass it to `pg.evaluate` too.
[Methods](algorithms.md) have different minimum budgets. Omit `steps` for `"cem"` and `"mppi"`.
SHAC uses twin steps for training. Its score below still comes from the plant.

```python
policy_twin, log_twin = pg.learn("toy-tank-v1", "shac", steps=200_000)      # these are steps of the twin
print(log_twin["plant_steps"], pg.evaluate("toy-tank-v1", policy_twin, episodes=256)["return_mean"])
```

## 4. Compare and read the table

```python
methods = {"PPO": "ppo", "SHAC in the twin": dict(algo="shac", steps=200_000)}
result = pg.compare("toy-tank-v1", methods, steps=10_000, seeds=3)
print(pg.table(result))
```

| Column | How to read it |
|---|---|
| Return | Mean over training seeds and episodes with a 95% interval. Compare policies on the same task. Higher is better. |
| Minus rule | Paired difference on the same episodes. An interval containing 0 leaves the direction uncertain. |
| Worst 5% | Average the lowest 5% of returns within each run, then average across runs. |
| Violates ... | Fraction of episodes with at least one violation of that limit. |
| Training seeds | Number of runs. A supplied policy is scored once. |
| Plant steps | Mean plant steps per training run, including warm-up. |
| Twin steps | Mean training steps in the supplied model. |
| Model steps, Network steps | Steps in a model that the method learned itself, or in a network passed as `model=`. Shown when nonzero. |

`compare` trains each named learner again. It adds `random` and the reference controller and scores all rows on the same episodes.
`Sees` appears when a method specifies `obs`. The table omits planning work per decision. For twin planners see `log["twin_steps_per_decision"]`.
The intervals resample seeds and episodes separately. The [leaderboard](../leaderboard/README.md) describes a separate evaluation protocol.

## 5. Bring your own method

[The example](../examples/own_algorithm.py) registers a linear policy search as `linear_cem`. The second command imports that module again in a new process.

```bash
python examples/own_algorithm.py
python -m physical_gym.compare toy-tank-v1 --algo ppo --algo linear_cem --steps 10000 --seeds 3 --import examples.own_algorithm
```

How it works: [adding_an_algorithm.md](adding_an_algorithm.md). Your own environment: [adding_an_environment.md](adding_an_environment.md) and
[`examples/own_environment.py`](../examples/own_environment.py).

## 6. Use a neural network as the environment

Five steps: record transitions, fit, check, train or plan inside the network, score on the plant.

```python
import physical_gym as pg

env = "Pendulum-v1"
net, fit = pg.fit_surrogate(env, data="plant", steps=20_000, kind="residual", members=3, hidden=(64, 64), iterations=3000)      # records 20,000 plant steps and fits
print(pg.check_surrogate(env, net))                    # error after 1, 5 and 20 steps on new episodes, beside the twin
methods = {"SAC in the network": dict(algo="sac", model=net, steps=30_000),
           "planning in the network": dict(algo="cem", model=net, samples=64, elites=8, iterations=3, particles=6)}
print(pg.table(pg.compare(env, methods, steps=30_000, seeds=1, episodes=16, against="random")))      # scored on the plant
```

This takes about 4 minutes on a CPU. One run gave −184 for SAC, −187 for planning and −1,380 for random actions, with 19,968 plant steps for the fit. The check takes plant steps too and prints how many.
Do not train in a network whose error after 20 steps is close to that of the row `no change`. `Plant steps` in the table holds the steps used for the fit.
Networks that come with trained weights need no fit: pass the name, `model="battery-fastcharge-pinn-v1"`. They are listed under [network environments](envs/pinn.md).
Your own network, equations and data: [surrogates.md](surrogates.md).

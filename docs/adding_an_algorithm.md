# Adding a learning method

Run `python examples/own_algorithm.py` from the repository root. [The example](../examples/own_algorithm.py) searches for the weights of a linear policy.
Copy it into an importable module to try another training loop.

## 1. Write the module

This is a signature sketch. Use a dataclass so the runner can discover the fields.

```python
from dataclasses import dataclass

@dataclass
class Config: ...                                     # the settings, all with defaults

def train(pair, cfg, key, steps): ...                 # -> policy, snapshots, curves, used
def make_act(pair, cfg): ...                          # -> act, memory
```

**`train`** gets

| Argument | What it is |
|---|---|
| `pair.plant` | the sealed plant: actions in [-1, 1], a new instance at every reset, no access to state or parameters |
| `pair.twin`, `pair.twin_sample(key)` | The twin uses the same actions. Draw its parameters with `pair.twin_sample(key)`. Log twin steps separately. Check `pair.differentiable` before using gradients. |
| `pair.gamma`, `pair.reward_scale` | discount and factor on the reward for training |
| `pair.episode_steps` | time limit |
| `steps` | budget of plant steps |

and returns

| Value | What it is |
|---|---|
| `policy` | Policy parameters as a JAX pytree. Keep sealed plant state out of the policy and snapshots. |
| `snapshots` | the same with a leading axis of checkpoints; with one checkpoint `jax.tree.map(lambda x: x[None], policy)` |
| `curves` | dict of training curves |
| `used` | dict with `real_steps` (plant steps taken), `num_checkpoints`, `checkpoint_real_steps`; also `twin_steps`, `model_steps` where they apply, and `state` if training can be resumed |

Use `from physical_gym.mbrl import VecPlant`. With `vp = VecPlant(pair.plant, n)`, call `state, obs = vp.reset(key)`.
Then call `state, obs, reward, done, info = vp.step(state, actions, key)`. Actions have shape `(n, pair.plant.act_dim)`.
Split the key for each operation. Each vector step adds `n` to `state.real_steps`, including warm-up. An explicit reset starts a new counter.
Sum across explicit resets. Automatic resets preserve the count.

For a finished slot, `obs` already belongs to the next episode. Store `info["terminal_obs"]` as the successor for that transition.
Bootstrap on time cuts (`info["truncated"]`), never on true termination. The [table of flags](api.md#end-of-an-episode) shows the names in each interface. The plant passes through `truncated`, `costs` and `violations` when present.

**Observation shapes.** Training gets the pair's observations.
For vector input use `from physical_gym.train import ObsFlattener`, then `see = ObsFlattener(vp.observation_space())` and `see(obs)`.
It keeps batch and time axes and follows the declared field order. It replaces nonfinite `Box` values, clips them and one-hot encodes `Discrete` fields with up to 64 choices.
`flat_obs=False` skips only the runner's final flattening for `make_act`. Check `vp.observation_space()` first.
A controller, `stack > 1`, `scale != 1`, nonzero `reward_shift` or a learner view or action hook can already produce a vector.

**`make_act(pair, cfg)`** returns a function for one observation and initial memory.
Return `(act, None)` for `act(policy, obs, key) -> action`.
With memory use `act(policy, memory, obs, first, key) -> (action, memory)`.
Initial memory can be a pytree or a function of the policy parameters. Reset memory on `first`.
Return a vector of shape `(pair.plant.act_dim,)` in [-1, 1]. The runner batches the function and decodes actions.

**Checks on return.** Only `real_steps` is subject to the plant budget. Report nonnegative integer counts for plant, twin and learned model work.
Return at least one checkpoint. Give each snapshot leaf a leading axis of length `num_checkpoints`.
Provide the same number of nondecreasing `checkpoint_real_steps` between 0 and `real_steps`.
The guard closes the borrowed plant when `train` returns. Do all plant interaction inside training.
The runner supplies the run seed if `Config` has a `seed` field. These checks catch mistakes in cooperative code.

## 2. Register it

```python
import physical_gym as pg

pg.register_algo("linear_cem", __name__)
```

Place this in your module. Choose a fresh name and use one import path per process. Reloading the module or rerunning the registration cell raises `ValueError`.
You can also register a module object or import path from a separate module. Use the `config`, `train` and `make_act` keywords to name different definitions.
For automatic command-line discovery, add an entry point to the installed package's `pyproject.toml`.

```toml
[project.entry-points.physical_gym]
my_package = "my_package"            # a module whose import registers everything
```

In Python, import your module or call `pg.load_plugins()`. To run the examples below in a fresh session, use these imports.

```python
import physical_gym as pg
import examples.own_algorithm
```

The checkpoint runner requires an environment, method and plant budget. This command uses the bundled example.

```bash
python -m physical_gym.mbrl.train --env toy-tank-v1 --algo linear_cem --budget 10000 --import examples.own_algorithm
```

Use `pg.learn` for the `on`, `scale` and `stack` options. Use `obs="belief"` only where both roles support it.

## 3. Check it

```python
pg.check_algo("linear_cem")
```

The default check trains twice on the tank. It counts plant steps, checks the budget, runs `evaluate` and checks for plant calls during scoring.
It compares actions and returns within tolerance. Use `env=` and `steps=` if your method needs another task or a larger budget.

```bash
python -m physical_gym.check --algo linear_cem --import examples.own_algorithm
```

## 4. Compare it

```python
result = pg.compare("toy-tank-v1", {"linear CEM": "linear_cem", "PPO": "ppo"}, steps=100_000, seeds=5)
print(pg.table(result))
```

This trains each learner with five seeds and scores all of them on the same episodes. The [columns](quickstart.md#4-compare-and-read-the-table) are explained in the quickstart. The same from the shell, with the numbers kept in a file:

```bash
python -m physical_gym.compare toy-tank-v1 --import examples.own_algorithm --algo linear_cem --algo ppo --steps 100000 --seeds 5 --json tank.json
```

| | Your comparison | The [leaderboard](../leaderboard/README.md) |
|---|---|---|
| Made by | `pg.compare` or the command above | the maintainers, once per method |
| Episodes | drawn from `episode_seed`, which you can change | a sealed set, the same for every method |
| Settings | whatever you pass | searched before, with a limit on the search |
| Training seeds | `seeds=` | ten |
| Says "Unofficial" | yes | no |

Registering a method or an environment submits nothing. Each table covers one task; returns of different tasks cannot be compared.

To compare with an official row, follow [reproduce/](../reproduce/README.md) to train it with its registered settings.
Score both policies on the same development episodes. The official evaluation instances are not public yet.

## 5. Stop and resume

Give `Config` a field `start` and return everything the next run needs as `used["state"]`: weights, optimiser, replay buffer, random key, and
the state of the plants if a run may stop in the middle of an episode. It comes back as `log["state"]`:

```python
policy, log = pg.learn("toy-tank-v1", "linear_cem", steps=50_000)
pg.save("run.pkl", log["state"])
policy, log = pg.learn("toy-tank-v1", "linear_cem", steps=50_000, seed=1, start=pg.load("run.pkl"))    # 50,000 more
```

Add `plant_steps` across calls. The example resumes the search distribution with a new seed.
Only load trusted files. `pg.load` uses pickle. The built-in methods have no common resume option.

## Using a network in place of the twin

A learned model for planning, a simulator for training and the forecast of a filter have different interfaces.

### Train or plan in a network with `model=`

`pg.learn(env, algo, model=...)` puts a network in the place of both simulators: every step of training or planning is a step of the network, the plant is
not touched, and the score is still taken on the plant with `pg.evaluate`. `model` is one of three things:

- the name of an environment whose physics is a network trained on the equations, such as `"battery-fastcharge-pinn-v1"` ([network environments](envs/pinn.md));
- a network fitted to steps of the plant or the twin with `pg.fit_surrogate`, or your own one ([surrogates](surrogates.md));
- your own loss and equations, as in [the pendulum example](surrogates.md#a-pendulum-driven-by-a-network).

A method added with `register_algo` needs no change: `pair.plant` and `pair.twin` that it receives are both the network, and the log counts `surrogate_steps` apart from `plant_steps`.

### Plan with learned dynamics

For a built-in example use [PETS](../physical_gym/mbrl/pets.py). It fits an ensemble from plant transitions and scores action sequences inside that model.
[MBPO](../physical_gym/mbrl/mbpo.py) uses model rollouts to train a policy. Neither changes the registered twin.
If you want to avoid the supplied filter, collect sensor observations. For a hidden state, initialise a latent state from reading and action history.

The objective takes `N` action sequences in [-1, 1] with shape `(N, horizon, act_dim)`. Return scores of shape `(N,)` to maximise.
`predict(weights, x, action)` returns a fixed-shape next state, a scalar reward and a scalar JAX boolean.
For a continuing model use `jnp.bool_(False)` because `~False` is an integer in Python.
This example still calls `predict` after the ending step but ignores later rewards. For stochastic predictions split the key for each draw.

```python
import jax
import jax.numpy as jnp
from physical_gym.mbrl.planners import CEMConfig, make_planner

def network_planner(predict, act_dim):
    def objective(weights, x0, candidates, key):
        def score(actions):
            def step(carry, action):
                x, alive = carry
                x, reward, done = predict(weights, x, action)
                return (x, alive & ~done), jnp.where(alive, reward, 0.0)

            _, rewards = jax.lax.scan(step, (x0, jnp.bool_(True)), actions)
            return rewards.sum()

        return jax.vmap(score)(candidates)

    return make_planner(CEMConfig(), objective, act_dim)
```

In `make_act`, build the planner with `pair.plant.act_dim`. Reset the plan with `planner.init()` on `first`.
Call `action, plan, info = planner.plan(weights, x0, plan, key)`. Return the normalised action and carry the new plan. Update `x0` from the next readings.

For a standalone `pg.Policy`, use `from physical_gym.mbrl.planners import make_mpc`. `mpc = make_mpc(planner)` shares weights across the batch.
Start with `plans = mpc.init(n)`. `actions, plans, info = mpc.act(weights, x0, plans, first, key)` resets each plan on `first`.
Return native actions with `jax.vmap(pair.twin.decode)(actions)`.
See [the PETS action function](../physical_gym/mbrl/pets.py). Count training rollouts in `model_steps` and report planning work per decision separately.

### Forecast of a filter

Implement [`assim.TwinModel`](state_reconstruction.md#attaching-an-estimator-to-an-environment) with the network as the transition and a sensor model.
Pass explicit noise to the transition. Supply a mapping from filter samples to planner states when they differ.

Check predictions over many steps on episodes that were not used for the fit, then score the policy on the plant with the observation setting of the training.
Say which data trained the network, count the plant samples among them and keep evaluation episodes out of the fit.

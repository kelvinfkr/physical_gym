# Learning methods and planners

Use the plant ID in `policy, log = pg.learn(env, algo, steps=...)`. The policy can go straight to `pg.evaluate`.
For planners, omit `steps`. They return an empty `log["curves"]`.

To train a [leaderboard](../leaderboard/README.md) row, use [reproduce/](../reproduce/README.md).
The official learners have extra settings for holding actions, penalising violations, shaping rewards with a potential,
widening the twin's prior and clipping Gaussian actions in PPO. `pg.learn` does not have all of them.

| `algo` | Kind | `steps` counts | Settings to look at first (default) |
|---|---|---|---|
| `"ppo"` | model-free, on-policy, with a GRU | plant steps | `num_envs` (64), `num_steps` (128), `lr` (1e-3), `ent_coef` (0.01), `recurrent` (True) |
| `"ppo_recurrent"` | PPO with memory, clipped Gaussian actions and a large value clipping threshold | plant steps | `num_envs` (32), `num_steps` (128), `lr` (3e-4), `hidden_dim` (64), `vf_clip_eps` (1e9) |
| `"sac"` | model-free, off-policy, maximum entropy | plant steps | `num_envs` (1), `grad_steps` (1), `lr` (3e-4), `init_log_std` (0), `n_step` (1) |
| `"td3"` | model-free, off-policy, deterministic policy | plant steps | `expl_noise` (0.1), `lr` (3e-4), `noise_corr` (0) |
| `"mbpo"` | SAC on short rollouts of a learned ensemble | plant steps | `updates_per_step` (20), `rollout_schedule`, `model_train_steps` (500) |
| `"pets"` | ensemble of learned models, plans with CEM at every step | plant steps | `horizon` (25), `samples` (400), `action_repeat` (1) |
| `"tdmpc2"` | latent model without decoder, plans with MPPI and a learned value | plant steps | `horizon` (3), `utd` (1), `action_repeat` (1), `history` (1) |
| `"dreamer"` | DreamerV3, small, for vectors | plant steps | `train_ratio` (256), `imag_length` (15), `entropy` (3e-4), `action_repeat` (1) |
| `"shac"` | gradient through the physics of the twin | twin steps | `horizon` (32), `num_envs` (64), `actor_lr` (2e-3), `hidden` (64, 64) |
| `"ppo_twin"` | PPO in the twin, parameters drawn anew for every episode | twin steps | as `"ppo"` |
| `"cem"`, `"mppi"` | iCEM or MPPI in the twin, starting from an estimate or an observed state | none | `horizon` (25), `samples` (200), `iterations` (5), `particles` (16) |

These are general settings for `pg.learn`. Both `ppo` and `ppo_twin` switch to feed-forward networks on optics and battery.
They use `hidden_dim=128` and `num_minibatches=8`. Optics uses `num_envs=256, num_steps=32, ent_coef=0.0`.
Battery uses `num_envs=256, num_steps=64, ent_coef=0.001`.

`"ppo"` and `"ppo_twin"` take whole rollouts of `num_envs * num_steps`. The default is 8,192 steps on the tank and optics, 16,384 on the battery.
`"ppo_recurrent"` can shrink its 4,096-step rollout to fit. SHAC needs at least 2,048 twin steps by default.
SAC needs at least `num_envs` steps and rounds down to whole batches. Random warm-up counts. Read `log["plant_steps"]` and `log["twin_steps"]` for actual counts.

Pass overrides as keywords to `pg.learn`. The method selects a config class and applies task defaults before your overrides.
See [learn](../physical_gym/agents.py), [PPOConfig](../physical_gym/train/ppo.py), [SHACConfig](../physical_gym/mbrl/shac.py),
[planner settings](../physical_gym/mbrl/planners.py) and the [method registry](../physical_gym/mbrl/train.py).

## Which one to try first

- To train without plant steps, try `"shac"` with a differentiable twin or `"ppo_twin"`.
- To use a controller, try `on="rule", scale=0.2`. Zero correction preserves continuous actions within bounds. Discrete actions stay at their defaults even if the controller chose otherwise.
  On the tank `pg.learn` fixes `measure=0`. A native policy can request a measurement.
- To learn from plant transitions, try `"sac"` or `"td3"` for a policy, or `"pets"` for an ensemble and planner.
- For delayed readings, try `obs="belief"`, `"ppo_recurrent"` or `stack=4`.

## Options for learners

| Option | Meaning |
|---|---|
| `obs="belief"` | Adds estimates and uncertainty when both roles support them. Score with `pg.evaluate(env, policy, obs="belief")`. On the rocket and the balloon the network gets [part of them](state_reconstruction.md#what-reaches-the-network-on-the-rocket-and-the-balloon). |
| `on="rule", scale=0.2` | learn a correction, at most 0.2 of half the action range, that is added to the action of a controller from `pg.baselines(env)` |
| `stack=4` | Current input and prior readings. Reset repeats the initial frame. Past frames omit belief entries. |
| `reward_shift` | Subtracted during training. Use only for fixed-length episodes. Otherwise the shift can reward early or late endings. |
| `gamma` | Sets the pair discount shown in `log["gamma"]` for learners. An explicit TD-MPC2 `discount` takes precedence. PETS uses `plan_gamma` for search. |
| `seed` | Sets the training key. Use separate seeds for training, tuning and evaluation. |

For `"cem"` and `"mppi"`, omit `obs`, `stack`, `reward_shift` and `steps`. Use `plan_gamma` for the planning discount.
On hidden-state tasks the planner uses the twin estimator. For corrections with `on` and `scale`, the controller must also appear in the core twin’s `baselines()`.
The tank has no such method. On optics the twin offers `rule` but omits `lqg`. Leave out `on` in those unsupported cases.
iCEM takes the first action of its best final candidate. MPPI takes the first action of its weighted plan.

Planning still uses random keys during evaluation. TD-MPC2 samples from its elites by default. `act_mean=True` uses the final plan mean.
PETS, iCEM and MPPI sample candidates. Another `search_batch`, device or JAX version rounds differently and can change single episodes, so compare means. Dreamer uses the actor mean given a sampled latent state.
PPO, SHAC, SAC, MBPO and TD3 omit action exploration during scoring.

To use your own dynamics, see [using a network in place of the twin](adding_an_algorithm.md#using-a-network-in-place-of-the-twin).

## Plan with a model yourself

Initialise the Pendulum twin from the first observation. Improve a sequence of torques by gradient ascent on its return.

```python
import jax, jax.numpy as jnp, physical_gym as pg

env, params = pg.make("Pendulum-v1")                      # the plant
model, mparams = pg.make("Pendulum-v1", role="twin")      # wrong mass, wrong length
obs, _ = env.reset(jax.random.PRNGKey(0), params)

state = pg.model_state(model, obs, mparams)               # what the observation says about the state
actions = jnp.zeros((20, 1))
value_and_grad = jax.jit(lambda a: pg.rollout_value_and_grad(model, state, a, mparams))
for _ in range(100):
    value, grad = value_and_grad(actions)
    actions = jnp.clip(actions + 0.05 * grad, -2, 2)
print(pg.rollout_return(model, state, actions, mparams))
```

Run `python examples/planning.py` to compare CEM, iCEM and MPPI with the same Pendulum twin.
Scores on 64 episodes with seed 1000, on a CPU. Running the script again there gave the same numbers. On another processor the CEM row can come out a little different,
because the search amplifies rounding.

| Policy | Return | Worst 5% |
|---|---|---|
| random | −1269.7 | −1759.2 |
| CEM | −196.0 | −421.2 |
| iCEM | −162.2 | −332.7 |
| MPPI | −191.0 | −403.4 |

## References

PPO: Schulman et al., arXiv:1707.06347. SAC: Haarnoja et al., arXiv:1812.05905. TD3: Fujimoto et al., arXiv:1802.09477. MBPO: Janner et al., arXiv:1906.08253.
PETS: Chua et al., arXiv:1805.12114. TD-MPC2: Hansen et al., arXiv:2310.16828. DreamerV3: Hafner et al., arXiv:2301.04104. SHAC: Xu et al., arXiv:2204.07137.
iCEM: Pinneri et al., arXiv:2008.06389. MPPI: Williams et al., arXiv:1707.02342. Correction of a controller: Silver et al., arXiv:1812.06298; Johannink et al., arXiv:1812.03201.

Your own method: [adding_an_algorithm.md](adding_an_algorithm.md).

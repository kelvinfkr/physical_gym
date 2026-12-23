# Neural surrogates (experimental)

A surrogate is a network that stands in for the simulator: fit it, train or plan inside it, and score the result on the plant. The names and defaults on this page may
still change.

```python
import physical_gym as pg

sur, fit = pg.fit_surrogate("Pendulum-v1", data="plant", steps=20_000, kind="residual", members=3, hidden=(64, 64), iterations=3000)
print(pg.check_surrogate("Pendulum-v1", sur))                             # errors after 1, 5 and 20 steps, inside and outside the data, beside the twin
policy, log = pg.learn("Pendulum-v1", "sac", model=sur, steps=30_000)     # steps inside the surrogate
print(pg.evaluate("Pendulum-v1", policy, seed=9001)["return_mean"])         # the block takes 3 to 8 minutes on a CPU; the defaults of `fit_surrogate` are larger
```

`python examples/neural_surrogate.py` runs this and a planner. `model=` works with `"ppo"`, `"ppo_recurrent"`, `"sac"`, `"td3"`, `"shac"`, `"cem"`, `"mppi"` and methods
of your own ([`register_algo`](adding_an_algorithm.md): `pair.plant` and `pair.twin` are both the surrogate then); those that learn a model themselves (MBPO, PETS, TD-MPC2, DreamerV3) refuse it. Without `model=` nothing about `learn` changes.

## A Pendulum driven by a network

A complete small example of an environment whose physics is a network: [`examples/physics_pendulum.py`](../examples/physics_pendulum.py). It samples angles, speeds, torques and
twin parameters, fits a small MLP to the equation of the angular speed alone, saves it, trains SAC in it and scores the policy on `Pendulum-v1`.

```bash
python -m examples.physics_pendulum             # from the root of the repository; --load skips the fit
```

One run, seed as in the file, 2.5 minutes on 4 CPU cores for all of it:

| | |
|---|---|
| Fit | 4,000 updates, no step of plant or twin; mean squared residual of the speed 1.0e-5 (rad/s)² |
| Error after 20 steps, in units of the spread of the readings | 0.013 inside the range of the fit, 0.037 outside; 1.49 and 1.21 for "nothing changes" |
| SAC, 30,000 steps in the network, none on the plant | return −141.7 on `Pendulum-v1`, 32 episodes; a random policy gets about −1,270 |

It works because the task is easy and the equation is short. PPO with its default settings did not learn it in 262,144 steps of the network (−1,245).

A network gets a name of its own with `register`; the name lasts as long as the Python process.

```python
import physical_gym as pg
from examples.physics_pendulum import network, points

sur, fit = pg.fit_surrogate("Pendulum-v1", kind=network(), data=None, collocation=points, members=1, iterations=4000, batch=256, lr=0.003)
sur.save("neural_pendulum.npz")
sur = pg.Surrogate.load("neural_pendulum.npz", like=network())
sur.register("LearnedPendulum-v1")

policy, log = pg.learn("LearnedPendulum-v1", "cem", samples=32, elites=4, iterations=2, particles=1)
print(pg.evaluate("Pendulum-v1", policy, episodes=32)["return_mean"])
```

Every method accepts the name, also those that learn a model themselves: their `model_steps` are counted apart from `surrogate_steps`. The name is for training and planning only.
The network follows the twin, so it inherits the wrong mass and length of the twin.

## What to fit

| | |
|---|---|
| `data="twin"` | transitions of the twin, whose parameters are drawn anew for every episode. Free of plant steps |
| `data="plant"` | transitions of the plant. Every step is counted. Recorded are readings, actions, rewards, ends of episodes and broken limits: what a model-free learner gets, no more. State and parameters of the plant stay sealed |
| `data=None` | no data: a network of your own, trained on its equations |
| `kind="mlp"` | the last `history` readings and actions → next readings, reward, end of the episode, broken limits |
| `kind="residual"` | one step of the nominal twin plus a learned correction of its readings and reward. The state of the twin is found from the readings; the twin alone decides about ends and limits |
| `kind=pg.Surrogate(...)` | your network |
| `policy=` | what acts while the data are recorded: `"random"` (default), the name of a controller of `pg.baselines(env)`, a policy, or a mixture, `{"random": 0.5, "rule": 0.5}` |

Rewards and limit flags are used for fitting, as in model-free training. The policy that comes out acts on readings alone; a test scrambles the rewards, the flags
and `info` of the plant and finds the same actions.

Data fits use at least two parallel sequences. Only training sequences set the scales. Held-out sequences select weights. Equation-only fits keep the final weights.
The log keeps the kinds of steps apart: `plant_steps`, `twin_steps`,
`surrogate_steps`, `fit_time_s`, `wall_time_s`. A surrogate that serves several runs reports its steps in each of them under the same `fit_id`: count them once.

## Members, range and trust

With a custom `encode`, members can use different hidden states. Use `trust=None`. The range check then uses only reading bounds.

`members=5` networks are fitted from different starting weights. An episode draws one of them. The planners spread their particles over all members and average every
candidate over the particles. Particle `i` uses member `i % members`, starting at zero. With 16 particles and 5 members the weights are
4/16, 3/16, 3/16, 3/16 and 3/16. Use a multiple of the member count for equal weights. Planners need at least as many particles as members.
The time of a decision grows with the
particles. With the defaults one decision uses 282,400 network steps for iCEM and 400,000 for MPPI. The iCEM count includes
the slots evaluated for reused elites and the mean. Range checks count their own steps separately.

A network is only good where it has seen data, and a policy looks for the places where it is wrong. After training, `log["range_check"]` therefore says which share of the
steps in the surrogate left the range of the data (`share_outside`) and how much the members disagreed (`disagreement_q99`, beside `limit`, the same number on held-out
data). Above 5 % outside there is a warning. `trust=2.0` in `fit_surrogate` goes further: an episode ends as a failure where the members disagree by more than twice that
limit, and every step that is left is charged the worst reward in the data. This is the pessimistic model of MOReL [1]; the unit of the threshold is ours. It is off by default,
and it evaluates all members at every step.

## A network of your own

`pg.Surrogate(env, step, init, physics_loss=...)` takes three functions; the pendulum example defines all of them in 30 lines.

| | |
|---|---|
| `init(key)` | returns the weights. Weights that are trained already can be given instead, then no fit is needed |
| `step(weights, state, action, key)` | returns the new state, the readings, the reward, a logit for the end of the episode, and optionally a dictionary of broken limits. `"shac"` differentiates through it: a flag instead of a logit is refused there, and so is a gradient that is not finite |
| `physics_loss(state, action, next_state)` | returns the residuals of the equations, zero where they hold |
| `collocation(key)` | given to `fit_surrogate`: returns the state and the action at which the equations are to hold |

The state is that of the twin with its parameters (`TwinState`) unless you give `reset` and `encode`.

## Does it pay?

For the battery there is a network of this kind in the package, [`battery-fastcharge-pinn-v1`](envs/pinn.md). It did not pass its registered tests: the error
of the cost was too large, and it missed plating violations close to the limit. Planning in it was about as good as planning in the twin (0.012 apart in a return of about −20, 95 % interval 0.004 to 0.021), but it is not worth its
training, because the twin is cheap already. A surrogate can pay where one step of the simulator is expensive. The network of the tokamak is
ten times as fast as the twin and earns its training back after some 36 million steps, but it did not pass its test either. Compare it with a cheaper solver first: in many
published comparisons the simulator was a weak one [2].

## References

1. Kidambi et al., *MOReL: Model-Based Offline Reinforcement Learning*, NeurIPS 2020, arXiv:2005.05951.
2. McGreivy and Hakim, *Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations*, 2024, arXiv:2407.07218.

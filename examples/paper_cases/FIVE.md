# Five paired simulations

The five main tasks in the paper already ship with Physical Gym. This example sends each plant and its twin the same sequence of sampled commands. Inspect how their instrument readings evolve. The driver never sends commands to a device.

## Run from the repository root

Use Python 3.10 or later. A CPU works for short replays.

~~~sh
python -m pip install -e .
python examples/paper_cases/run_five.py battery --steps 3 --seed 7 --out battery_example
python examples/paper_cases/run_five.py all --steps 2 --seed 7 --out five_examples
~~~

For the standalone case archive, install the [repository](https://github.com/kelvinfkr/physical_gym) first. Then use `python run_five.py all` inside the case directory. Use a fresh output folder for each run. A smaller step count reduces rollout work but the first call still needs JAX compilation.

| Short name | Environment | Readings to compare |
|---|---|---|
| optics | adaptive-optics-v1 | Lenslet slopes |
| battery | battery-fastcharge-v1 | Voltage and surface temperature |
| balloon | loon-balloon-v2 | Position and winds at the flight altitude |
| rocket | rocket-landing-v1 | Navigation readings and sensor availability |
| tokamak | tokamak-v2 | Magnetic signals and coil currents |

Each JSON Lines file starts with the reset observations. Subsequent rows give the shared action, the readings returned by each model, a pair of rewards and a pair of end flags in plant/twin order. The run stops as soon as either model terminates or reaches its time limit. The two models receive the same random keys. Differences in implementation and parameter draws mean this does not guarantee identical latent states or disturbances.

These short runs exercise the interfaces. They do not train policies or reproduce the reported scores. For the original policy training and evaluation, use the [frozen 0.3.0 protocol](https://github.com/kelvinfkr/physical_gym/tree/b4bf184b997568a0033108b367aefab50d596898/reproduce). For example, to train the rocket residual at its nominal budget in that checkout, run the following command at the repository root.

~~~sh
python -m reproduce.train --env rocket-landing-v1 --row residual --obs sensors --budget 100000 --out runs/
~~~

The two-heater study and the silicon replay are separate worked examples. They do not change the set of registered environments or the five-task leaderboard.

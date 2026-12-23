# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Learn from the reconstructed state alone, without the raw readings, and compare with learning from the readings.

    python examples/estimates_only.py          # PPO on the tank, three kinds of input, 100,000 steps each; 3 minutes on a CPU

The view gets a name. `learn`, `evaluate`, `compare` and `check_algo` take it wherever they take obs="sensors" or obs="belief".
"""
import physical_gym as pg
from physical_gym import assim

ENV = "toy-tank-v1"
assim.register_view(ENV, "level and inflow", ("level", "inflow"), scale=(1.0, 0.01), keep_sensors=False)      # scales in m and m3/s

if __name__ == "__main__":
    methods = {f"PPO, {label}": dict(algo="ppo", obs=obs) for label, obs in {
        "readings": "sensors", "readings and estimates": "belief", "two estimates": "level and inflow"}.items()}
    print(pg.table(pg.compare(ENV, methods, steps=100_000, seeds=3, episodes=256)))

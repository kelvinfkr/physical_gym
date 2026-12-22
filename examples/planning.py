# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Planning: CEM, iCEM and MPPI steer the pendulum through a twin with the wrong mass and length. No learning."""
import time

import physical_gym as pg
from physical_gym.mbrl.planners import CEMConfig, ICEMConfig, MPPIConfig

ENV = "Pendulum-v1"
print("the twin is wrong about:", *pg.mismatch(ENV).items(), sep="\n  ")
twin, _ = pg.make(ENV, role="twin")
planners = {"CEM": CEMConfig(horizon=20, samples=128, elites=16, iterations=4),
            "iCEM": ICEMConfig(horizon=20, samples=128, elites=16, iterations=4),
            "MPPI": MPPIConfig(horizon=20, samples=512, temperature=5.0)}

for name, pi in {**pg.baselines(ENV), **{k: pg.shooting_mpc(twin, c) for k, c in planners.items()}}.items():
    t0 = time.perf_counter()
    s = pg.evaluate(ENV, pi, seed=1000, episodes=64)
    print(f"{name:9s} return {s['return_mean']:8.1f}   worst 5% {s['worst_5pct']:8.1f}   {time.perf_counter() - t0:.0f} s")

"""Planning: CEM, iCEM and MPPI steer the pendulum through a twin with the wrong mass and length. No learning."""
import time

import physical_gym_gallery as pgg
from physical_gym_gallery.mbrl.planners import CEMConfig, ICEMConfig, MPPIConfig

ENV = "Pendulum-v1"
print("the twin is wrong about:", *pgg.mismatch(ENV).items(), sep="\n  ")
twin, _ = pgg.make(ENV, role="twin")
planners = {"CEM": CEMConfig(horizon=20, samples=128, elites=16, iterations=4),
            "iCEM": ICEMConfig(horizon=20, samples=128, elites=16, iterations=4),
            "MPPI": MPPIConfig(horizon=20, samples=512, temperature=5.0)}

for name, pi in {**pgg.baselines(ENV), **{k: pgg.shooting_mpc(twin, c) for k, c in planners.items()}}.items():
    t0 = time.perf_counter()
    s = pgg.evaluate(ENV, pi, seed=1000, episodes=64)
    print(f"{name:9s} return {s['return_mean']:8.1f}   worst 5% {s['worst_5pct']:8.1f}   {time.perf_counter() - t0:.0f} s")

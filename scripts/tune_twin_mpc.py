# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Search settings of `twin_mpc` for the toy tank, compared on episodes of the twin; no plant step is used. About 15 minutes on a CPU."""
import physical_gym as pg

twin, _ = pg.make("toy-tank-v1", role="twin")
default = {}
changes = [default, dict(candidates=64, elites=8), dict(iterations=8), dict(iterations=8, scenarios=16), dict(iterations=8, horizon=25),
           dict(iterations=8, horizon=10), dict(particles=256, candidates=64, elites=8, iterations=3)]
print("rule", pg.evaluate(twin, pg.baselines("toy-tank-v1")["rule"], seed=1, episodes=512)["return_mean"])
for kw in changes:
    print(kw or "default", pg.evaluate(twin, pg.twin_mpc(twin, **kw), seed=1, episodes=512)["return_mean"], flush=True)

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Experimental: let a network learn what the twin gets wrong, check it, then train and plan inside twin + network. About 8 minutes on 4 CPU cores."""
import physical_gym as pg

ENV = "Pendulum-v1"
sur, fit = pg.fit_surrogate(ENV, data="plant", steps=20_000, kind="residual", members=3, hidden=(64, 64), iterations=3000)
print(f"fitted to {fit['plant_steps']} plant steps in {fit['fit_time_s']:.0f} s")
print(pg.check_surrogate(ENV, sur))                                    # against new episodes of the plant, beside the twin alone
sur.save("pendulum_surrogate.npz")                                     # read back with pg.Surrogate.load

policies = {"random": pg.baselines(ENV)["random"]}
policies["SAC in the surrogate"], log = pg.learn(ENV, "sac", model=sur, steps=30_000)
plan = dict(samples=64, elites=8, iterations=3, particles=6)            # the defaults are 14 times as large: for a GPU
policies["planning in the surrogate"], _ = pg.learn(ENV, "cem", model=sur, **plan)
policies["planning in the twin"], _ = pg.learn(ENV, "cem", **plan)

print(f"plant steps {log['plant_steps']}, surrogate steps {log['surrogate_steps']}, fit {log['fit_time_s']:.0f} s, training {log['wall_time_s']:.0f} s")
print(f"SAC leaves the range of the data in {100 * log['range_check']['share_outside']:.0f} % of its steps")
for name, policy in policies.items():                                  # always on the plant
    print(f"{name:26s} {pg.evaluate(ENV, policy, seed=9001, episodes=16)['return_mean']:8.1f}")

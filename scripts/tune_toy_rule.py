# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Grid search for the proportional rule of the toy tank, on tuning seeds that are not used for scoring."""
import itertools

import physical_gym as pg
from physical_gym.envs.toy_tank import rule_policy

plant, _ = pg.make("toy-tank-v1")
grid = itertools.product((0.5, 0.55, 0.6, 0.65, 0.7), (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
rows = sorted((pg.evaluate(plant, rule_policy(b, g), seed=1, episodes=512)["return_mean"], b, g) for b, g in grid)
for r, b, g in rows[::-1][:5]:
    print(f"bias {b:4.2f}  gain {g:4.2f}  return {r:7.3f}")

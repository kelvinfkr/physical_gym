# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
from physical_gym.envs.battery_fastcharge.policies import hold_then_taper


SETTING = (7.0, 10.0, 1.0)


def baselines(env) -> dict:
    return {} if env.obs_level == "full" else {"rule_within_limit": hold_then_taper(*SETTING)}

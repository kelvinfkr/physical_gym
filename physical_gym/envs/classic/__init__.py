# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Classic control tasks written from their published equations, with the constants, episode limits,
rewards and spaces of the Gymnasium tasks of the same id. They are practice problems for checking an
algorithm, not engineering simulators."""
from .acrobot import AcrobotEnv, AcrobotParams, AcrobotState
from .cartpole import CartPoleEnv, CartPoleParams, CartPoleState
from .mountain_car import MountainCarContinuousEnv, MountainCarEnv, MountainCarParams, MountainCarState
from .pendulum import PendulumEnv, PendulumParams, PendulumState

__all__ = [n for n in dir() if n.endswith(("Env", "Params", "State"))]

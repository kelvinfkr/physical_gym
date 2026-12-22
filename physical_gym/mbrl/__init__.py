# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""physical_gym.mbrl: a model-based RL benchmark layer on top of the functional JAX environments.

Plant / twin separation with real-step accounting (``plant``), plant/twin pairs (``scenarios``),
a referee (``evaluate``), and learners per tier:

  T1  learned model         ``mbpo``, ``pets``, ``tdmpc``, ``dreamer``
  T2  mechanistic twin      ``shac``  (policy gradient through the differentiable twin)
  T0  no model              ``ppo_plant``, ``ppo_recurrent``, ``sac``, ``td3``

Depends on jax and numpy only (plus ``physical_gym.core`` and ``physical_gym.train``).
Command line: ``python -m physical_gym.mbrl.train --env toy-tank-v1 --algo shac --budget 0 --seed 0``.
"""
from .plant import (PUBLIC_INFO_KEYS, ContinuousAction, Plant, PrivilegedAccessError, ReplayVecPlant,
                    Sealed, TapedVecPlant, VecPlant)
from .scenarios import Pair, available, make_pair, register_pair

__all__ = ["PUBLIC_INFO_KEYS", "ContinuousAction", "Plant", "PrivilegedAccessError", "ReplayVecPlant",
           "Sealed", "TapedVecPlant", "VecPlant", "Pair", "available", "make_pair", "register_pair"]

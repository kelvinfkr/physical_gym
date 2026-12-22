"""physical_gym_gallery.mbrl: a model-based RL benchmark layer on top of the functional JAX environments.

Plant / twin separation with real-step accounting (``plant``), plant/twin pairs (``scenarios``),
a referee (``evaluate``), and learners per tier:

  T2  mechanistic twin      ``shac``  (policy gradient through the differentiable twin)
  T0  no model              ``ppo``   (``physical_gym_gallery.train.ppo``)

Depends on jax and numpy only (plus ``physical_gym_gallery.core`` and ``physical_gym_gallery.train``).
Command line: ``python -m physical_gym_gallery.mbrl.train --env toy-tank-v0 --algo shac --budget 0 --seed 0``.
"""
from .plant import (PUBLIC_INFO_KEYS, ContinuousAction, Plant, PrivilegedAccessError, ReplayVecPlant,
                    Sealed, TapedVecPlant, VecPlant)
from .scenarios import Pair, available, make_pair, register_pair

__all__ = ["PUBLIC_INFO_KEYS", "ContinuousAction", "Plant", "PrivilegedAccessError", "ReplayVecPlant",
           "Sealed", "TapedVecPlant", "VecPlant", "Pair", "available", "make_pair", "register_pair"]

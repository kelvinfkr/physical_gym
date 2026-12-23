# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""A model small enough for tests."""
import jax
import numpy as np

from physical_gym.mbrl import dreamer as D
from physical_gym.mbrl import make_pair

TINY = D.Config(deter=16, blocks=4, hidden=8, stoch=4, classes=4, units=8, enc_layers=1, dec_layers=1,
                ac_layers=1, bins=41, num_envs=2, batch_size=4, batch_length=8, train_ratio=8.0, imag_length=4,
                num_checkpoints=2)
KEY = jax.random.PRNGKey(0)


def same(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def pendulum():
    return make_pair("Pendulum-v1")


def tank(obs):
    return make_pair("toy-tank-v1", obs_level=obs)

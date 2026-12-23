# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Environments whose physics is a neural network trained on the governing equations (experimental).

    env, params = pg.make("battery-fastcharge-pinn-v1")      # one time step of the cell model by a network
    env, params = pg.make("adaptive-optics-pinn-v1")         # drift and loss of memory of the turbulence by a network
    env, params = pg.make("rocket-landing-pinn-v1")          # flight of the booster over one step by a network
    env, params = pg.make("tokamak-pinn-v2")                 # force balance (Grad-Shafranov equation) by a network
    env, params = pg.make("loon-balloon-pinn-v2")            # half an hour of the balloon by a network

Everything around the network (sensors, noise, reward, limits, ends of an episode, parameters) is the code of the twin that the network
stands in for: spaces and signatures are the same, and the controllers and the estimator of the twin run unchanged. The step can be
differentiated. To train or plan in one and score on the plant:

    policy, log = pg.learn("battery-fastcharge-v1", "ppo", model="battery-fastcharge-pinn-v1", steps=1_000_000)
    pg.evaluate("battery-fastcharge-v1", policy)

`evaluate` refuses these environments: they are models, and no score is taken in them. What each network gets wrong, and where it must
not be used, is measured in docs/envs/pinn.md. The weights come with the package; `weights=` takes a file that you trained yourself:

    python -m physical_gym.envs.pinn battery --out mine.npz
"""
from .env import NETWORK_MISMATCH, PINN, Model, load, make_battery, make_loon, make_optics, make_rocket, make_tokamak, save, train_battery, train_loon, train_optics, train_rocket, train_tokamak

__all__ = ["NETWORK_MISMATCH", "PINN", "Model", "load", "make_battery", "make_loon", "make_optics", "make_rocket", "make_tokamak", "save", "train_battery", "train_loon", "train_optics", "train_rocket", "train_tokamak"]

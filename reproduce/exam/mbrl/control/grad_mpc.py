# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Gradient model-predictive control (tier T2): direct shooting through the differentiable twin.

Use it when the twin is differentiable and the plan has few numbers, also with several belief scenarios at once; use
``method="newton"`` for up to about 50 plan entries, ``"adam"`` beyond. Do not use it when the cost is piecewise
constant or chaotic over the horizon: gradients are then zero or useless and sampling (``mpc``) is the safer choice.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from .loop import LoopConfig, Solver, make_controller
from .shooting import make_shooting


@dataclass
class Config(LoopConfig):
    method: str = "newton"         # "newton" or "adam"
    iterations: int = 4
    lr: float = 0.05               # adam step, in units of the [-1, 1] action range
    damping: float = 1e-4          # newton


def build(prob, cfg: Config) -> Solver:
    def run(iterations):
        solve = make_shooting(prob, cfg.method, cfg.hold, cfg.interp, iterations, cfg.lr, cfg.damping)

        def go(xs, ps, w):
            s = solve(xs, ps, w)
            return s.us, jnp.zeros((cfg.horizon, 0)), jnp.zeros((cfg.horizon, prob.act_dim, 0)), s.cost
        return go
    return Solver(run(cfg.first_iterations or cfg.iterations), run(cfg.iterations))


def controller(pair, cfg: Config, problem=None):
    return make_controller(pair, cfg, build, problem)

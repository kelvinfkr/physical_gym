# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""iLQR model-predictive control (tier T2): iterative LQR through the twin with action bounds, warm-started.

Use it when the twin is smooth, the state is small to medium (up to about 100) and the horizon is long: the cost
grows linearly with the horizon and the solution comes with feedback gains. Do not use it when switches, saturations
or terminations decide the result: the quadratic model does not see them.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax

from .ilqr_solver import make_ilqr
from .loop import LoopConfig, Solver, make_controller


@dataclass
class Config(LoopConfig):
    iterations: int = 5
    u_reg: float = 1e-6
    mu0: float = 1e-6
    hessian: str = "psd"           # "psd": stage-cost Hessian projected on the positive cone; "raw"
    feedback: bool = True          # apply the gains between solves


def build(prob, cfg: Config) -> Solver:
    if cfg.scenarios != 1:
        raise ValueError("ilqr plans for the belief mean; use grad_mpc for several scenarios")
    if cfg.interp != "hold":
        raise ValueError("ilqr needs interp='hold'")

    def run(iterations):
        solve = make_ilqr(prob, cfg.hold, iterations, cfg.u_reg, cfg.mu0, hessian=cfg.hessian,
                          with_gains=cfg.feedback and prob.clock is None)

        def go(xs, ps, w):
            s = solve(*jax.tree.map(lambda x: x[0], (xs, ps)), w)
            return s.us, s.zs[:-1], s.gains, s.cost
        return go
    f = run(cfg.first_iterations or cfg.iterations)
    g = run(cfg.iterations)
    if cfg.feedback and prob.clock is None:
        return Solver(f, g, True)
    def strip(h):
        def go(*a):
            w, zs, gains, cost = h(*a)
            return w, zs[:, :0], gains[..., :0], cost
        return go
    return Solver(strip(f), strip(g), False)


def controller(pair, cfg: Config, problem=None):
    return make_controller(pair, cfg, build, problem)

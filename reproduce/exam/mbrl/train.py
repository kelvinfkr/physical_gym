# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Import the frozen training programs by name."""
from __future__ import annotations

import importlib
from typing import NamedTuple


class AlgoSpec(NamedTuple):
    """Entry of the list of learners."""
    tier: str
    module: str
    config: str
    make_act: str
    flat_obs: bool
    note: str


_ALGOS: dict[str, AlgoSpec] = {}


def register_algo(name: str, tier: str, module: str, *, config: str = "Config",
                  make_act: str = "make_act", flat_obs: bool = True, note: str = "") -> None:
    """Register a learner by module path; the module is imported only when the algorithm is run."""
    _ALGOS[name] = AlgoSpec(tier, module, config, make_act, flat_obs, note)


def load_algo(name: str):
    spec = _ALGOS[name]
    mod = importlib.import_module(spec.module)
    return spec, getattr(mod, spec.config), getattr(mod, spec.make_act)


register_algo("shac", "T2", "reproduce.exam.mbrl.shac", config="SHACConfig")
register_algo("mbpo", "T1", "reproduce.exam.mbrl.mbpo", config="MBPOConfig")
register_algo("ppo_recurrent", "T0", "reproduce.exam.mbrl.ppo_recurrent", flat_obs=False, note="PPO with a GRU.")
register_algo("td3", "T0", "reproduce.exam.mbrl.td3", note="Model-free off-policy baseline, deterministic policy.")
register_algo("pets", "T1", "reproduce.exam.mbrl.pets", note="Probabilistic ensemble + trajectory sampling + CEM.")
register_algo("tdmpc2", "T1", "reproduce.exam.mbrl.tdmpc", note="Latent world model + MPPI planning.")
register_algo("dreamer", "T1", "reproduce.exam.mbrl.dreamer", note="Recurrent world model + imagination.")
register_algo("ppo_dr", "T2", "reproduce.exam.mbrl.ppo_dr", flat_obs=False)
register_algo("twin_residual", "T3", "reproduce.exam.mbrl.twin_residual", flat_obs=False)

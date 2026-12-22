# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""physical_gym: physics environments in pure JAX for model-based and model-free RL.

    import physical_gym as pg

    env, params = pg.make("toy-tank-v1")                    # the plant: the system a policy is scored on
    model, mparams = pg.make("toy-tank-v1", role="twin")    # a model of it with registered errors, free to use
    env, params = pg.make("toy-tank-v1", obs="belief")    # readings plus the state reconstructed from them
    envs, params = pg.make_vec("toy-tank-v1", num_envs=4096)

    obs, state = env.reset(key, params)
    obs, state, reward, terminated, truncated, info = env.step(key, state, action, params)

See docs/api.md. The lower-level contract that environments implement is in `physical_gym.core`.
"""
from . import core, envs  # noqa: F401  (envs registers the built-in environments)
from . import assim  # noqa: E402,F401
from .core import Env, Policy, register, registered, spaces
from .compat import *  # noqa: F401,F403  (make, make_vec, model_state, rollout, wrappers, ...)
from .compat import __all__ as _compat_all
from .envs import baselines, mismatch
from .agents import learn
from .evaluate import evaluate
from .planning import shooting_mpc, twin_mpc

__version__ = "0.2.0"
__all__ = [*_compat_all, "Env", "Policy", "assim", "baselines", "core", "envs", "evaluate", "learn", "mismatch", "register",
           "registered", "shooting_mpc", "spaces", "twin_mpc"]


def __getattr__(name):
    if name in ("GymnasiumEnv", "GymnasiumVectorEnv", "register_gymnasium"):     # need the optional package `gymnasium`
        from . import compat
        return getattr(compat, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

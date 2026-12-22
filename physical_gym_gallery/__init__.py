"""physical_gym_gallery: physics environments in pure JAX for model-based and model-free RL.

    import physical_gym_gallery as pgg

    plant = pgg.make("toy-tank-v0")        # the system a policy is scored on
    twin  = pgg.make("toy-tank-twin-v0")   # a model of it with registered errors, free to use

See docs/api.md for the environment contract.
"""
from .core import (AutoReset, Env, EpisodeStats, FreezeDone, History, Policy, VecEnv, as_policy, make,
                   random_policy, register, registered, rollout, spaces)
from . import envs  # noqa: F401  (registers the built-in environments)
from .envs import baselines, mismatch
from .agents import learn
from .evaluate import evaluate
from .planning import twin_mpc

__version__ = "0.0.2"
__all__ = ["AutoReset", "Env", "EpisodeStats", "FreezeDone", "History", "Policy", "VecEnv", "as_policy",
           "baselines", "envs", "evaluate", "learn", "make", "mismatch", "random_policy", "register", "registered",
           "rollout", "spaces", "twin_mpc"]

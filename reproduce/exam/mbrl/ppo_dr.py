# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Domain randomisation (tier T2): PPO trained in the twin only, then used on the plant unchanged.

When to use: a twin exists, the plant may not be explored at all, and the plant is likely to lie inside
the parameter range that is randomised. When not to: the twin is wrong in its structure (randomising
parameters does not cover a missing effect), or the range is so wide that one cautious policy has to
serve all of it; then use plant data (residual learning, model-based learning).

Every training episode runs in a twin whose parameters are drawn from the twin's registered prior,

    parameters = centre + spread * (draw - centre),        centre = mean of the prior,

on the logarithm where a parameter is positive (see ``errors``), for the parameters in which the twin may be wrong. What the task is (where and when a flight takes place, the weather and
the sea that are given with it, see ``TASK_FIELDS``) is drawn from the registered distribution whatever the spread.
``spread`` = 0 trains in one twin with the central parameters (the ablation: transfer without randomisation), 1 uses the
prior as registered. The learner takes no plant step: ``real_steps`` is 0. With ``recurrent=True`` the
policy can identify the instance it is running on from the history, as in arXiv:1710.06537 (they use an off-policy learner and an LSTM; here it is PPO and a GRU). Randomising
the simulator for zero-shot transfer: arXiv:1703.06907 (they randomise images, here it
is the dynamics).

With ``on_rule`` > 0 the policy corrects the environment's rule, ``clip(rule + on_rule * policy)``, the correction kept inside
[-1, 1] by a tanh; it also sees the rule's action (``residual.ResidualEnv``). For twins whose costs can be smoothed: training
needs no gradient of the twin, so give it the twin with the costs of the plant."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.train.spaces_util import ObsFlattener
from physical_gym.mbrl.plant import Plant
from .ppo_plant import _fit
from .ppo_recurrent import TRACED as PPO_TRACED
from .ppo_recurrent import Config as RecurrentConfig
from .ppo_recurrent import ppo_seeds
from .ppo_recurrent import make_act as ppo_act
from physical_gym.leaderboard.precision import full_precision

__all__ = ["Config", "train_seeds", "make_act", "TRACED"]

TRACED = PPO_TRACED + ("spread",)


@dataclasses.dataclass
class Config(RecurrentConfig):
    recurrent: bool = False
    num_envs: int = 256
    twin_steps: int = 2_000_000
    spread: float = 1.0
    on_rule: float = 0.0             # > 0: largest correction of the environment's rule, in units of the [-1, 1] action range


# Fields of the twin's parameters that say what the task is, not where the twin may be wrong; by the beginning of the pair's name.
# () means: checked, every random parameter is an uncertainty of the twin. Battery: the ambient temperature and the state at the
# start are what the ensemble filter is unsure of. Tokamak: plasma and vessel resistance. Adaptive optics: the atmosphere is hidden
# and its statistics are the twin's own estimate. Rocket: the twin takes the wind as sounded for the true wind ("prof" = "sounding");
# that error of the twin is not widened either, because a wind that differs from the sounding is not part of its registered prior.
TASK_FIELDS: dict[str, tuple[str, ...]] = {
    "battery-fastcharge": (), "tokamak": (), "adaptive-optics": (),
    "loon-balloon": ("station", "day"),                 # eight stations, the days of the wind statistics
    "rocket-landing": ("prof", "sounding", "hs", "tp"),   # the wind as sounded before the flight, the sea
}
# How the errors are widened follows the registered distribution of each. A parameter that is positive in the whole prior is log-normal
# in all five environments (resistances, activation energy, atmosphere, force coefficients), so its logarithm is scaled: always positive,
# and the spread of the logarithm is ``spread`` times the registered one. Exceptions:
NORMAL = {"rocket-landing": ("m_prop",)}      # propellant mass, normal: scaled as it is; 1.5 times its spread stays 8 deviations above 0
TRUNCATED = {"battery-fastcharge": ("x0",)}   # normal, cut off by the environment where the graphite would be empty: cut off there again


@dataclasses.dataclass(frozen=True, eq=False)
class Widened:
    """One parameter: how its distance from ``centre`` is scaled. A leaf of the tree of parameters."""
    how: str                    # "same" (task, constants, integers), "line", "cut", "log", "shares"
    centre: jax.Array | None = None
    low: float | None = None

    def __call__(self, x, spread):
        x = jnp.asarray(x)
        if self.how == "same":
            return x
        if self.how in ("log", "shares"):
            y = self.centre * (x / self.centre) ** spread
            if self.how == "shares":
                y = y / jnp.sum(y, -1, keepdims=True)
        else:
            y = self.centre + spread * (x - self.centre)
            if self.how == "cut":
                y = jnp.maximum(y, self.low)
        return jnp.where(spread == 1.0, x, y).astype(x.dtype)       # exactly the prior: the formulas give it up to rounding


def errors(pair, draws: int = 4096):
    """The tree of the twin's parameters with a ``Widened`` for each. Centre: the mean, for a positive parameter the geometric mean
    (the median of a log-normal one)."""
    p = jax.device_get(jax.vmap(pair.twin_sample)(jax.random.split(jax.random.PRNGKey(0), draws)))
    of = lambda table: next((v for k, v in table.items() if pair.name.startswith(k)), ())  # noqa: E731
    task, normal, cut = of(TASK_FIELDS), of(NORMAL), of(TRUNCATED)
    found = set()

    def one(path, x):
        x, name = np.asarray(x), str(getattr(path[-1], "name", getattr(path[-1], "key", ""))) if path else ""
        found.add(name)
        if name in task or not np.issubdtype(x.dtype, np.floating) or x.size == 0 or not np.ptp(x, 0).any():
            return Widened("same")
        z = x.astype(np.float64)
        if name in cut:
            if (x == x.min()).sum() < 2:
                raise ValueError(f"{pair.name}: the prior of {name} is not cut off, see TRUNCATED")
            return Widened("cut", jnp.asarray(z.mean(0), x.dtype), float(x.min()))
        if name in normal or not (x > 0).all():
            return Widened("line", jnp.asarray(z.mean(0), x.dtype))
        centre = np.exp(np.log(z).mean(0))
        if x.ndim > 1 and x.shape[-1] > 1 and np.ptp(z.sum(-1)) < 1e-4 * z.sum(-1).max():
            return Widened("shares", jnp.asarray(centre / centre.sum(-1, keepdims=True), x.dtype))
        return Widened("log", jnp.asarray(centre, x.dtype))
    tree = jax.tree_util.tree_map_with_path(one, p)
    if missing := {*task, *normal, *cut} - found:
        raise ValueError(f"{pair.name}: the twin has no parameter {sorted(missing)}, see TASK_FIELDS")
    return tree


def randomised_twin(pair, spread: float = 1.0):
    """The twin as an environment that draws its parameters at every reset."""
    if pair.twin is None:
        raise ValueError(f"{pair.name} has no twin to train in")
    widened = errors(pair)

    def draw(key):
        return jax.tree.map(lambda w, x: w(x, spread), widened, pair.twin_sample(key))

    env = Plant(pair.twin, draw, allow_oracle=True)     # same sealed wrapper, around the twin
    if ObsFlattener(env.observation_space()).dim != ObsFlattener(pair.plant.observation_space()).dim:
        raise ValueError(f"{pair.name}: plant and twin have different observations")
    return env


def _arena(pair, cfg: Config):
    twin = randomised_twin(pair, cfg.spread)
    if not cfg.on_rule > 0:
        return twin
    from .residual import Config as RuleConfig
    from .residual import ResidualEnv
    return ResidualEnv(pair._replace(plant=twin), RuleConfig(scale=cfg.on_rule))


def make_act(pair, cfg: Config, deterministic: bool = True):
    """As ``ppo_recurrent.make_act``; with ``on_rule`` the memory of the rule is carried along."""
    if not cfg.on_rule > 0:
        return ppo_act(pair, cfg, deterministic)
    from .residual import ppo_on_rule_act
    return ppo_on_rule_act(pair, cfg, cfg.on_rule, deterministic, cfg.action_bound)          # as ``ppo_seeds`` trains it


@full_precision
def train_seeds(pair, cfg: Config, keys, budget: int = 0, overrides=None):
    """``overrides[i]`` may change the ``TRACED`` fields of run i. ``budget`` (plant steps) is not used; the effort is ``cfg.twin_steps``."""
    cfg = _fit(cfg, pair, cfg.twin_steps)
    params, n, curves = ppo_seeds(lambda c: _arena(pair, c), cfg, keys, overrides, TRACED)
    return params, {"real_steps": 0, "twin_steps": n, "num_checkpoints": 1, "checkpoint_real_steps": [0],
                    "config": cfg, "curves": curves}

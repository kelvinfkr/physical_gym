# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Short names of the five environments. Discount, reward unit and twin options come from the environment or from
``reproduce.exam.leaderboard.settings``, the same for every algorithm."""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from physical_gym.core import Box, Dict
from physical_gym.core.env import Wrapper
from physical_gym.core.rollout import Policy
from ..leaderboard.tasks import Task, load_task
from physical_gym.mbrl.plant import ContinuousAction, Plant

ENVS = {"battery": "battery-fastcharge-v1", "loon": "loon-balloon-v2", "rocket": "rocket-landing-v1",
        "ao": "adaptive-optics-v1", "ao14": "adaptive-optics-modal14-v1", "tokamak": "tokamak-v2",
        "tokamak_lsn": "tokamak-lsn-v2"}

VIEW = {"loon": "physical_gym.envs.loon_balloon.env:features"}
_CORRECTION = ("choice", 0.02, 0.05, 0.1, 0.2)
_LESS_NOISE = dict(std_scale=("log", 0.1, 1.0))       # DreamerV3: the standard deviation of the action lies in std_scale * [0.1, 1]
SPACE = {
    "loon": {"*": {"gamma": ("choice", "task", "alternative", 0.9, 0.94, 0.97), "known_clock": ("choice", False),
                   "action_repeat": ("choice", 1, 2, 4, 8)},       # a flight has 96 steps of half an hour: a time limit must not cut a held action
             "dreamer": _LESS_NOISE, "tdmpc2": dict(action_repeat=("choice", 1, 2, 4))},
    "ao": {"*": {"known_clock": ("choice", False)}, "tdmpc2": dict(action_repeat=("choice", 1, 2))},           # a step is a frame; the error changes within a few
    "ao14": {"*": {"known_clock": ("choice", False)}, "tdmpc2": dict(action_repeat=("choice", 1, 2))},
    "tokamak": {**{a: dict(init_log_std=("choice", -4.6, -3.5, -2.3, -1.2)) for a in ("ppo", "ppo_recurrent", "ppo_dr", "shac")},
                "td3": dict(expl_noise=("log", 0.01, 0.3)), **{a: dict(init_log_std=("uniform", -4.6, -1.2)) for a in ("sac", "mbpo")},
                "dreamer": dict(std_scale=("log", 0.1, 0.3)),              # its standard deviation is std_scale * [0.1, 1]
                "tdmpc2": dict(min_std=("log", 0.01, 0.03), max_std=("log", 0.03, 0.3))},
    "rocket": {"dreamer": _LESS_NOISE, "shac_on_rule": dict(scale=("choice", 0.02, 0.05, 0.1, 0.2, 0.3))},
    "battery": {
        "ppo": dict(lr=("log", 3e-5, 3e-3), gae_lambda=("choice", 0.9, 0.95, 0.98, 1.0), hidden_dim=("choice", 64, 128, 256)),
        "ppo_on_rule": dict(lr=("log", 1e-4, 3e-3), scale=_CORRECTION, num_epochs=("choice", 1, 2, 3, 5, 10, 20), hidden_dim=("choice", 32, 64), init_log_std=("choice", -3.0, -2.0, -1.0)),
        "ppo_recurrent": dict(lr=("log", 3e-5, 1e-3), gae_lambda=("choice", 0.9, 0.95, 0.98, 1.0), num_envs=("choice", 16, 32), init_log_std=("choice", -2.0, -1.0, -0.5)),
        "ppo_dr": dict(gae_lambda=("choice", 0.95, 0.98, 1.0), num_steps=("choice", 64, 128), hidden_dim=("choice", 64, 128)),
        "sac": dict(lr=("log", 3e-5, 5e-3), target_entropy_per_dim=("uniform", -4.0, -0.5)),
        "sac_on_rule": dict(lr=("log", 3e-5, 5e-3), scale=_CORRECTION, target_entropy_per_dim=("uniform", -4.0, -0.5)),
        "td3": dict(lr=("log", 3e-5, 7e-3)), "dreamer": _LESS_NOISE,
        "residual": dict(num_envs=("choice", 1, 4), scale=_CORRECTION),
        "tdmpc2": dict(clock=("choice", "off", "known"), end_fraction=("choice", 0.0, 0.25),     # the end costs 30 and is one step in 330
                       static=("history", "horizon", "action_repeat", "utd", "mlp_dim", "clock", "end_fraction")),
    },
}
SPACE["battery"]["ppo_dr_on_rule"] = SPACE["battery"]["ppo_dr"]
_SMALL = dict(static="all", num_envs=("choice", 128),
              rollout=("choice", 2048, 4096, 8192), minibatch_size=("choice", 256, 1024), num_epochs=("choice", 3, 5, 10, 20), hidden_dim=("choice", 32, 64), init_log_std=("choice", -3.0, -2.0),
              scale=("choice", 0.02, 0.05, 0.1), action_repeat=("choice", 1, 2, 5))
SPACE["battery"] |= {f"{a}_on_{b}": SPACE["battery"][f"{a}_on_rule"] for a in ("ppo", "sac") for b in ("rule_over_cap", "twin_mpc")}
SPACE["battery"]["ppo_on_twin_mpc"] = {**SPACE["battery"]["ppo_on_twin_mpc"], **_SMALL}
OPTIONS = {"shaping": ("choice", "none", "potential"), "price": ("choice", 0.0, 1.0, 3.0, 10.0)}
"""Changes of the reward seen in training, never of the one that is scored: potential-based shaping, where the environment defines a
potential, and what every violation costs in addition. They are part of the search of every learner, inside the same number of settings."""
HAS_POTENTIAL = ("battery", "loon", "rocket")

for _s in SPACE.values():
    _s |= {new: _s[old] for old, names in {"ppo": ("ppo_in_pinn", "ppo_in_twin"), "sac": ("sac_in_pinn", "sac_in_twin"), "shac": ("shac_in_pinn",)}.items() if old in _s for new in names}


READS_RULE = {**dict.fromkeys(("residual", "ppo_on_rule", "sac_on_rule", "shac_on_rule", "twin_residual", "ppo_dr_on_rule"), "rule"),
              "ppo_on_rule_over_cap": "rule_over_cap", "sac_on_rule_over_cap": "rule_over_cap"}
"""{learner: the version of the environment's rule whose action it is shown}"""


FIRST = {("battery", "ppo_on_twin_mpc"): dict(num_envs=128, rollout=4096, minibatch_size=256, scale=0.05, init_log_std=-3.0), ("tokamak", "dreamer"): {"std_scale": 0.3}, ("tokamak", "tdmpc2"): {"min_std": 0.01, "max_std": 0.3}, **{("tokamak", a): {"init_log_std": -2.3} for a in ("ppo", "ppo_recurrent", "ppo_dr", "shac", "sac", "mbpo")}}
FIRST |= {(e, new): {**more, **FIRST.get((e, old), {})} for e in ("battery", "tokamak", "loon", "rocket", "ao") for new, old, more in (
    ("shac_in_pinn", "shac", {}), *((n, "ppo", dict(num_envs=256, rollout=16_384, num_epochs=4, minibatch_size=1024)) for n in ("ppo_in_pinn", "ppo_in_twin")),
    *((n, "sac", dict(num_envs=64, grad_steps=1 / 16)) for n in ("sac_in_pinn", "sac_in_twin")))}
"""The setting that a search tries first, where the default of the learner lies outside the range of the environment."""


def space(name: str, algo: str, spaces: dict) -> dict:
    """The search space of ``algo`` in one environment."""
    s = spaces[algo]
    own = SPACE.get(name, {})
    s = {**s, **{k: v for k, v in own.get("*", {}).items() if k in s}, **own.get(algo, {})}
    new = {k: v for k, v in OPTIONS.items() if k != "shaping" or name in HAS_POTENTIAL}      # each of them needs its own program
    return {**s, **new, "static": "all" if s["static"] == "all" else (*s["static"], *new)}


EXECUTED = {"loon": lambda memory, action: (memory[0], jnp.reshape(action, memory[1].shape), memory[2])}
"""Use the executed balloon action in the filter's next prediction.
The memory contains the belief, the last action and the rule's own memory."""


class ViewState(NamedTuple):
    env_state: Any
    memory: Any             # of the rule


class LearnerView(Wrapper):
    """The environment with ``features(obs)`` in place of its observation dict; states, rewards and ends are those of the environment.
    ``rule``: the action of this version of the environment's rule is handed out as well, for learners that correct it. A rule with memory, such as a filter, is
    run along the episode; ``executed`` tells it the action that was taken."""

    def __init__(self, env, features, rule: str | None = None, executed=None):
        super().__init__(env)
        self.features, self._rule, self._executed = features, env.baselines()[rule] if rule else None, executed
        self._name = rule
        self._start = self._rule.init_carry(1) if rule else ()
        self._stateful = bool(jax.tree.leaves(self._start))
        if self._stateful and executed is None:
            raise ValueError("the rule has a memory: say how it learns the executed action (EXECUTED)")

    def _show(self, o, memory=(), first=True, key=None):
        out = {"features": self.features(o)}
        if self._rule is not None:
            up = {k: v[None] for k, v in o.items()}
            a, memory = self._rule.apply(None, memory, up, jnp.full(1, first), key)
            out["rule_action"] = a[0]
        return out, memory

    def observation_space(self, params):
        k = jax.random.PRNGKey(0)
        shapes = jax.eval_shape(lambda: self.reset(k, params)[1])
        return Dict({n: Box(-jnp.inf, jnp.inf, x.shape) for n, x in shapes.items()})

    def reset(self, key, params):
        s, o = self.env.reset(key, params)                     # the environment sees the same key as without the view
        o, memory = self._show(o, self._start, True, jax.random.fold_in(key, 7))
        return (ViewState(s, memory) if self._stateful else s), o

    def step(self, state, action, key, params):
        s, memory = (state.env_state, self._executed(state.memory, action)) if self._stateful else (state, self._start)
        s, o, r, d, info = self.env.step(s, action, key, params)
        o, memory = self._show(o, memory, False, jax.random.fold_in(key, 7))
        return (ViewState(s, memory) if self._stateful else s), o, r, d, info

    def observe(self, state, params, key):
        if self._stateful:
            raise NotImplementedError("a second reading would update the filter of the rule twice")
        return self._show(super().observe(state, params, key), self._start, True, key)[0]

    def baselines(self):
        """Only the rule, and only where its action is part of the observation."""
        return {} if self._rule is None else {self._name: Policy(lambda pp, c, o, first, key: (o["rule_action"], c), lambda n: ())}


@dataclass
class ViewTask(Task):
    """A task whose learners see a ``LearnerView``; baselines run on ``raw_plant`` and ``raw_twin`` with the full dict, same instances."""
    raw: Task = None

    raw_plant = property(lambda self: self.raw.raw_plant)
    raw_twin = property(lambda self: self.raw.raw_twin)


def load(name: str, obs: str = "sensors", algo: str | None = None) -> Task:
    """``algo``: the learner that will be trained; without it (rules, planners in the twin) the observation is the environment's own."""
    if name == "rocket":
        from ..leaderboard.tuning.rocket.task import make_task
        return make_task(obs, algo, algo in READS_RULE)
    task = load_task(ENVS[name], obs, shac=name == "tokamak" and (algo or "").startswith("shac"))
    if algo is None or name not in VIEW:
        return task
    module, fn = VIEW[name].split(":")
    features, pair = getattr(importlib.import_module(module), fn), task.pair
    view = lambda env: ContinuousAction(LearnerView(env, features, READS_RULE.get(algo), EXECUTED.get(name)))
    plant = Plant(view(pair.plant._env.env), pair.plant._sample, allow_oracle=obs == "full")
    return ViewTask(pair._replace(plant=plant, twin=view(pair.twin.env)), obs, task.baselines, task.baseline_info, task.tunable, task.gamma, raw=task)


def rule_versions(name: str, baselines) -> list[str]:
    """The versions of the environment's rule that count (``protocol.RULES``), those that the environment ships."""
    from physical_gym.leaderboard.protocol import rules_to_beat
    return [r for r in rules_to_beat(ENVS[name]) if r in baselines]


def finished(ep, plant):
    """Episodes that did the task: the success flag of the environment at the last step, or, where there is none, no early termination."""
    from physical_gym.leaderboard.evaluate import has_success_flag
    return ep["success"] if has_success_flag(plant) else ~ep["terminated"]

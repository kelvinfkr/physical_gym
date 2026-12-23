# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
import dataclasses

import jax.numpy as jnp

from reproduce.exam.mbrl import residual
from reproduce.exam.runs import envs, learners as RL

NAME = "tokamak-v2"


def _controller(base):
    def policy(pair):
        env = pair.twin.env
        return getattr(env, "unwrapped", env).baselines()[base]
    return policy


BASES = {"lqg": "LQG", "rule": "rule"}


def called(name, base):
    """The name of a row; "residual" alone is residual TD3 on the rule, as in every other environment."""
    return name if (name, base) == ("residual", "rule") else f"{name}_on_{base}"


for _b in BASES:
    residual.register_rule(f"{NAME}/{_b}", _controller(_b))


def corrects(base, learner, name, label):
    def train(pair, configs, steps, seeds):
        if pair.name != NAME:
            raise SystemExit(f"{name} is for {NAME}, not {pair.name}")
        names = pair.twin.env.unwrapped.coil_names
        free = jnp.asarray([0.0 if n == "G" else 1.0 for n in names], jnp.float32)
        out: list = [None] * len(seeds)
        by_scale: dict = {}
        for i, c in enumerate(configs):
            by_scale.setdefault(float(c["scale"]), []).append(i)
        for scale, idx in by_scale.items():
            env = residual.ResidualEnv(pair._replace(name=f"{NAME}/{base}"), residual.Config(scale=scale))
            env.scale = scale * free
            inner = [{k: v for k, v in configs[i].items() if k != "scale"} for i in idx]
            for i, r in zip(idx, learner.train(pair._replace(plant=env), inner, steps, [seeds[i] for i in idx])):
                r.policy = RL._corrected(env, r.policy)
                out[i] = r
        return out
    return dataclasses.replace(learner, name=name, tier="T3", label=label, train=train, obs=("sensors",), defaults={**learner.defaults, "scale": 0.03},
                               deviations=[*learner.deviations, f"learns a correction of the {BASES[base]} of the environment on every coil but G"])


def more(general: dict) -> dict:
    """The learners of this environment, made from the general ones; the official run takes them from here. "ppo_on_rule", "sac_on_rule" and "residual"
    replace the general learners of the same name, which correct the coil G too: their policies would be played wrongly by those."""
    b, out = general, {}
    td3 = dataclasses.replace(b["td3"], defaults={**b["td3"].defaults, "zero_init": True, "policy_start": 2000})
    for base, label in BASES.items():
        for x, name, title in ((b["ppo"], "ppo", "PPO"), (b["ppo_recurrent"], "ppo_recurrent", "PPO with a GRU"), (b["sac"], "sac", "SAC"), (td3, "residual", "Residual TD3")):
            out[called(name, base)] = corrects(base, x, called(name, base), f"{title} on the {label}")
    out["sac_on_rule"].defaults["init_log_std"] = -2.3          # the setting that is tried first; the default of the learner, 0, is outside the range
    if "shac_on_lqg" in b:                                      # the same learner; its three further settings are named, all off
        s = b["shac_on_lqg"]
        out["shac_on_lqg"] = dataclasses.replace(s, defaults={**s.defaults, "correction_cost": 0.0, "see_memory": False, "deterministic": False})
    return out


SC = ("choice", 0.01, 0.03, 0.1, 0.3)
_HISTORY = dict(history=("choice", 1, 4, 8))
_NOISE = ("choice", -3.0, -2.0, -1.0, -0.5)
_ON_LQG = {"ppo": dict(_HISTORY, init_log_std=_NOISE), "ppo_recurrent": dict(init_log_std=_NOISE), "sac": dict(_HISTORY, init_alpha=("log", 1e-4, 0.3)), "td3": {}}
# On the rule: the same, with the standard deviation of the exploration down to 0.01 of the largest correction.
_ON_RULE = {"ppo": dict(_HISTORY, init_log_std=("choice", -4.6, *_NOISE[1:])), "ppo_recurrent": dict(init_log_std=("choice", -4.6, *_NOISE[1:])),
            "sac": dict(_ON_LQG["sac"], init_log_std=("uniform", -4.6, -0.5)), "td3": dict(expl_noise=("log", 0.01, 0.5))}
_S03 = dict(scale=0.03)
SHAC_FIRST = [dict(scale=0.1), _S03, dict(scale=0.3), {**_S03, "actor_lr": 1e-5}, {**_S03, "correction_cost": 0.1}, dict(scale=0.1, deterministic=True),
              dict(scale=0.1, deterministic=True, actor_lr=1e-4), {**_S03, "deterministic": True}, {**_S03, "actor_lr": 1e-4, "see_memory": True}]


def search_ranges():
    """The ranges above for this program only; importing the module changes nothing for the other environments."""
    for b, own in (("lqg", _ON_LQG), ("rule", _ON_RULE)):
        for a, ch in own.items():
            s = RL.SPACES[a]
            RL.SPACES[called("residual" if a == "td3" else a, b)] = {**s, **ch, "static": (*(s if s["static"] != "all" else {}).get("static", ()), "scale"), "scale": SC}
    if "shac_on_lqg" in RL.SPACES:
        RL.SPACES["shac_on_lqg"] = {**RL.SPACES["shac_on_lqg"], "scale": SC[:4], "actor_lr": ("log", 1e-5, 1e-3), "horizon": ("choice", 4, 8, 16, 32), "init_log_std": ("choice", -4.6, -3.5, -2.0, -1.2),
                                   "correction_cost": ("choice", 0.0, 0.01, 0.1, 1.0), "see_memory": ("choice", False, True),
                                   "static": (*RL.SPACES["shac_on_lqg"]["static"], "correction_cost", "see_memory", "deterministic")}
    envs.FIRST["tokamak", "shac_on_lqg"] = SHAC_FIRST[0]

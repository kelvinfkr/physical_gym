# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Adaptive optics learners for both mirrors.

``scale`` sets the action size as a fraction of the environment's action range.
``stack`` counts the frames of readings and commands in the observation.
``reward_shift`` subtracts the rule's mean reward per frame on 64 tuning episodes
during training. Every episode has the same duration.

An ``_on_rule`` or ``_on_twin_mpc`` policy sees the controller's action and adds
a correction. The policy carries the controller memory and frame history so
that it can act on the environment's own observations.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

import physical_gym as pg
from physical_gym.core.rollout import Policy
from reproduce.exam.leaderboard.learners import Learner, Trained

from . import learn as L

# leaderboard name -> (name in learn.py, base)
METHODS = {"ppo": ("ppo", None), "ppo_recurrent": ("rppo", None), "sac": ("sac", None), "td3": ("td3", None), "shac": ("shac", None), "shac_20m": ("shac", None), "ppo_dr": ("ppo_dr", None), "ppo_dr_20m": ("ppo_dr", None), "mbpo": ("mbpo", None),
           "dreamer": ("dreamer", None), "pets": ("pets", None), "cem": ("cem", None), "mppi": ("mppi", None), "cem_on_rule": ("cem", None), "mppi_on_rule": ("mppi", None),
           "ppo_on_rule": ("ppo", "polc"), "ppo_recurrent_on_rule": ("rppo", "polc"), "sac_on_rule": ("sac", "polc"), "residual": ("td3", "polc"), "shac_on_rule": ("shac", "polc"), "shac_on_rule_20m": ("shac", "polc"),
           "ppo_dr_on_rule": ("ppo_dr", "polc"), "ppo_dr_on_rule_20m": ("ppo_dr", "polc"), "mbpo_on_rule": ("mbpo", "polc"), "tdmpc2_on_rule": ("tdmpc2", "polc"), "dreamer_on_rule": ("dreamer", "polc"), "pets_on_rule": ("pets", "polc"),
           "ppo_on_twin_mpc": ("ppo", "twin_mpc"), "sac_on_twin_mpc": ("sac", "twin_mpc"), "residual_on_twin_mpc": ("td3", "twin_mpc"), "shac_on_twin_mpc_20m": ("shac", "twin_mpc"),
           "shac_on_lqg_20m": ("shac", "lqg"),
           "ppo+best_of_72": ("ppo", None), "ppo_recurrent+best_of_72": ("rppo", None)}
KNOWN_AS = {"rppo": "ppo_recurrent"}
TWIN_ONLY, PLANS = ("shac", "ppo_dr", "cem", "mppi"), ("cem", "mppi", "pets", "tdmpc2")
OWN = ("scale", "stack", "reward_shift")


def twin_steps(name: str) -> int:
    """Steps in the twin of one training: 20 million if the name says so, else the 4 million of the protocol. 0 for a method that learns on the plant or does not learn."""
    return 0 if METHODS[name][0] not in ("shac", "ppo_dr") else 20_000_000 if name.endswith("_20m") else 4_000_000


def config_of(setting: dict, fixed: dict, reward_shift: float) -> dict:
    """Combine the fixed settings, search choices and reward shift."""
    if "utd" in fixed:          # TD-MPC2
        fixed = {"temperature": 0.5, **fixed}
    c = {**fixed, **setting}
    on = c.pop("center", True)
    if on is False and "center_neg_reward" in c:
        c["center_neg_reward"] = False
    if "init_log_std" in c and "gae_lambda" in c:        # PPO
        c.setdefault("norm_obs", True)
    return {**c, "scale": float(c.get("scale", 1.0)), "stack": int(c.get("stack", 1)), "reward_shift": float(reward_shift) if on else 0.0}


def plain(env: L.OnBase, policy: Policy) -> Policy:
    """A policy for ``OnBase`` as one for the environment inside: base action, scale and frames move from the wrapper into the policy."""
    def see(obs, first, hist, mem):
        hist = jnp.where(first, jnp.tile(env._frame(obs), (env.stack - 1, 1)), hist)
        if env.base:
            mem = jax.tree.map(lambda a, b: jnp.where(first, a, b), env.base.init_carry(1), mem)
        return env._see(obs, hist, mem, first)

    def apply(pp, carry, obs, first, key):
        hist, mem, inner = carry
        o, b, hist, mem = jax.vmap(see)(obs, first, hist, mem)
        a, inner = policy.apply(pp, inner, o, first, key)
        return jnp.clip(b + env.scale * a, -1.0, 1.0), (hist, mem, inner)

    def init(n):
        mem = env.base.init_carry(1) if env.base else ()
        return jnp.zeros((n, env.stack - 1, env.hist_dim)), jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *jnp.shape(x))), mem), policy.init_carry(n)
    return Policy(apply, init)


def mirror(pair, base, c):
    raw_p, raw_t = pg.make(pair.name)[0].core.unwrapped, pg.make(pair.name, role="twin")[0].core.unwrapped
    return L.wrapped(pair._replace(reward_scale=0.1, gamma=raw_p.gamma), raw_p, raw_t, base, c["scale"], False, c["stack"], c["reward_shift"])


def _train(algo, base):
    def train(pair, configs, steps, seeds):
        traced = L.TRACED.get({"rppo": "ppo", "ppo_dr": "ppo"}.get(algo, algo), ())
        configs = [{k: tuple(v) if isinstance(v, list) else v for k, v in c.items()} for c in configs]
        out, groups = [None] * len(seeds), {}
        for i, c in enumerate(configs):
            groups.setdefault(repr(sorted((k, v) for k, v in c.items() if k not in traced)), []).append(i)
        for idx in groups.values():
            c = configs[idx[0]]
            view = mirror(pair, base, c)
            bare = [{k: v for k, v in configs[i].items() if k not in OWN} for i in idx]
            runs = L.TRAIN[algo](view, bare, int(steps), [seeds[i] for i in idx])
            assert len(runs) == len(idx), f"{algo}: {len(runs)} policies for {len(idx)} seeds"
            for i, (policy, pp, plant, twin, curve) in zip(idx, runs):
                extra, twin = ({"twin_steps_per_decision": curve["twin_steps_per_decision"]}, 0) if algo in ("cem", "mppi") else ({}, twin)
                x, y = curve["step"], [v + 1000 * c["reward_shift"] for v in curve["return"]]         # the return as the environment pays it
                out[i] = Trained(plain(view.plant, policy) if isinstance(view.plant, L.OnBase) else policy, pp, plant,
                                 {"step": x, "return": y, "episodes": [1] * len(x)}, twin, curve.get("model_steps", 0), extra)
        return out
    return train


def learners() -> dict[str, Learner]:
    """Return the mirror methods by row name. Plain TD-MPC2 uses the general learner."""
    from reproduce.exam.runs.learners import all_learners
    known, out = all_learners(), {}
    for name, (algo, base) in METHODS.items():
        ref = known[KNOWN_AS.get(algo, algo)]
        first = {k: r[0] if isinstance(r, list) else r[1] for k, r in L.SPACES[algo].items()}         # placeholders: a registration names every key
        on = " on the rule" if name.endswith("_on_rule") or base == "polc" else {None: "", "lqg": " on LQG", "twin_mpc": " on the MPC on the twin"}[base]
        notes = ["a constant may be subtracted from the reward in training (reward_shift)"]
        out[name] = dataclasses.replace(ref, name=name, tier="T3" if base else ref.tier, label=ref.label + on + (f", {twin_steps(name) // 1_000_000} million twin steps" if twin_steps(name) else ""), defaults={**first, **L.FIXED[algo], "scale": 1.0, "stack": 1, "reward_shift": 0.0, **({"norm_obs": True} if "clip_eps" in first else {}), **({"zero_init": True, "policy_start": 20_000} if algo == "td3" and base else {})},
                                        candidates=[{}], train=_train(algo, base), uses_plant=algo not in TWIN_ONLY, plans=algo in PLANS, twin_steps=twin_steps(name),
                                        obs=("belief",) if base == "twin_mpc" else ("sensors",), deviations=notes + ([f"learns a correction{on}, whose action it also sees"] if base else []))
    return out

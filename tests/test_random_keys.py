# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""A policy never gets a random key that an environment or the draw of its parameters uses."""
import jax
import jax.numpy as jnp
import numpy as np

import physical_gym as pg
from physical_gym.core.rollout import as_policy
from physical_gym.correction import wrap
from physical_gym.mbrl.scenarios import make_pair

EPISODES, STEPS = 3, 5


def _family(keys, depth=2):
    """The keys and what splits of up to 16 parts make of them."""
    out = {tuple(np.asarray(k).tolist()) for k in keys}
    return out if depth == 0 else out | _family([c for k in keys for c in jax.random.split(k, 16)], depth - 1)


def test_the_keys_of_a_policy_do_not_lead_to_the_parameters():
    seen = []

    def policy(key, obs):
        jax.debug.callback(lambda k: seen.append(np.asarray(k)), key)
        return jnp.zeros((EPISODES, 1))

    pg.evaluate("Pendulum-v1", policy, seed=7, episodes=EPISODES, max_steps=STEPS)
    jax.effects_barrier()
    draws = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(7), 1), EPISODES)          # what `sample_params` gets
    assert len(seen) == STEPS and len({tuple(k.tolist()) for k in seen}) == STEPS
    assert not {tuple(k.tolist()) for k in seen} & _family(draws)


def test_the_controller_under_a_correction_has_a_key_of_its_own():
    seen = []

    def controller(key, obs):
        jax.debug.callback(lambda k: seen.append(np.asarray(k)), key)
        return {"valve": jnp.zeros(1), "measure": jnp.zeros(1, jnp.int32)}

    env = wrap(make_pair("toy-tank-v1"), as_policy(controller), scale=0.1).twin
    p, key = env.default_params(), jax.random.PRNGKey(3)
    s, _ = env.reset(key, p)
    env.step(s, jnp.zeros(env.act_dim), key, p)
    jax.effects_barrier()
    assert len(seen) == 2 and not {tuple(k.tolist()) for k in seen} & _family([key])

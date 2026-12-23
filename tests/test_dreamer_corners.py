# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Settings at the edge of what ``DreamerConfig`` allows."""
import dataclasses
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.mbrl import dreamer as D
from physical_gym.core.spaces import Discrete

from dreamer_tiny import KEY, TINY, pendulum


def tiny_loss(starts, gamma):
    c = D.Config(batch_length=2, imag_last=starts, imag_length=2)
    p = D.params_init(KEY, 2, 1, c)
    b = {a: jnp.zeros((1, 3), bool) for a in ("first", "last", "term")}
    b.update(obs=jnp.zeros((1, 3, 2)), act=jnp.zeros((1, 3, 1)), rew=jnp.zeros((1, 3)), deter0=jnp.zeros((1, c.deter)),
             stoch0=jnp.zeros((1, c.stoch), jnp.int32))
    grad = jax.value_and_grad(lambda q: D.dreamer_loss(q, q["val"], b, (0.0, 0.0), KEY, gamma, c)[0])
    return grad(p)


@pytest.mark.parametrize("starts, gamma", [(1, 0.99), (2, 0.0), (1, 0.0)])
def test_one_start_and_zero_discount(starts, gamma):
    for g in (gamma, jnp.float32(gamma)):
        loss, grad = tiny_loss(starts, g) if not isinstance(g, jax.Array) else jax.jit(lambda x: tiny_loss(starts, x))(g)
        assert np.isfinite(loss) and all(np.isfinite(x).all() for x in jax.tree.leaves(grad))


def test_weights_of_imagined_states():
    con = jnp.array([[0.8, 0.9, 0.5]])
    for g in (0.0, 0.9):
        want = [[0.8, 0.8 * 0.9 * g, 0.8 * 0.9 * 0.5 * g * g]]
        np.testing.assert_allclose(D.imagined_weight(con, g), want, rtol=1e-6)
        np.testing.assert_allclose(jax.jit(D.imagined_weight)(con, g), want, rtol=1e-6)


@pytest.mark.parametrize("ratio", [48.0, 128.0, 192.0, 256.0, 384.0, 512.0])
def test_ratio_is_the_one_asked_for(ratio):
    p = D.plan(D.Config(train_ratio=ratio), 80_000, 200)
    assert p["train_ratio"] == ratio and p["real_steps"] <= 80_000
    if ratio in (128.0, 256.0, 512.0):                                    # exact in one round: the schedule of the published runs
        assert (p["collect"], p["updates"]) == (1, ratio / 128)


def test_ratio_close_if_no_block_is_exact():
    p = D.plan(D.Config(train_ratio=100.0), 80_000, 200)
    assert abs(p["train_ratio"] / 100.0 - 1.0) < 0.05


def test_imagined_steps_are_counted_once():
    c = dataclasses.replace(TINY, num_envs=1, batch_size=1, batch_length=4, train_ratio=4.0, imag_last=8, num_checkpoints=1)
    u = D.train(pendulum(), c, KEY, 600)[3]
    assert u["model_steps"] == u["plan"]["gradient_steps"] * 4 * c.imag_length


def test_discrete_actions_are_refused():
    with pytest.raises(ValueError, match="continuous"):
        D.make_program(pendulum()._replace(plant=SimpleNamespace(action_space=lambda: Discrete(2))), TINY, 2000)

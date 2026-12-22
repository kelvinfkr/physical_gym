# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
import json

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core import spaces as S


def test_box_sample_contains_and_bounds():
    sp = S.Box(np.array([0.0, -1.0, -np.inf]), np.array([1.0, np.inf, np.inf]), unit="m")
    xs = jax.vmap(sp.sample)(jax.random.split(jax.random.PRNGKey(0), 500))
    assert xs.shape == (500, 3)
    assert bool(jax.vmap(sp.contains)(xs).all())
    assert np.all(np.asarray(xs[:, 0]) <= 1.0) and np.all(np.asarray(xs[:, 1]) >= -1.0)
    assert not bool(sp.contains(jnp.array([2.0, 0.0, 0.0])))
    assert not bool(sp.contains(jnp.zeros(4)))                 # wrong shape
    assert not bool(sp.contains(jnp.zeros(3, jnp.int32)))      # wrong kind
    json.dumps(sp.to_dict())                                    # inf -> "inf", JSON-safe


def test_integer_box_discrete_multidiscrete():
    ib = S.Box(0, 4, (5,), jnp.int32)
    d = S.Discrete(3, start=1)
    md = S.MultiDiscrete([2, 3, 4])
    keys = jax.random.split(jax.random.PRNGKey(1), 300)
    for sp in (ib, d, md):
        xs = jax.vmap(sp.sample)(keys)
        assert bool(jax.vmap(sp.contains)(xs).all())
    xs = np.asarray(jax.vmap(md.sample)(keys))
    assert xs.min() == 0 and list(xs.max(0)) == [1, 2, 3]
    assert set(np.asarray(jax.vmap(d.sample)(keys)).tolist()) == {1, 2, 3}
    assert not bool(d.contains(jnp.int32(0))) and not bool(md.contains(jnp.array([2, 0, 0])))


def test_dict_tuple_jit_and_flatten():
    sp = S.Dict({"a": S.Box(0.0, 1.0, (2, 3)), "b": S.Discrete(4),
                 "c": S.Tuple([S.Box(-1.0, 1.0, ()), S.MultiDiscrete([3, 3])])})
    x = jax.jit(sp.sample)(jax.random.PRNGKey(2))
    assert bool(jax.jit(sp.contains)(x))
    assert not bool(sp.contains({"a": x["a"], "b": x["b"]}))
    assert S.flat_dim(sp) == 6 + 1 + 1 + 2
    xb = jax.vmap(sp.sample)(jax.random.split(jax.random.PRNGKey(3), 7))
    assert S.flatten(sp, xb).shape == (7, 10)
    json.dumps(sp.to_dict())

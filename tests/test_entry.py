# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The public entry points limit actions to the action space and refuse 64-bit mode where a task does not support it."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym as pg
from physical_gym import assim, core
from physical_gym.core import spaces as S
from physical_gym.envs.classic.parity import x64
from physical_gym.envs.entry import limit

KEY = jax.random.PRNGKey(0)
FIVE = ["battery-fastcharge-v1", "adaptive-optics-modal14-v1", "tokamak-v2", "rocket-landing-v1", "loon-balloon-v2"]


def _same(a, b):
    a, b = jax.tree.leaves(a), jax.tree.leaves(b)
    return len(a) == len(b) and all(np.array_equal(x, y, equal_nan=np.issubdtype(np.asarray(x).dtype, np.floating)) for x, y in zip(a, b))


@pytest.mark.parametrize("role", ["plant", "twin"])
@pytest.mark.parametrize("name", FIVE)
def test_actions_are_limited_and_those_inside_change_nothing(name, role):
    env, p = pg.make(name, role=role)
    space = env.action_space(p)
    lo, hi = (jnp.broadcast_to(jnp.asarray(b, jnp.float32), space.shape) for b in (space.low, space.high))
    actions = [space.sample(k) for k in jax.random.split(KEY, 4)] + [lo, hi]
    raw = env.core
    assert type(raw) is type(core.make(name if role == "plant" else pg.compat.twin_id(name)))
    s0, o0 = raw.reset(KEY, p)
    before, now = jax.jit(raw.step), jax.jit(env.step)
    s, t = s0, s0
    for i, a in enumerate(actions):                      # inside: bit for bit what the environment itself does
        k = jax.random.fold_in(KEY, i)
        s, o, r, _, info = before(s, a, k, p)
        o2, t, r2, *_, info2 = now(k, t, a, p)
        assert _same((s, o, r, info["costs"]), (t, o2, r2, info2["costs"]))
    over = jnp.where(jnp.arange(lo.size).reshape(lo.shape) % 2 == 0, hi + 5.0, lo - 5.0)
    assert _same(now(KEY, s, over, p), now(KEY, s, jnp.clip(over, lo, hi), p))
    assert not any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(vars(env)))


def test_every_entry_limits_the_tilt_of_the_rocket():
    name, over = "rocket-landing-v1", jnp.array([1.5, -1.5, 0.4, -1.0])
    space = core.make(name).action_space(None)
    inside = jnp.clip(over, space.low, space.high)

    def run(step, state, a):
        for i in range(30):
            state = step(state, a, jax.random.fold_in(KEY, i))
        return state

    raw = core.make(name)
    p = raw.default_params()
    s0 = raw.reset(KEY, p)[0]
    free = jax.jit(lambda s, a, k: raw.step(s, a, k, p)[0])
    assert not _same(run(free, s0, over), run(free, s0, inside))           # the environment itself leaves the limit to its caller
    for obs in ("sensors", "belief"):
        env = assim.make(name, obs=obs)
        s0 = env.reset(KEY, p)[0]
        step = jax.jit(lambda s, a, k: env.step(s, a, k, p)[0])
        assert _same(run(step, s0, over), run(step, s0, inside)), obs
    envs, _ = pg.make_vec(name, 2)
    s0 = envs.reset(KEY, p)[1]
    step = jax.jit(lambda s, a, k: envs.step(k, s, a, p)[1])
    both = lambda a: jnp.stack([a, 0.5 * inside])                                                     # noqa: E731
    assert _same(run(step, s0, both(over)), run(step, s0, both(inside)))
    score = lambda a: pg.evaluate(name, lambda key, obs: jnp.broadcast_to(a, (2, 4)), episodes=2, max_steps=60)["returns"]     # noqa: E731
    assert np.array_equal(score(over), score(inside))


def test_limit():
    space = S.Dict({"x": S.Box(-1.0, 2.0, (2,)), "n": S.Discrete(3), "free": S.Box(-jnp.inf, jnp.inf, ())})
    a = limit(space, {"x": jnp.array([5.0, jnp.nan]), "n": 7, "free": 1e9})
    assert a["x"][0] == 2.0 and jnp.isnan(a["x"][1]) and a["n"] == 2 and a["free"] == 1e9
    box = S.Box(-1.0, 1.0, (1,))
    assert limit(box, 3.0).shape == () and limit(box, 3.0) == 1.0
    assert limit(box, jnp.ones(3)).shape == (3,)                              # left to the environment
    slope = jax.vmap(jax.grad(lambda x: limit(S.Box(-1.0, 1.0, ()), x)))(jnp.array([-2.0, -1.0, 0.3, 1.0, 2.0]))
    assert slope.tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]


@pytest.mark.parametrize("name", ["adaptive-optics-v1", "tokamak-lsn-v2", "loon-balloon-v2", "loon-balloon-pinn-v2"])
def test_64_bit_mode_is_refused_where_it_does_not_work(name):
    calls = [lambda: pg.make(name), lambda: pg.make_vec(name, 2), lambda: assim.make(name), lambda: pg.evaluate(name, None)]
    if "pinn" not in name:
        calls.append(lambda: pg.learn(name, "ppo", steps=1))
    with x64(True):
        for call in calls:
            with pytest.raises(RuntimeError, match="only JAX's default 32-bit mode"):
                call()


@pytest.mark.parametrize("name", ["battery-fastcharge-v1", "rocket-landing-v1", "toy-tank-v1", "Pendulum-v1"])
def test_64_bit_mode_works_elsewhere(name):
    with x64(True):
        env, p = pg.make(name)
        obs, s = env.reset(KEY, p)
        end = jax.jit(lambda s: jax.lax.scan(lambda c, k: (env.step(k, c, env.sample_action(k, p), p)[1], None), s, jax.random.split(KEY, 3))[0])(s)
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(end) if jnp.issubdtype(x.dtype, jnp.floating))

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Held actions, the clock told to the model, and what a policy may see when it runs."""
import dataclasses
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.mbrl import dreamer as D
from physical_gym.mbrl.plant import VecPlant
from physical_gym.train.spaces_util import ObsFlattener

from dreamer_tiny import KEY, TINY, pendulum, tank


def test_held_actions_and_known_clock():
    """A decision is used for ``action_repeat`` calls, a new episode asks for a new one, the ledger counts plant steps, and
    the clock told to the model is the true age of the episode."""
    cfg = dataclasses.replace(TINY, action_repeat=3, num_envs=1, known_clock=True)
    pair = pendulum()
    pl, program = D.make_program(pair, cfg, 1300, snapshot=lambda st: (st.buf, st.age))
    pol, (buf, age), _, plant = jax.jit(program)(jax.random.PRNGKey(0))
    assert int(plant.real_steps) == pl["real_steps"] == 3 * pl["num_envs"] * (pl["warmup_iters"] + pl["cycles"] * pl["collect"]) <= 1300
    buf = jax.tree.map(lambda x: np.asarray(x[-1]), buf)
    n = int(buf.size[0])
    last, ages, first = buf.last[0, :n], buf.age[0, :n], buf.first[0, :n]
    assert last.sum() == pl["real_steps"] // 200 and np.all(ages[last] == 200)      # every episode has 200 steps
    assert first.sum() > 1 and np.all(ages[first] == 0)                             # no episode begins inside a hold
    inner = ~last & ~np.roll(last, -1)
    assert np.all(np.diff(ages)[inner[:-1]] == 3)
    left = np.asarray(D.clock(jnp.arange(201), 200))
    assert np.all(np.diff(left, axis=0) < 0) and left[199, 1] - left[200, 1] > 0.2 and np.allclose(left[[0, 200]], [[1, 1], [-1, -1]])
    act, init = D.make_act(pair, cfg)
    act = jax.jit(act)
    carry, out = init(pol), []
    for t in range(8):
        obs = jnp.array([1.0, 0.1 * t, 0.5 * t])
        a, carry = act(pol, carry, obs, t in (0, 7), jax.random.PRNGKey(t))
        out.append(float(a[0]))
    assert out[0] == out[1] == out[2] != out[3] == out[4] == out[5] != out[6] != out[7]
    assert int(carry[0][3]) == 3                                                    # one decision into a new episode


@pytest.mark.parametrize("steps, term, want", [(2, 0.0, 8.1), (3, 0.0, 7.29), (1, 0.0, 9.0), (2, 1.0, 0.0)])
def test_a_shortened_hold_is_discounted_by_its_steps(steps, term, want):
    """Hold of three steps, discount 0.9 per step, no reward, a value of 10 at the final observation; a true end has no value."""
    z = jnp.zeros((1, 2))
    g = D.held_discount(0.9**3, jnp.array([[6, 6 + steps]]), 3)
    y = D.lambda_return(z.at[0, 1].set(1.0), z.at[0, 1].set(term), z, z + 10.0, g, 0.95)
    np.testing.assert_allclose(y, [[want]], rtol=1e-5)


def test_full_holds_keep_their_returns_bit_for_bit():
    """No episode ends inside a hold: the returns are those of the one discount, up to the last bit."""
    k = jax.random.split(KEY, 4)
    rew, val, boot = (jax.random.normal(x, (6, 40)) for x in k[:3])
    last = (jnp.arange(40) % 13 == 12) * jnp.ones((6, 1))
    term = last * jax.random.bernoulli(k[3], 0.5, (6, 40))
    age = jnp.cumsum(jnp.where(jnp.arange(40) % 13 == 0, -48, 4)) * jnp.ones((6, 1), jnp.int32)        # after a final row the age starts again
    gamma = jnp.float32(0.997) ** 4
    g = D.held_discount(gamma, age, 4)
    inside = np.asarray(last[:, :-1] == 0)
    assert np.all(np.asarray(g)[inside] == np.asarray(gamma))
    old, new = (np.asarray(D.lambda_return(last, term, rew, val, x, 0.95, boot=boot)) for x in (gamma, g))
    assert np.array_equal(old[inside], new[inside])                                 # returns from a final row are masked in the loss


def test_time_limits_inside_a_hold_are_reached_and_get_the_right_discount(monkeypatch):
    """200 steps are 66 holds of three steps and one of two: the final rows come two steps after the last decision, and the loss uses that number. Without held
    actions the discount stays the one number it was."""
    seen, inner = [], D.lambda_return
    monkeypatch.setattr(D, "lambda_return", lambda last, term, rew, val, gamma, *a, **k: (seen.append(jnp.shape(gamma)), inner(last, term, rew, val, gamma, *a, **k))[1])
    for repeat in (1, 3):
        cfg = dataclasses.replace(TINY, action_repeat=repeat, num_envs=1)
        seen.clear()
        pl, program = D.make_program(pendulum(), cfg, 1300, snapshot=lambda st: st.buf)
        _, buf, _, _ = jax.jit(program)(jax.random.PRNGKey(0))
        assert () in seen and any(len(s) == 2 for s in seen) == (repeat > 1)
    buf = jax.tree.map(lambda x: np.asarray(x[-1]), buf)
    n = int(buf.size[0])
    age, last = buf.age[:, :n], buf.last[0, :n]
    steps = np.diff(age[0])[last[1:]]                                               # from the last decision to the end
    assert not buf.term.any() and set(steps.tolist()) == {2}
    np.testing.assert_allclose(np.asarray(D.held_discount(0.9**3, jnp.asarray(age), 3))[0][last[1:]], 0.9**steps, rtol=1e-5)


class Watched(VecPlant):
    """Keeps in its state what the plant is told and what it answers."""

    def __init__(self, plant, n, steps):
        super().__init__(plant, n)
        self.steps = steps

    def reset(self, key):
        state, obs = super().reset(key)
        n = self.num_envs
        return (state, jnp.int32(0), (jnp.zeros((self.steps, n, self.plant.act_dim)), jnp.zeros((self.steps, n)), jnp.zeros((self.steps, n), bool))), obs

    def step(self, state, actions, key):
        inner, t, tape = state
        inner, obs, r, d, info = super().step(inner, actions, key)
        return (inner, t + 1, tuple(x.at[t].set(y) for x, y in zip(tape, (actions, r, d)))), obs, r, d, info


@pytest.mark.parametrize("repeat", [1, 3])
def test_a_hold_ends_with_its_episode_and_the_plant_gets_the_action_of_the_model(repeat):
    """Every episode starts with a decision of its own, the rows hold the rewards of the steps of their hold, and no action is outside [-1, 1]
    although the sampled ones in the replay are."""
    pair = pendulum()
    cfg = dataclasses.replace(TINY, action_repeat=repeat, num_envs=1)
    pl = D.plan(cfg, 1300, 200)
    real = Watched(pair.plant, pl["num_envs"], pl["real_steps"])
    _, program = D.make_program(pair, cfg, 1300, real, snapshot=lambda st: st.buf)
    _, buf, _, (plant, t, tape) = jax.jit(program)(jax.random.PRNGKey(0))
    told, r, d = (np.asarray(x)[:, 0] for x in tape)
    assert int(t) == int(plant.real_steps) == pl["real_steps"] and d.sum() >= 5
    n, buf = int(buf.size[-1][0]), jax.tree.map(lambda x: np.asarray(x[-1][0]), buf)
    act, last, first, rew = buf.act[:n], buf.last[:n], buf.first[:n], buf.rew[:n]
    assert np.abs(told).max() <= 1.0 < np.abs(act).max()
    age, due = 0, []                                                                # the steps at which a decision is due, from the ends alone
    for x in d:
        due.append(age % repeat == 0)
        age = 0 if x else age + 1
    due = np.array(due)
    np.testing.assert_array_equal(told[due], np.clip(act[~last], -1.0, 1.0))
    np.testing.assert_array_equal(told, told[due][np.cumsum(due) - 1])
    np.testing.assert_array_equal(first[~last], np.concatenate([[True], d[:-1]])[due])
    start = np.flatnonzero(due)
    want = [sum(0.99**i * float(x) for i, x in enumerate(r[a:b])) * pair.reward_scale for a, b in zip(start, [*start[1:], len(r)])]
    got = rew[~first][:len(want)]                                                   # the row after each decision; the last hold may be open
    np.testing.assert_allclose(got, want[:len(got)], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("obs", ["sensors", "belief"])
@pytest.mark.parametrize("extra", [{}, {"action_repeat": 3, "known_clock": True, "std_scale": 0.1}])
def test_policy_does_not_see_reward_or_info(obs, extra):
    """The plant's reward and info are replaced by random numbers: every action stays the same, bit for bit."""
    pair = tank(obs)
    cfg = dataclasses.replace(TINY, **extra)
    flat = ObsFlattener(pair.plant.observation_space())
    params = D.params_init(KEY, flat.dim, pair.plant.act_dim, cfg)
    leaves, tree = jax.tree.flatten(params)                      # the heads start at zero: make the action depend on the memory
    params = tree.unflatten([x + 0.1 * jax.random.normal(jax.random.PRNGKey(i), x.shape) for i, x in enumerate(leaves)])
    fixed = jnp.array([pair.episode_steps, cfg.action_repeat, cfg.std_scale], jnp.float32)
    policy = D.DreamerPolicy(params["enc"], params["dyn"], params["pol"], jnp.zeros(flat.dim), jnp.ones(flat.dim), fixed)
    act, init = D.make_act(pair, cfg)

    @jax.jit
    def episode(noise):
        s, o = pair.plant.reset(KEY)

        def step(c, x):
            (s, o, mem), (t, k) = c, x
            a, mem = act(policy, mem, flat(o), t == 0, k)
            s, o, r, _, info = pair.plant.step(s, a, k)
            r, info = jax.tree.map(lambda v: v + noise * jax.random.normal(k, jnp.shape(v)), (r, info))
            return (s, o, mem), (a, r)

        return jax.lax.scan(step, (s, o, init(policy)), (jnp.arange(30), jax.random.split(KEY, 30)))[1]

    (a0, r0), (a1, r1) = episode(0.0), episode(1e3)
    assert np.array_equal(a0, a1) and not np.allclose(r0, r1) and float(jnp.std(a0)) > 1e-3
    names = inspect.signature(D.act_fn).parameters                # and there is no other way in
    assert list(names) == ["policy", "carry", "obs", "first", "key", "deterministic", "age"]

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""A planner of your own on a task with a hidden state: try random plans in the twin, from samples of the estimated state.

    python examples/own_planner.py             # on the tank, beside the rule and the built-in planner

In every step: update the estimate with the new readings, draw some states from it, roll every candidate out from all of them, apply the first action
of the best one. The plant is only read through its instruments.
"""
import argparse

import jax
import jax.numpy as jnp

import physical_gym as pg
from physical_gym.mbrl import make_pair
from physical_gym.mbrl.planners import twin_start


def random_shooting(env, horizon=20, candidates=64, particles=8, hold=5):
    """-> Policy. A candidate is `horizon` actions in [-1, 1], each held for `hold` steps."""
    pair = make_pair(env)
    twin = pair.twin
    est, start, params = twin_start(pair)

    def total(plan, state, p, key):
        """Return of one plan from one sampled state, up to the end of the episode."""
        def step(carry, x):
            state, alive = carry
            u, k = x
            state, _, reward, done, _ = twin.step(state, u, k, p)
            return (state, alive & ~done), jnp.where(alive, reward, 0.0)
        actions = jnp.repeat(plan, hold, axis=0)
        return jax.lax.scan(step, (state, jnp.bool_(True)), (actions, jax.random.split(key, len(actions))))[1].sum()

    def act(memory, obs, first, key):
        belief, t, last = memory
        k_est, k_draw, k_plans, k_noise = jax.random.split(key, 4)
        t = jnp.where(first, 0, t)
        new, _ = est.start(k_est, obs)
        old, _ = est.advance(belief, twin.decode(last), obs, t, k_est)          # t: control steps since the start of the episode
        belief = jax.tree.map(lambda a, b: jnp.where(first, a, b), new, old)
        states, ps = jax.vmap(lambda s: start(s, params))(est.ensemble(belief, k_draw, particles))
        plans = jax.random.uniform(k_plans, (candidates, horizon, twin.act_dim), minval=-1.0, maxval=1.0)
        noise = jax.random.split(k_noise, particles)                            # the same for every candidate
        score = jax.vmap(lambda plan: jax.vmap(total, (None, 0, 0, 0))(plan, states, ps, noise).mean())(plans)
        u = plans[jnp.argmax(score), 0]
        return twin.decode(u), (belief, t + 1, u)

    def init(n):
        key = jax.random.PRNGKey(0)
        shapes = jax.eval_shape(lambda: est.start(key, twin.reset(key, params)[1])[0])
        belief = jax.tree.map(lambda x: jnp.zeros((n, *x.shape), x.dtype), shapes)
        return belief, jnp.zeros(n, jnp.int32), jnp.zeros((n, twin.act_dim))

    return pg.Policy(lambda theta, memory, obs, first, key: jax.vmap(act)(memory, obs, first, jax.random.split(key, first.shape[0])), init)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="toy-tank-v1")
    ap.add_argument("--episodes", type=int, default=64)
    args = ap.parse_args()
    icem, _ = pg.learn(args.env, "cem")
    print(pg.table(pg.compare(args.env, {"random shooting": random_shooting(args.env), "iCEM": icem}, steps=0, seeds=1, episodes=args.episodes)))

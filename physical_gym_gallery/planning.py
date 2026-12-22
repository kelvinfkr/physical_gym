"""Planning with a twin: a particle filter for the hidden state, and a cross-entropy search over
action sequences rolled out inside the twin. It needs only the environment interface: `reset`, `step`,
`log_likelihood` and an action space made of bounded boxes and discrete choices.

The policy sees nothing but observations. Every simulated step is a step of the twin, not of the plant.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .core import spaces as S
from .core.env import Env, tree_where
from .core.rollout import Policy


def _decoder(space: S.Space):
    """(d, fn): fn maps u in [0, 1]^d to an action of `space`."""
    if isinstance(space, S.Dict):
        parts = {k: _decoder(v) for k, v in space.spaces.items()}

        def fn(u):
            out, i = {}, 0
            for k, (d, f) in parts.items():
                out[k], i = f(u[i:i + d]), i + d
            return out
        return sum(d for d, _ in parts.values()), fn
    if isinstance(space, S.Discrete):
        return 1, lambda u: (space.start + jnp.minimum((u[0] * space.n).astype(jnp.int32), space.n - 1)).astype(space.dtype)
    if isinstance(space, S.Box):
        low, high = jnp.broadcast_to(space.low, space.shape), jnp.broadcast_to(space.high, space.shape)
        d = 1
        for n in space.shape:
            d *= n
        return d, lambda u: (low + u.reshape(space.shape) * (high - low)).astype(space.dtype)
    raise TypeError(f"twin_mpc supports Dict, Box and Discrete action spaces, not {type(space).__name__}")


def _resample(key, weights, particles):
    """Systematic resampling; equal weights return every particle exactly once."""
    n = weights.shape[0]
    points = (jnp.arange(n) + jax.random.uniform(key)) / n
    idx = jnp.clip(jnp.searchsorted(jnp.cumsum(weights), points), 0, n - 1)
    return jax.tree.map(lambda x: x[idx], particles)


def twin_mpc(twin: Env, params=None, *, horizon: int = 15, particles: int = 256, scenarios: int = 8,
             candidates: int = 64, elites: int = 8, iterations: int = 3, init_std: float = 0.3) -> Policy:
    """Receding-horizon control with a twin.

    Every control step: move `particles` twin states forward under the last action, weight them by
    `twin.log_likelihood(obs, state)`, resample, then run `iterations` rounds of the cross-entropy
    method over `candidates` action sequences, each scored by its mean return over `scenarios`
    particles for `horizon` steps. The first action of the best sequence is applied.
    """
    if twin.log_likelihood is None:
        raise ValueError(f"{twin.name} has no log_likelihood(obs, state, params); twin_mpc needs it to filter")
    params = twin.default_params() if params is None else params
    dim, decode = _decoder(twin.action_space(params))
    v_step = jax.vmap(twin.step, in_axes=(0, None, 0, None))

    def sequence_return(us, states, key):
        def body(carry, inp):
            st, alive = carry
            u, k = inp
            st, _, r, done, _ = v_step(st, decode(u), jax.random.split(k, scenarios), params)
            return (st, alive & ~done), r * alive
        _, r = jax.lax.scan(body, (states, jnp.ones(scenarios, bool)), (us, jax.random.split(key, horizon)))
        return r.sum(0).mean()

    def plan(states, mean, key):
        def round_(carry, k):
            mean, std, best, best_j = carry
            k_u, k_env = jax.random.split(k)
            u = jnp.clip(mean + std * jax.random.normal(k_u, (candidates, horizon, dim)), 0.0, 1.0)
            u = u.at[0].set(best)
            j = jax.vmap(sequence_return, in_axes=(0, None, None))(u, states, k_env)
            j = jnp.where(jnp.isfinite(j), j, -jnp.inf)
            top = u[jax.lax.top_k(j, elites)[1]]
            i = jnp.argmax(j)
            return (top.mean(0), jnp.maximum(top.std(0), 0.02), u[i], j[i]), None
        std = jnp.full((horizon, dim), init_std)
        (_, _, best, _), _ = jax.lax.scan(round_, (mean, std, mean, -jnp.inf), jax.random.split(key, iterations))
        return best

    def fresh(key):
        states, _ = jax.vmap(twin.reset, in_axes=(0, None))(jax.random.split(key, particles), params)
        return states

    def one(carry, obs, first, key):
        k_new, k_move, k_res, k_pick, k_plan = jax.random.split(key, 5)
        states, plan_u = carry
        moved = v_step(states, decode(plan_u[0]), jax.random.split(k_move, particles), params)[0]
        states = tree_where(first, fresh(k_new), moved)
        logw = jax.vmap(twin.log_likelihood, in_axes=(None, 0, None))(obs, states, params)
        logw = jnp.where(jnp.isnan(logw), -jnp.inf, logw)
        w = jnp.where(jnp.any(jnp.isfinite(logw)), jax.nn.softmax(logw), 1.0 / particles)
        states = _resample(k_res, w, states)
        shifted = jnp.where(first, 0.5, jnp.concatenate([plan_u[1:], plan_u[-1:]]))
        pick = jax.random.choice(k_pick, particles, (scenarios,), replace=False)
        best = plan(jax.tree.map(lambda x: x[pick], states), shifted, k_plan)
        return decode(best[0]), (states, best)

    def apply(policy_params, carry, obs, done, key):
        return jax.vmap(one)(carry, obs, done, jax.random.split(key, done.shape[0]))

    def init_carry(n):
        shapes = jax.eval_shape(fresh, jax.random.PRNGKey(0))
        states = jax.tree.map(lambda x: jnp.zeros((n, *x.shape), x.dtype), shapes)
        return states, jnp.full((n, horizon, dim), 0.5)

    return Policy(apply, init_carry)

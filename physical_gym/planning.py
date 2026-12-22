# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Planning with a twin.

`twin_mpc`      hidden state: a particle filter, then a cross-entropy search over action sequences rolled out
                inside the twin. It needs only the environment interface: `reset`, `step`, `log_likelihood` and
                an action space made of bounded boxes and discrete choices.
`shooting_mpc`  fully observed tasks: CEM, iCEM or MPPI (`mbrl/planners.py`) from the state the observation gives.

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


def twin_mpc(twin: Env, params=None, *, horizon: int = 15, particles: int = 1024, scenarios: int = 8,
             candidates: int = 128, elites: int = 12, iterations: int = 5, init_std: float = 0.3) -> Policy:
    """Receding-horizon control with a twin.

    Every control step: move `particles` twin states forward under the last action, weight them by
    `twin.log_likelihood(obs, state)`, resample, then run `iterations` rounds of the cross-entropy
    method over `candidates` action sequences, each scored by its mean return over `scenarios`
    particles for `horizon` steps. The first action of the best sequence is applied.

    With `params=None` every particle also carries its own parameters, drawn from `twin.sample_params`, so the readings
    of an episode tell the filter which parameters fit it. Give `params` to plan with one fixed set instead.

    The default search was chosen on twin episodes of the toy tank, where more candidates, iterations, scenarios or a longer
    horizon no longer change the return by more than its error (`scripts/tune_twin_mpc.py`).
    """
    twin = getattr(twin, "core", twin)
    if twin.log_likelihood is None:
        raise ValueError(f"{twin.name} has no log_likelihood(obs, state, params); twin_mpc needs it to filter")
    draw = twin.sample_params if params is None else lambda key: params
    dim, decode = _decoder(twin.action_space(twin.default_params() if params is None else params))
    v_step = jax.vmap(twin.step, in_axes=(0, None, 0, 0))

    def sequence_return(us, twins, key):
        states, ps = twins

        def body(carry, inp):
            st, alive = carry
            u, k = inp
            st, _, r, done, _ = v_step(st, decode(u), jax.random.split(k, scenarios), ps)
            return (st, alive & ~done), r * alive
        _, r = jax.lax.scan(body, (states, jnp.ones(scenarios, bool)), (us, jax.random.split(key, horizon)))
        return r.sum(0).mean()

    def plan(twins, mean, key):
        def round_(carry, k):
            mean, std, best, _ = carry
            k_u, k_env = jax.random.split(k)
            u = jnp.clip(mean + std * jax.random.normal(k_u, (candidates, horizon, dim)), 0.0, 1.0)
            u = u.at[0].set(best)
            j = jax.vmap(sequence_return, in_axes=(0, None, None))(u, twins, k_env)
            j = jnp.where(jnp.isfinite(j), j, -jnp.inf)
            top = u[jax.lax.top_k(j, elites)[1]]
            i = jnp.argmax(j)
            return (top.mean(0), jnp.maximum(top.std(0), 0.02), u[i], j[i]), None
        std = jnp.full((horizon, dim), init_std)
        (_, _, best, _), _ = jax.lax.scan(round_, (mean, std, mean, -jnp.inf), jax.random.split(key, iterations))
        return best

    def fresh(key):
        k_draw, k_reset = jax.random.split(key)
        ps = jax.vmap(draw)(jax.random.split(k_draw, particles))
        return jax.vmap(twin.reset)(jax.random.split(k_reset, particles), ps)[0], ps

    def one(carry, obs, first, key):
        k_new, k_move, k_res, k_pick, k_plan = jax.random.split(key, 5)
        (states, ps), plan_u = carry
        moved = v_step(states, decode(plan_u[0]), jax.random.split(k_move, particles), ps)[0]
        states, ps = twins = tree_where(first, fresh(k_new), (moved, ps))
        logw = jax.vmap(twin.log_likelihood, in_axes=(None, 0, 0))(obs, states, ps)
        logw = jnp.where(jnp.isnan(logw), -jnp.inf, logw)
        w = jnp.where(jnp.any(jnp.isfinite(logw)), jax.nn.softmax(logw), 1.0 / particles)
        twins = _resample(k_res, w, twins)
        shifted = jnp.where(first, 0.5, jnp.concatenate([plan_u[1:], plan_u[-1:]]))
        pick = jax.random.choice(k_pick, particles, (scenarios,), replace=False)
        best = plan(jax.tree.map(lambda x: x[pick], twins), shifted, k_plan)
        return decode(best[0]), (twins, best)

    def apply(policy_params, carry, obs, done, key):
        return jax.vmap(one)(carry, obs, done, jax.random.split(key, done.shape[0]))

    def init_carry(n):
        shapes = jax.eval_shape(fresh, jax.random.PRNGKey(0))
        twins = jax.tree.map(lambda x: jnp.zeros((n, *x.shape), x.dtype), shapes)
        return twins, jnp.full((n, horizon, dim), 0.5)

    return Policy(apply, init_carry)


def shooting_mpc(twin, config=None, params=None) -> Policy:
    """Receding-horizon control of a fully observed task with a sampling planner.

    twin    the model to plan in (from `make(name, role="twin")`); it must offer `state_from_obs`
    config  `mbrl.planners.CEMConfig(...)` (default), `ICEMConfig(...)` or `MPPIConfig(...)`
    """
    from .mbrl.planners import CEMConfig, make_mpc, make_planner, twin_objective
    from .mbrl.plant import ContinuousAction

    twin = getattr(twin, "core", twin)
    if not hasattr(twin, "state_from_obs"):
        raise ValueError(f"{twin.name} has no state_from_obs; use twin_mpc, which filters the hidden state")
    params = twin.default_params() if params is None else params
    model = ContinuousAction(twin)
    if not model.act_dim:
        raise ValueError(f"{twin.name} has no continuous action")
    mpc = make_mpc(make_planner(config or CEMConfig(), twin_objective(model), model.act_dim))

    def apply(theta, plans, obs, first, key):
        states = jax.vmap(lambda o: twin.state_from_obs(o, params))(obs)
        u, plans, _ = mpc.act(params, states, plans, first, key)
        return jax.vmap(model.decode)(u), plans

    return Policy(apply, mpc.init)

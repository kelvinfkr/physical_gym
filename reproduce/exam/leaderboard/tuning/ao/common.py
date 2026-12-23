# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Roll out one thousand frames for each mirror in a search."""
import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core.rollout import as_policy
from physical_gym.leaderboard.protocol import PROTOCOL, instance_keys

SETTLE = 50


def tune_keys(n=128):
    return instance_keys(PROTOCOL["tune_seed"], n)


def find_state(s):
    """The telescope's own state inside any stack of wrappers. Scoring and oracles only."""
    from physical_gym.envs.adaptive_optics import AOState
    from physical_gym.mbrl.plant import Sealed, _open
    if isinstance(s, AOState):
        return s
    for x in (_open(s) if isinstance(s, Sealed) else s if isinstance(s, tuple) else ()):
        r = find_state(x)
        if r is not None:
            return r
    return None


def reset_batch(plant, keys):
    """States, observations and step keys of the episodes ``keys``, as in ``run_episodes``."""
    ks = jax.vmap(jax.random.split)(keys)
    s, o = jax.vmap(plant.reset)(ks[:, 0])
    return s, o, ks[:, 1]


def rollout(plant, policy, keys, pp=None, noise_seed=0, T=1000, many=False):
    n = keys.shape[0]
    root = jax.random.fold_in(jax.random.PRNGKey(PROTOCOL["policy_noise_seed"]), noise_seed)
    policy = as_policy(policy)

    def go(pp, keys):
        s, o, ks = reset_batch(plant, keys)
        carry = policy.init_carry(n)

        def body(c, t):
            s, o, carry, acc = c
            a, carry = policy.apply(pp, carry, o, jnp.full(n, t == 0), jax.random.fold_in(root, t))
            s, o, r, d, info = jax.vmap(plant.scored_step)(s, a, jax.vmap(lambda k: jax.random.fold_in(k, t))(ks))
            x = find_state(s)
            var, sr, late = x.var_um2, info["metrics"]["strehl"], t >= SETTLE
            new = dict(ret=r, var=var, var_late=var * late, strehl=sr, strehl_late=sr * late, stroke_frame=info["violations"]["stroke"],
                       sensor_frame=info["violations"]["sensor_range"], saturated=(jnp.abs(x.cmd) >= 0.9999).mean(-1), clipped=(jnp.abs(a) >= 0.9999).mean(-1))
            acc = {k: acc[k] + new[k] for k in acc}
            return (s, o, carry, acc), None
        zero = {k: jnp.zeros(n) for k in ("ret", "var", "var_late", "strehl", "strehl_late", "stroke_frame", "sensor_frame", "saturated", "clipped")}
        (_, _, _, acc), ser = jax.lax.scan(body, (s, o, carry, zero), jnp.arange(T))
        return acc, ser
    if many:                                                                              # non-finite returns are kept: the caller counts them
        acc, _ = jax.device_get(jax.jit(lambda pps, keys: jax.lax.map(lambda q: go(q, keys), pps))(pp, keys))
        return [_numbers(jax.tree.map(lambda x: x[i], acc), T) for i in range(len(acc["ret"]))]
    acc, ser = jax.device_get(jax.jit(go)(pp, keys))
    if not np.isfinite(acc["ret"]).all():
        raise FloatingPointError("non-finite return")
    out = _numbers(acc, T)
    return out


def _numbers(acc, T):
    return dict(ret=acc["ret"], var=acc["var"] / T, var_late=acc["var_late"] / (T - SETTLE), strehl=acc["strehl"] / T, strehl_late=acc["strehl_late"] / (T - SETTLE),
                **{k: acc[k] / T for k in ("stroke_frame", "sensor_frame", "saturated", "clipped")})

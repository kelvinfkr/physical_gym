# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""How a neural network sees and commands the booster: `learner_view` and `learner_action`, used by `pg.learn`.

The environment itself returns readings and takes commands in physical units; scores do not depend on this file.
"""
import jax.numpy as jnp

from . import jax_core as jc
from .estimator import sounding_wind

IGNITION_HEIGHT = 3000.0      # m; the learner picks 0 to 2 times this height


def _scales(x, scales):
    return jnp.concatenate([jnp.tanh(jnp.atleast_1d(x) / s) for s in scales], -1)


def learner_view(obs) -> jnp.ndarray:
    """Observation dictionary of ONE environment as a vector.

    The position runs from 40 km to less than a metre: divided by its standard deviation, about 10 km, the last 100 m would be invisible to
    a network.  Lengths and speeds are therefore given as tanh(x / s) for several scales s, plus the position extrapolated to touchdown and the
    deceleration needed to stop, v^2 / 2h."""
    o = obs
    p, v, h = o["nav_pos"], o["nav_vel"], o["height"]
    rot = jc.quat_to_mat(o["attitude"])
    zb = rot[:, 2]
    sink = jnp.maximum(-v[2], 0.5)
    tgo = jnp.clip(jnp.maximum(h, 0.0) / sink, 0.0, 100.0)
    wind = sounding_wind(o["sounding"], jnp.maximum(p[2], 0.0))
    speed = jnp.sqrt(jnp.sum(v ** 2)) + 1e-3
    parts = [
        _scales(p[:2], (5.0, 50.0, 500.0, 5000.0)), _scales(h, (3.0, 30.0, 300.0, 3000.0, 30000.0)),
        _scales(v[:2], (1.0, 10.0, 100.0)), _scales(v[2], (3.0, 30.0, 300.0)),
        _scales(p[:2] + v[:2] * tgo, (10.0, 100.0, 1000.0)), _scales(tgo, (2.0, 10.0, 50.0)),
        _scales(v[2] ** 2 / (2.0 * jnp.maximum(h, 1.0)), (5.0, 20.0)),
        _scales(zb[:2], (0.03, 0.3)), _scales(zb[:2] + v[:2] / speed, (0.03, 0.3)), rot[:2, 0], rot[:2, 1],
        _scales(o["body_rate"], (0.03, 0.3)), _scales(rot @ o["specific_force"], (2.0, 20.0)),
        _scales(o["attitude_cmd"][:2] - zb[:2], (0.03,)), _scales(wind, (10.0, 40.0)),
        o["chamber_pressure"][None], o["fin_angle"] * 3.0, o["gimbal_angle"] * 10.0, o["propellant_book"][None] / 5.0 - 1.5,
        o["engine"][None], jnp.tanh(o["burn_time"] / 10.0)[None], o["legs"][None], o["radar_valid"][None],
    ]
    if "belief_mean" in o:
        m, d = o["belief_mean"], o["belief_std"]
        parts += [m[:1] / 5.0 - 1.5, m[1:4] * jnp.array([5.0, 5.0, 50.0]), _scales(m[4:6] - wind, (3.0, 15.0)), _scales(m[6:10], (0.1, 1.0)),
                  d[:1], d[1:4] * jnp.array([10.0, 10.0, 100.0]), d[4:6] / 3.0]
    return jnp.concatenate([jnp.atleast_1d(x).astype(jnp.float32) for x in parts], -1)


def learner_action(u, obs, smooth=False):
    """The learner's action in [-1, 1]^4 as the environment's, also scaled to [-1, 1].

    The fourth component picks the ignition height, IGNITION_HEIGHT * (1 + u).  A yes/no request at every step, with independent
    exploration noise, would light the engine within a few steps of the arming altitude.  Not used by corrections of a rule.
    smooth: for the twin with `smooth=True`. It lights the engine where the request crosses zero between two decisions, so the request keeps its
    size and with it the derivative by the ignition height."""
    u = jnp.clip(jnp.asarray(u, jnp.float32), -1.0, 1.0)
    above = obs["height"] - IGNITION_HEIGHT * (1.0 + u[3])
    return u.at[3].set(jnp.clip(-above / IGNITION_HEIGHT, -1.0, 1.0) if smooth else jnp.where(obs["height"] < IGNITION_HEIGHT * (1.0 + u[3]), 1.0, -1.0))

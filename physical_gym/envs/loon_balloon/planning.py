# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""States from which the sampling planners of the package ("cem", "mppi") search in the twin.

The twin carries its wind as a sum of a few hundred waves, and such a field cannot be conditioned on what the flight computer has learned. The wind
of a planning state is a box around the balloon instead: the reconstructed column with its horizontal gradient plus a random error scaled by the
uncertainty. Unlike the twin, `policies.wind_samples` omits drift with the background wind. Vertical dynamics, reward and limits are the environment's
own `step`. The instruments cannot be simulated from a box: a controller that is corrected by a plan is held at its present action
inside it (`base_in_plan="held"`)."""

import jax
import jax.numpy as jnp

from .env import State
from .estimator import START_H, STEP_H
from .policies import wind_samples
from .windgen import WindBox


def draws(belief, key, n):
    """`n` states of the twin drawn from the belief of the flight computer: members of its filter, each with its own wind."""
    k1, k2 = jax.random.split(key)
    i = jnp.resize(jax.random.permutation(k1, belief.slow.shape[0]), (n,))
    wind = wind_samples(dict(column_wind=belief.wind, column_gradient=belief.grad, column_uncertainty=belief.unc), k2, n)
    site, t = belief.site, belief.n - 1
    position, now = belief.last[0], START_H + STEP_H * t

    def one(j, w):
        b, s = jax.tree.map(lambda x: x[j], belief.b), belief.slow[j]
        station = jnp.stack([site.lat0, site.lon0])
        return State(
            b, s[:4], s[4], site.tprof, station, site.day, WindBox(w, position, now), None, jnp.zeros(2), jnp.zeros(()), b.lnp, t, position
        )

    return jax.vmap(one)(i, wind)

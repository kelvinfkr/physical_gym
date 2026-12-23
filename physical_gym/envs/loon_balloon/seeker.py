# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""StationSeeker (Bellemare et al. 2020, doi:10.1038/s41586-020-2939-8; published parameters as in BLE
agents/station_seeker_agent.py, Apache-2.0).  Scores every pressure level of the wind column above and below the balloon
and steers to the best one."""

from typing import NamedTuple

import jax.numpy as jnp


class SeekerParams(NamedTuple):
    """The published parameters; policies.RULE has the tuned ones."""

    half_radius: float = 35.0  # km
    k1: float = 0.07  # magnitude weight
    close_w: float = 0.6
    far_w: float = 0.45
    close_km: float = 250.0
    far_km: float = 500.0
    g_unknown: float = 0.5
    k2: float = 0.05
    k3: float = 0.001
    eps: float = 0.01


LEVELS = jnp.arange(5000.0, 14001.0, 50.0)  # Pa; BLE uses the same 50 Pa spacing


def best_level(q, x, y, p, u, v, unc):
    """u, v, unc on LEVELS; unc in [0, 1] (posterior / prior variance).  Returns the pressure [Pa] with the highest score."""
    d = jnp.hypot(x, y) + 1e-6
    spd = jnp.hypot(u, v) + 1e-6
    bearing = jnp.arccos(jnp.clip(-(u * x + v * y) / (d * spd), -1.0, 1.0))  # angle between wind and direction to station
    ramp = jnp.clip((d - q.close_km) / (q.far_km - q.close_km), 0.0, 1.0)
    wb = q.close_w + ramp * (q.far_w - q.close_w)
    al = jnp.exp(-d / q.half_radius)
    wind = (1 - al) * jnp.exp(-wb * bearing) + al * jnp.exp(-q.k1 * spd)
    dist = jnp.abs(LEVELS - p) / 50.0
    score = (1.0 - unc + q.eps) * wind + unc * q.g_unknown + q.k2 * jnp.exp(-q.k3 * dist)
    return LEVELS[jnp.argmax(score)]

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Solar elevation (series of the NOAA solar calculator, as in the Balloon Learning Environment), vectorised for JAX."""

import jax.numpy as jnp


def elevation(lat_deg, lon_deg, unix_s):
    """unix_s: seconds since 1970-01-01 as (days, seconds of day) split to keep float32 accuracy."""
    day, sod = unix_s
    jc = (day - 10957.5 + sod / 86400.0) / 36525.0  # 2000-01-01T12Z is day 10957.5
    r = jnp.radians
    l0 = r(280.46646 + jc * 36000.76983 % 360.0)
    m = r(357.52911 + jc * 35999.05029 % 360.0)
    ecc = 0.016708634 - jc * 0.000042037
    eps = r(23.43929111 - 0.0130041667 * jc + 0.00256 * jnp.cos(r(125.04 - 1934.136 * jc)))
    y = jnp.tan(eps / 2) ** 2
    eot = 4 * jnp.degrees(
        y * jnp.sin(2 * l0)
        - 2 * ecc * jnp.sin(m)
        + 4 * ecc * y * jnp.sin(m) * jnp.cos(2 * l0)
        - 0.5 * y * y * jnp.sin(4 * l0)
        - 1.25 * ecc**2 * jnp.sin(2 * m)
    )
    ha = r((sod / 60.0 + eot + 4 * lon_deg) / 4.0 - 180.0)
    c = r(jnp.sin(m) * (1.914602 - 0.004817 * jc) + jnp.sin(2 * m) * 0.019993 + jnp.sin(3 * m) * 0.000289)
    lam = l0 + c - r(0.00569 + 0.00478 * jnp.sin(r(125.04 - 1934.136 * jc)))
    dec = jnp.arcsin(jnp.sin(eps) * jnp.sin(lam))
    la = r(lat_deg)
    s = jnp.sin(la) * jnp.sin(dec) + jnp.cos(la) * jnp.cos(dec) * jnp.cos(ha)
    return jnp.degrees(jnp.arcsin(jnp.clip(s, -1, 1)))

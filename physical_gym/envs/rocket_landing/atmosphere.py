# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""US Standard Atmosphere 1976 below 86 km (NOAA-S/T 76-1562; NASA-TM-X-74335), plus air properties."""
from __future__ import annotations

import math

from .params import G0, R_EARTH

R_AIR = 287.053        # J/(kg K): 8314.32 / 28.9644
GAMMA = 1.4
_HB = (0.0, 11000.0, 20000.0, 32000.0, 47000.0, 51000.0, 71000.0, 84852.0)   # geopotential m
_LB = (-0.0065, 0.0, 0.001, 0.0028, 0.0, -0.0028, -0.002)                      # K/m
_T0, _P0 = 288.15, 101325.0


def _bases():
    t, p = [_T0], [_P0]
    for i, lapse in enumerate(_LB):
        dh = _HB[i + 1] - _HB[i]
        if lapse == 0.0:
            t.append(t[i])
            p.append(p[i] * math.exp(-G0 * dh / (R_AIR * t[i])))
        else:
            t1 = t[i] + lapse * dh
            t.append(t1)
            p.append(p[i] * (t[i] / t1) ** (G0 / (R_AIR * lapse)))
    return tuple(t), tuple(p)


_TB, _PB = _bases()


def isa(h_geometric: float):
    """Return (temperature K, pressure Pa, density kg/m3, speed of sound m/s) at geometric altitude h (m)."""
    h = max(-2000.0, min(h_geometric, 85999.0))
    hp = R_EARTH * h / (R_EARTH + h)
    i = 0
    while i < 6 and hp >= _HB[i + 1]:
        i += 1
    dh = hp - _HB[i]
    lapse = _LB[i]
    if lapse == 0.0:
        t = _TB[i]
        p = _PB[i] * math.exp(-G0 * dh / (R_AIR * t))
    else:
        t = _TB[i] + lapse * dh
        p = _PB[i] * (_TB[i] / t) ** (G0 / (R_AIR * lapse))
    return t, p, p / (R_AIR * t), math.sqrt(GAMMA * R_AIR * t)


def gravity(h: float) -> float:
    """Inverse-square gravity with altitude."""
    return G0 * (R_EARTH / (R_EARTH + h)) ** 2

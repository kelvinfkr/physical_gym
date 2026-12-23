# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Vehicle and physical constants.

Vehicle numbers: Balloon Learning Environment (Google, Apache-2.0), balloon_learning_environment/env/balloon/
{balloon,acs,thermal,solar}.py, i.e. the simulator behind Bellemare et al. 2020 (doi:10.1038/s41586-020-2939-8).
"""

from typing import NamedTuple

R = 8.3144621  # J/(mol K)
M_AIR = 0.028964922481160  # kg/mol
M_HE = 0.004002602  # kg/mol
G = 9.80665
SIGMA = 5.6704e-8


class Vehicle(NamedTuple):
    """One flight system; the defaults are the published vehicle."""

    v0: float = 1804.0  # m3, envelope volume at zero superpressure
    dv_dp: float = 0.0199  # m3/Pa
    m_env: float = 68.5  # kg
    m_pay: float = 92.5  # kg
    n_he: float = 6830.0  # mol
    cod: float = 0.25  # drag coefficient (free-lift ascent)
    c_film: float = 1500.0  # J/(kg K)
    valve_d: float = 0.04  # m
    valve_cd: float = 0.62
    # calibrated multipliers (1 = published vehicle)
    k_pump: float = 1.0
    k_valve: float = 1.0
    k_solar: float = 1.0
    k_conv: float = 1.0
    dp_max: float = 2380.0  # Pa, burst limit
    batt_wh: float = 3058.56
    load_night: float = 183.7  # W
    load_day: float = 120.4  # W

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Parameters of the returning booster: a synthetic first stage of the size of today's reusable ones.

Tags: [public] value from an open source; [secondary] seen in a secondary source only; [chosen] no source found, or an
assumption.  Magnitudes of the [chosen] engine, mass and size figures follow what is commonly said about a Falcon 9 first stage;
the vehicle is not a model of it.  Sources: docs/envs/rocket_landing/sources.md.  SI units unless stated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

G0 = 9.80665          # standard gravity, m/s2 (exact, CGPM 1901)
R_EARTH = 6356766.0   # effective Earth radius of the US Standard Atmosphere 1976, m


@dataclass(frozen=True)
class Vehicle:
    """Booster: geometry, masses, engine, actuators."""
    # geometry (stations s are measured along the body axis from the engine gimbal plane towards the interstage)
    length: float = 47.7          # first stage with interstage, m [chosen]
    diameter: float = 3.66        # m [secondary]
    s_fin: float = 44.5           # grid-fin hinge station, m [chosen]
    s_rcs: float = 45.5           # cold-gas thruster station, m [chosen]
    s_imu: float = 16.0           # inertial unit station, m [chosen]
    leg_radius: float = 9.0       # foot circle radius (18 m span), m [chosen]
    s_foot: float = -2.6          # foot pad station with legs deployed (below the gimbal plane), m [chosen]
    # dry mass split [chosen]
    m_engine_bay: float = 9000.0  # engines + thrust structure + legs, lumped at s = 1.5 m
    s_engine_bay: float = 1.5
    m_shell: float = 14000.0      # tank walls, uniform over s in [2, 41] m
    s_shell0: float = 2.0
    s_shell1: float = 41.0
    m_top: float = 2600.0         # interstage + grid fins + avionics, lumped at s = 44 m
    s_top: float = 44.0
    # tanks (flat-bottom cylinders; domes, baffles and the LOX transfer tube are not modelled)
    s_rp1_bottom: float = 2.5     # [chosen]
    s_lox_bottom: float = 17.3    # [chosen]
    rho_lox: float = 1141.0       # kg/m3 at the normal boiling point [public, NIST]; subcooling not modelled
    rho_rp1: float = 810.0        # kg/m3 [chosen, typical kerosene]
    of_ratio: float = 2.36        # LOX/RP-1 mass mixture ratio [chosen]
    slosh_zeta: float = 0.05      # slosh damping ratio with ring baffles [chosen]
    # engine (one)
    f_vac: float = 914.0e3        # N [chosen]
    f_sl: float = 845.0e3         # N [chosen]
    isp_vac: float = 311.0        # s [secondary]
    pc_full: float = 9.7e6        # chamber pressure at full thrust, Pa [chosen]
    throttle_min: float = 0.40    # [chosen]
    tau_throttle: float = 0.25    # s [chosen]
    t_ignition: float = 0.8       # start transient before the throttle loop is live, s [chosen]
    gimbal_max: float = math.radians(6.0)     # [chosen]
    gimbal_rate: float = math.radians(20.0)   # rad/s [chosen]
    tau_gimbal: float = 0.06      # s [chosen]
    # grid fins (4 panels at body azimuth 0, 90, 180, 270 deg)
    fin_area: float = 1.8         # panel reference area, m2 [chosen]
    fin_max: float = math.radians(20.0)       # [chosen]
    fin_rate: float = math.radians(60.0)      # rad/s [chosen]
    tau_fin: float = 0.05         # s [chosen]
    # cold nitrogen thrusters
    f_rcs: float = 1500.0         # N per lateral axis [chosen]
    tq_rcs_roll: float = 4000.0   # N m [chosen]

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def area(self) -> float:
        return math.pi * self.radius ** 2

    @property
    def m_dry(self) -> float:
        return self.m_engine_bay + self.m_shell + self.m_top

    @property
    def nozzle_exit_area(self) -> float:
        return (self.f_vac - self.f_sl) / 101325.0

    @property
    def mdot_full(self) -> float:
        return self.f_vac / (self.isp_vac * G0)


@dataclass(frozen=True)
class Platform:
    """Deck and its response to waves."""
    length: float = 91.0          # deck length (x), m [chosen]
    width: float = 52.0           # deck width (y), m [chosen]
    deck_height: float = 5.0      # deck above the mean sea level, m [chosen]
    t_heave: float = 7.0          # heave natural period, s [chosen]
    zeta_heave: float = 0.30      # [chosen]
    t_roll: float = 9.0           # roll natural period, s [chosen]
    zeta_roll: float = 0.12       # [chosen]
    t_pitch: float = 8.0          # [chosen]
    zeta_pitch: float = 0.20      # [chosen]
    n_wave: int = 48              # wave components
    gamma: float = 3.3            # JONSWAP peak enhancement [chosen; the usual mean value]


@dataclass(frozen=True)
class Scenario:
    """Time steps, initial state, scatter of the episodes."""
    dt: float = 0.1               # decision interval, s
    n_sub: int = 5                # RK4 substeps per decision
    t_max: float = 150.0
    # nominal state at the end of the entry burn [chosen]
    h0: float = 40000.0
    speed0: float = 1150.0
    gamma0_deg: float = -72.0     # flight-path angle
    m_prop0: float = 13500.0      # propellant left after the entry burn, kg
    # dispersions (1 sigma) [chosen]
    sd_pos0: float = 200.0
    sd_vel0: float = 6.0
    sd_att0_deg: float = 0.5
    mu_prop: float = -400.0       # truth mean offset of the propellant relative to the flight-computer book value
    sd_prop: float = 900.0
    sd_of: float = 0.03           # relative spread of the LOX share
    mu_ln_ca: float = 0.07        # truth axial-force multiplier, mean of ln
    sd_ln_ca: float = 0.08
    mu_ln_cn: float = -0.06
    sd_ln_cn: float = 0.10
    mu_ln_thrust: float = -0.012
    sd_ln_thrust: float = 0.010
    mu_drho: float = 0.03         # truth relative density deviation from the standard atmosphere at sea level
    sd_drho: float = 0.03
    # sea state and wind ranges
    hs_range: tuple = (0.8, 2.6)
    tp_range: tuple = (6.0, 11.0)
    wind10_range: tuple = (1.5, 7.0)
    jet_range: tuple = (8.0, 35.0)
    # drift of the true mean wind from the balloon sounding (1 sigma) [chosen]
    sd_w10: float = 1.0
    sd_jet: float = 4.0
    sd_wdir: float = 0.15


@dataclass(frozen=True)
class Sensors:
    """Instrument noise (1 sigma) [chosen, typical magnitudes]."""
    acc: float = 0.03             # accelerometer, m/s2 (0.1 s average)
    gyro: float = 2.0e-4          # rad/s
    att_deg: float = 0.05         # inertial attitude after alignment, deg per axis
    gps_pos: float = 1.2          # white part, m
    gps_vel: float = 0.08         # m/s
    gps_bias: float = 1.5         # slowly varying position bias (Gauss-Markov), m
    gps_bias_tau: float = 120.0   # s
    radar_floor: float = 0.25     # m
    radar_rel: float = 0.004      # of range
    radar_max: float = 2500.0     # m
    pc_rel: float = 0.004         # chamber pressure, relative
    fin_deg: float = 0.1
    gimbal_deg: float = 0.05


@dataclass(frozen=True)
class Params:
    """All of the above."""
    veh: Vehicle = field(default_factory=Vehicle)
    plat: Platform = field(default_factory=Platform)
    scn: Scenario = field(default_factory=Scenario)
    sen: Sensors = field(default_factory=Sensors)


def default_params() -> Params:
    """The released parameter set."""
    return Params()

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Tokamak environment: position, shape and current of the plasma, controlled at 10 kHz.

The control system sets the voltage of 18 coil power supplies (OH, E1-8, F1-8, G) every 0.1 ms. Physics: core.step (free-boundary
evolutive equilibrium, conductor circuits, plasma circuit). Exogenous, time-correlated disturbances: the current-profile parameters
beta0 (pressure fraction, sets beta_p) and alpha_n (peaking, sets l_i) drift as AR(1) processes. Vessel resistance, profile exponent
alpha_m and plasma resistance are drawn per episode and hidden. Observation ("sensors"): 38 tangential B_p probes, 38 flux loops, 18
coil currents and the Rogowski plasma current, one control period late, with noise.

"plant" is the machine a policy is scored on, "twin" the mechanistic model it may plan with. Both have the same spaces, rewards, costs
and episode length and differ by the entries of MISMATCH.
"""
from __future__ import annotations

import functools
import pathlib
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...core import spaces as S
from ...core.env import Env
from ...core.fast import interp
from . import core, solver as fast
from .design import DEFAULT_PROFILE, DEFAULT_TARGET, LSN_TARGET, design, lsn_points, miller
from .machine import Machine, build

DATA = pathlib.Path(__file__).resolve().parent / "data"
DT = 1e-4                                       # s, control period and time step


@functools.lru_cache(maxsize=4)
def reference(nr=33, nz=65, dt=DT, config="limited"):
    """Design equilibrium and machine matrices (numpy), cached per process. config "limited": the up-down symmetric limiter plasma;
    "lsn": lower single null (diverted). For the grid 33x65 the equilibrium is read from data/reference_*.npz, which holds the
    result of `solve_reference` on a GPU; the matrices are always computed."""
    f = DATA / f"reference_{config}_{nr}x{nz}.npz"
    if not f.exists() or dt != DT:
        return solve_reference(nr, nz, dt, config)
    if config == "lsn":
        pts, xpt = lsn_points(**LSN_TARGET)
    else:
        pts, xpt = miller(**DEFAULT_TARGET), None
    with np.load(f) as z:
        eq = {k: z[k] for k in z.files}
    return dict(mats=build(Machine(grid_nr=nr, grid_nz=nz), dt=dt, gap_points=pts, x_point=xpt), profile=dict(DEFAULT_PROFILE),
                I=eq["I"], w=eq["w"], axis=eq["axis"], Ip=float(eq["Ip"]), Psi=float(eq["Psi"]))


def solve_reference(nr, nz, dt, config):
    """The design equilibrium, solved anew (about a minute)."""
    if config == "lsn":
        return design(Machine(grid_nr=nr, grid_nz=nz), dt=dt, n_iter=150, target=LSN_TARGET, gamma=1e-5)
    return design(Machine(grid_nr=nr, grid_nz=nz), dt=dt, n_iter=150)


ALPHA_NODES = np.linspace(1.0, 3.0, 17)


@functools.lru_cache(maxsize=4)
def initial_equilibria(nr, nz, dt, config):
    """Starting plasma for current profiles other than the design one: (Plasma with a leading axis over ALPHA_NODES).
    The design equilibrium has alpha_m = 2. Starting another profile from its current distribution and flux makes the
    first time step redistribute the current at constant flux, a jump of the plasma current by up to 13 % in 0.1 ms.
    Here the redistribution is done beforehand at constant plasma current: one implicit step with the reference
    voltages, no resistive loss, and the flux chosen (secant iteration) so that Ip stays at its design value."""
    d = reference(nr, nz, dt, config)
    st = core.make_static(d["mats"], jnp.float32)
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    Ip0, Psi0 = float(d["Ip"]), float(d["Psi"])
    v = f32(np.where(np.arange(d["mats"]["nC"]) < d["mats"]["ncoil"], np.asarray(d["mats"]["Rhat"]) * np.asarray(d["I"]), 0.0))

    @jax.jit
    @core.full_precision
    def start(alpha_m):
        prof = core.Profile(f32(d["profile"]["beta0"]), alpha_m, f32(d["profile"]["alpha_n"]), jnp.float32(0.0))
        at = lambda Psi: core.step(st, core.Plasma(I=f32(d["I"]), w=f32(d["w"]), Ip=f32(Ip0), Psi=Psi, axis=f32(d["axis"])), v, prof)[0]

        def body(c, _):
            x0, y0, x1 = c
            y1 = at(x1).Ip / Ip0 - 1.0
            slope = jnp.where(jnp.abs(y1 - y0) > 1e-7, (x1 - x0) / jnp.where(jnp.abs(y1 - y0) > 1e-7, y1 - y0, 1.0), 0.0)
            return (x1, y1, x1 - slope * y1), None
        c, _ = jax.lax.scan(body, (f32(Psi0), at(f32(Psi0)).Ip / Ip0 - 1.0, f32(1.02 * Psi0)), None, length=4)
        return at(c[2])
    out = [jax.device_get(start(jnp.float32(a))) for a in ALPHA_NODES]
    return core.Plasma(*(np.stack(x) for x in zip(*out)))


class TokamakParams(NamedTuple):
    """Disturbances, instruments, reward, and the distribution of the machine instance; `reset` draws one instance per episode."""
    Ip_ref: jax.Array = 250e3            # A
    beta0_sigma: jax.Array = 0.08        # stationary std of the beta0 drift
    beta0_tau: jax.Array = 0.02          # s (energy-confinement time scale)
    alphan_sigma: jax.Array = 0.15       # stationary std of the alpha_n drift
    alphan_tau: jax.Array = 0.10         # s (current-diffusion time scale)
    Rp_mean: jax.Array = 3.0e-6          # ohm, plasma loop resistance (log-normal per episode)
    Rp_logsd: jax.Array = 0.3
    kick_At: jax.Array = 200.0           # initial G-coil current perturbation (uniform +-), ampere-turns
    noise_probe_T: jax.Array = 5e-4
    noise_flux_Wb: jax.Array = 2e-4
    noise_coil_At: jax.Array = 100.0
    noise_ip_A: jax.Array = 500.0
    w_gap_per_cm: jax.Array = 1.0        # reward units per cm of mean |gap error|
    w_ip_per_pct: jax.Array = 0.5        # per % of plasma-current error
    w_overcurrent: jax.Array = 10.0      # per unit of summed relative coil over-current
    loss_per_step: jax.Array = 20.0      # charged for every remaining step after a lost plasma
    z_max_m: jax.Array = 0.15
    horizon: jax.Array = 2000            # steps (0.2 s)
    vessel_common: jax.Array = 1.0         # median factor on the resistance of every vessel band
    vessel_common_logsd: jax.Array = 0.0   # log-normal spread of that factor between episodes
    vessel_outboard: jax.Array = 1.0       # further factor on the outboard-wall bands
    alpha_m_lo: jax.Array = 2.0            # exponent alpha_m of the current profile, uniform in [lo, hi]
    alpha_m_hi: jax.Array = 2.0


# Differences between plant and twin. `fields` are the TokamakParams entries.
_SRC = "our choice, fixed before any controller was compared"
MISMATCH = {
    "vessel_resistance": dict(
        plant="continuous-shell value times a common factor (median 1.25, log-sd 0.10 per episode); outboard wall a further 1.30",
        twin="continuous-shell value times one common factor (prior median 1.0, log-sd 0.30); no parameter for the outboard wall",
        fields=dict(plant=dict(vessel_common=1.25, vessel_common_logsd=0.10, vessel_outboard=1.30),
                    twin=dict(vessel_common=1.0, vessel_common_logsd=0.30, vessel_outboard=1.0)),
        why="ports and bellows raise the toroidal resistance of a real vessel above that of a continuous shell", source=_SRC),
    "profile_exponent_alpha_m": dict(
        plant="uniform in [1.4, 1.8] per episode", twin="fixed at 2.0, outside the plant's range",
        fields=dict(plant=dict(alpha_m_lo=1.4, alpha_m_hi=1.8), twin=dict(alpha_m_lo=2.0, alpha_m_hi=2.0)),
        why="the twin's family of current profiles cannot represent the plant's", source=_SRC),
    "plasma_resistance": dict(
        plant="log-normal, median 3.0 micro-ohm, log-sd 0.3", twin="log-normal prior, median 4.0 micro-ohm, log-sd 0.5",
        fields=dict(plant=dict(Rp_mean=3.0e-6, Rp_logsd=0.3), twin=dict(Rp_mean=4.0e-6, Rp_logsd=0.5)),
        why="the resistance is not measured; the prior is off-centre on purpose", source=_SRC),
    "equilibrium_solver": dict(
        plant="40 relaxed Picard sweeps per step (the setting of the validation comparisons)",
        twin="8 Anderson-accelerated sweeps, closer to the converged solution",
        fields=dict(plant={}, twin={}),
        why="vertical growth rate of the lower-single-null plasma about 4 % lower in the plant (384 against 398 per second in one state); "
            "no difference beyond 1 % for the limited plasma",
        source="numerical"),
    "profile_drift": dict(
        plant="AR(1): beta0 sd 0.08, 20 ms; alpha_n sd 0.15, 100 ms", twin="AR(1): beta0 sd 0.10, 30 ms; alpha_n sd 0.20, 60 ms",
        fields=dict(plant=dict(beta0_sigma=0.08, beta0_tau=0.02, alphan_sigma=0.15, alphan_tau=0.10),
                    twin=dict(beta0_sigma=0.10, beta0_tau=0.03, alphan_sigma=0.20, alphan_tau=0.06)),
        why="the statistics of the drifts are not known to the model builder", source=_SRC),
}
ROLES = ("plant", "twin")
EPISODE_STEPS = {"full": 2000, "short": 500}
# Discount (gamma, alternative), from time scales and not from scores. gamma: effective horizon 1 / (1 - gamma) = one
# episode. Alternative: a quarter of the full episode (50 ms, two and a half e-folds of the vertical instability of the
# limited plasma, 21 ms); for the short episode 20 ms, about one e-fold: shorter would hide a displacement that is growing.
# A lost plasma is charged all remaining steps at once, so losing it early does not pay as long as a step costs less than loss_per_step.
GAMMA = {"full": (0.9995, 0.998), "short": (0.998, 0.995)}      # 0.2 s and 0.05 s


def role_defaults(role: str) -> dict:
    """TokamakParams overrides of a role, collected from MISMATCH."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    out = {}
    for item in MISMATCH.values():
        out.update(item["fields"][role])
    return out


def parse_grid(grid) -> tuple:
    """"33x65" or (33, 65) -> (nr, nz)."""
    nr, nz = (int(x) for x in (grid.lower().split("x") if isinstance(grid, str) else grid))
    return nr, nz


class TokamakState(NamedTuple):
    t: jax.Array
    pl: core.Plasma
    beta0: jax.Array
    alphan: jax.Array
    Rp: jax.Array
    meas: jax.Array          # measurements computed at the end of this step
    meas_lag: jax.Array      # what the control system sees now (one period late)
    gaps: jax.Array
    v_last: jax.Array
    alpha_m: jax.Array       # this episode's profile exponent,
    vessel_scale: jax.Array  # vessel-band factors
    Ainv: jax.Array          # and the matching (M_cc + dt R)^-1


class TokamakEnv(Env):
    differentiable = True    # reverse and forward mode through step(); docs/envs/tokamak.md, "Gradients"
    obs_levels = ("full", "sensors_ideal", "sensors")

    def __init__(self, role: str = "plant", obs_level: str = "sensors", config: str = "limited", grid="33x65", episode: str = "full",
                 dt: float = DT, solver: str | None = None, n_iter: int | None = None):
        """config "limited" or "lsn" (lower single null). grid "33x65": nodes of the (R, Z) solution grid. episode "full" (2000 steps,
        0.2 s) or "short" (500 steps, 0.05 s): sets default_params().horizon.
        solver "picard" (core.step, n_iter relaxed sweeps, 40 by default) or "anderson" (solver.step, n_iter accelerated sweeps, 8 by
        default, implicit derivatives). The plant uses "picard"; the twin uses "anderson" unless told otherwise."""
        if obs_level not in self.obs_levels:
            raise ValueError(f"obs_level must be one of {self.obs_levels} or 'belief', got {obs_level!r}")
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {role!r}")
        if config not in ("limited", "lsn"):
            raise ValueError(f"config must be 'limited' or 'lsn', got {config!r}")
        nr, nz = parse_grid(grid)
        self.role, self.grid, self.episode_steps = role, f"{nr}x{nz}", EPISODE_STEPS[episode]
        self.obs_level = obs_level
        self.gamma, self.gamma_alternative = GAMMA[episode]
        self.dt_s = dt
        self.solver = solver or {"plant": "picard", "twin": "anderson"}[role]
        if role == "plant" and self.solver != "picard":
            raise ValueError("the plant is defined with solver='picard' (see MISMATCH)")
        self.n_iter = n_iter or {"picard": core.N_ITER, "anderson": fast.N_SWEEPS}[self.solver]
        self.name = "tokamak-" + ("lsn-" if config == "lsn" else "") + ("twin-" if role == "twin" else "") + "v2"
        self._equilibrium = {"picard": core.step, "anderson": fast.step}[self.solver]
        self.config = config
        d = reference(nr, nz, dt, config)
        m = d["mats"]
        self.alpha_m = float(d["profile"]["alpha_m"])
        self.z_ref = float(d["axis"][1])
        self.ref = d
        self.mats = m
        f32 = lambda x: jnp.asarray(x, jnp.float32)
        self.st = core.make_static(m, jnp.float32)
        self.fac = core.make_factored(m, jnp.float32)
        nv = m["nC"] - m["ncoil"]
        self.outboard = f32(m["vessel"][:, 0] > np.max(m["vessel"][:, 0]) - 1e-6)
        assert self.outboard.shape == (nv,)
        self.ncoil = m["ncoil"]
        self.nC = m["nC"]
        self.coil_names = list(m["coil_names"])
        self.v_max = f32(m["v_max"])
        self.i_max = f32(m["i_max"])
        self.I_ref = f32(d["I"])
        self.w0 = f32(d["w"])
        self.Psi0 = float(d["Psi"])
        self.axis0 = f32(d["axis"])
        self.prof0 = d["profile"]
        self.Ip0 = float(d["Ip"])
        self.starts = jax.tree.map(f32, initial_equilibria(nr, nz, dt, config))
        self.Bt_p, self.Bt_c = f32(m["Bt_p"]), f32(m["Bt_c"])
        self.FLp, self.FLc = f32(m["FLp"]), f32(m["FLc"])
        self.Gp, self.Gc = f32(m["Gp"]), f32(m["Gc"])
        self.gBR_p, self.gBZ_p = f32(m["gBR_p"]), f32(m["gBZ_p"])
        self.gBR_c, self.gBZ_c = f32(m["gBR_c"]), f32(m["gBZ_c"])
        self.gap_R = f32(m["gap_pts"][:, 0])
        self.n_probe = m["Bt_p"].shape[0]
        self.n_gap = m["gap_pts"].shape[0]
        self.n_meas = 2 * self.n_probe + self.ncoil + 1
        self.iG = self.coil_names.index("G")
        if obs_level == "sensors":
            self.log_likelihood = self.measurement_log_likelihood

    # ------------------------------------------------------------------ params & spaces
    def default_params(self):
        p = TokamakParams(**role_defaults(self.role))._replace(horizon=self.episode_steps)
        return jax.tree.map(lambda x: jnp.asarray(x, jnp.int32 if isinstance(x, int) else jnp.float32), p)

    def sample_params(self, key):
        """One machine instance: default_params() with the per-episode distributions (plasma resistance, vessel factor
        and alpha_m) collapsed onto one draw, so every reset with it is the same machine.
        With default_params() itself, each reset draws a new instance from the same distributions."""
        p = self.default_params()
        k_rp, k_v, k_a = jax.random.split(key, 3)
        p = p._replace(Rp_mean=p.Rp_mean * jnp.exp(p.Rp_logsd * jax.random.normal(k_rp)), Rp_logsd=jnp.float32(0.0))
        am = jax.random.uniform(k_a, minval=p.alpha_m_lo, maxval=p.alpha_m_hi)
        return p._replace(vessel_common=p.vessel_common * jnp.exp(p.vessel_common_logsd * jax.random.normal(k_v)),
                          vessel_common_logsd=jnp.float32(0.0), alpha_m_lo=am, alpha_m_hi=am)

    def conductor_inverse(self, vessel_scale):
        """(M_cc + dt R)^-1 for vessel bands with resistance vessel_scale * nominal, from the nominal inverse:
        (A0 + D)^-1 = (1 + A0^-1 D)^-1 A0^-1, which is well conditioned in single precision."""
        nc = self.ncoil
        D = jnp.zeros(self.nC, jnp.float32).at[nc:].set(self.st.dt * self.st.Rhat[nc:] * (vessel_scale - 1.0))
        return jnp.linalg.solve(jnp.eye(self.nC, dtype=jnp.float32) + self.st.Ainv * D[None, :], self.st.Ainv)

    def with_instance(self, state, vessel_scale, alpha_m):
        """The state with another machine instance (used by planners that set their own estimate)."""
        return state._replace(vessel_scale=vessel_scale, alpha_m=alpha_m, Ainv=self.conductor_inverse(vessel_scale))

    def action_space(self, params):
        return S.Box(-1.0, 1.0, (self.ncoil,), unit="1", names=self.coil_names,
                     description="coil supply voltage as a fraction of its limit", meta={"v_max_V_per_turn": np.asarray(self.v_max).tolist()})

    def observation_space(self, params):
        if self.obs_level == "full":
            return S.Dict({
                "axis": S.Box(-jnp.inf, jnp.inf, (2,), unit="m", names=["R", "Z"]),
                "Ip": S.Box(-jnp.inf, jnp.inf, (), unit="A"),
                "gaps": S.Box(-jnp.inf, jnp.inf, (self.n_gap,), unit="m", description="control point to LCFS, + if the point is inside"),
                "I": S.Box(-jnp.inf, jnp.inf, (self.nC,), unit="At", description="coil and vessel-band currents"),
                "profile": S.Box(-jnp.inf, jnp.inf, (3,), unit="1", names=["beta0", "alpha_n", "R_p_uohm"], meta={"role": "hidden_param"}),
                "time": S.Box(0.0, 1.0, (), unit="1"),
            })
        names = ([f"Bp{k}" for k in range(self.n_probe)] + [f"FL{k}" for k in range(self.n_probe)]
                 + [f"I_{c}" for c in self.coil_names] + ["Ip"])
        return S.Dict({
            "magnetics": S.Box(-jnp.inf, jnp.inf, (self.n_meas,), unit="T|Wb|At|A", names=names,
                               meta={"latency_s": self.dt_s}),
            "v_last": S.Box(-1.0, 1.0, (self.ncoil,), unit="1"),
            "time": S.Box(0.0, 1.0, (), unit="1"),
        })

    # ------------------------------------------------------------------ physics helpers
    def _measure(self, pl):
        J = pl.Ip * pl.w
        Bt = self.Bt_p @ J + self.Bt_c @ pl.I
        FL = self.FLp @ J + self.FLc @ pl.I
        return jnp.concatenate([Bt, FL, pl.I[: self.ncoil], pl.Ip[None]])

    def _gaps(self, pl, psib):
        J = pl.Ip * pl.w
        psi = self.Gp @ J + self.Gc @ pl.I
        BR = self.gBR_p @ J + self.gBR_c @ pl.I
        BZ = self.gBZ_p @ J + self.gBZ_c @ pl.I
        grad = 2 * jnp.pi * self.gap_R * jnp.sqrt(BR**2 + BZ**2)
        return (psi - psib) / jnp.maximum(grad, 1e-6)

    def noise_sd(self, params):
        return jnp.concatenate([jnp.full(self.n_probe, params.noise_probe_T), jnp.full(self.n_probe, params.noise_flux_Wb),
                                jnp.full(self.ncoil, params.noise_coil_At), params.noise_ip_A[None]])

    def _noise(self, key, params):
        if self.obs_level != "sensors":
            return jnp.zeros(self.n_meas)
        sd = self.noise_sd(params)
        return sd * jax.random.normal(key, (self.n_meas,))

    def _profile(self, s):
        p = self.prof0
        return core.Profile(jnp.clip(p["beta0"] + s.beta0, 0.0, 0.95),
                            s.alpha_m, jnp.clip(p["alpha_n"] + s.alphan, 0.6, 4.0), s.Rp)

    # ------------------------------------------------------------------ API
    @core.full_precision
    def reset(self, key, params):
        k_rp, k_kick, k_o = jax.random.split(key, 3)
        Rp = params.Rp_mean * jnp.exp(params.Rp_logsd * jax.random.normal(k_rp))
        I = self.I_ref.at[self.iG].set(params.kick_At * jax.random.uniform(k_kick, minval=-1.0, maxval=1.0))
        k_v, k_a = jax.random.split(jax.random.fold_in(key, 1))
        f = params.vessel_common * jnp.exp(params.vessel_common_logsd * jax.random.normal(k_v))
        am = jax.random.uniform(k_a, minval=params.alpha_m_lo, maxval=params.alpha_m_hi)
        x = interp(am, jnp.asarray(ALPHA_NODES, jnp.float32), jnp.arange(len(ALPHA_NODES), dtype=jnp.float32))
        i = jnp.clip(x.astype(jnp.int32), 0, len(ALPHA_NODES) - 2)
        pl = jax.tree.map(lambda a: a[i] + (x - i) * (a[i + 1] - a[i]), self.starts)
        pl = pl._replace(I=pl.I.at[self.iG].add(I[self.iG] - self.I_ref[self.iG]))
        meas, z = self._measure(pl), jnp.float32(0.0)
        scale = f * (1.0 + (params.vessel_outboard - 1.0) * self.outboard)
        s = TokamakState(t=jnp.int32(0), pl=pl, beta0=z, alphan=z, Rp=Rp, meas=meas, meas_lag=meas, gaps=jnp.zeros(self.n_gap),
                         v_last=jnp.zeros(self.ncoil), alpha_m=am, vessel_scale=scale, Ainv=self.conductor_inverse(scale))
        return s, self.observe(s, params, k_o)

    @core.full_precision
    def step(self, state, action, key, params):
        k_b, k_a, k_o = jax.random.split(key, 3)
        a = jnp.clip(jnp.asarray(action, jnp.float32), -1.0, 1.0)
        v = jnp.zeros(self.nC).at[: self.ncoil].set(a * self.v_max)
        dt = self.dt_s
        pb = jnp.exp(-dt / params.beta0_tau)
        pa = jnp.exp(-dt / params.alphan_tau)
        beta0 = pb * state.beta0 + params.beta0_sigma * jnp.sqrt(1 - pb**2) * jax.random.normal(k_b)
        alphan = pa * state.alphan + params.alphan_sigma * jnp.sqrt(1 - pa**2) * jax.random.normal(k_a)
        s1 = state._replace(beta0=beta0, alphan=alphan)
        pl, info = self._equilibrium(self.st, state.pl, v, self._profile(s1), n_iter=self.n_iter, fac=self.fac, Ainv=state.Ainv)
        gaps = self._gaps(pl, info["psib"])
        t = state.t + 1
        finite = jnp.isfinite(pl.Ip) & jnp.all(jnp.isfinite(pl.w)) & jnp.all(jnp.isfinite(gaps))
        lost = (~finite | ~info["axis_ok"] | (jnp.abs(pl.axis[1] - self.z_ref) > params.z_max_m)
                | (pl.axis[0] < 0.70) | (pl.axis[0] > 1.05)
                | (pl.Ip < 0.5 * params.Ip_ref) | (pl.Ip > 1.5 * params.Ip_ref) | (info["residual"] > 0.05))
        gaps = jnp.where(finite, gaps, 0.0)
        pl = jax.tree.map(lambda new, old: jnp.where(finite, new, old), pl, state.pl)
        over = jnp.sum(jnp.maximum(jnp.abs(pl.I[: self.ncoil]) / self.i_max - 1.0, 0.0))
        remaining = (params.horizon - t).astype(jnp.float32)
        costs = {
            "gap_cm": params.w_gap_per_cm * 100.0 * jnp.mean(jnp.abs(gaps)),
            "ip_pct": params.w_ip_per_pct * 100.0 * jnp.abs(pl.Ip - params.Ip_ref) / params.Ip_ref,
            "overcurrent": params.w_overcurrent * over,
            "lost_plasma": jnp.where(lost, params.loss_per_step * (remaining + 1.0), 0.0),
        }
        for k in ("gap_cm", "ip_pct", "overcurrent"):
            costs[k] = jnp.where(finite, costs[k], 0.0)
        reward = -(costs["gap_cm"] + costs["ip_pct"] + costs["overcurrent"] + costs["lost_plasma"])
        meas = self._measure(pl)
        ns = TokamakState(t=t, pl=pl, beta0=beta0, alphan=alphan, Rp=state.Rp, meas=meas, meas_lag=state.meas,
                          gaps=gaps, v_last=a, alpha_m=state.alpha_m, vessel_scale=state.vessel_scale, Ainv=state.Ainv)
        truncated = (t >= params.horizon) & ~lost
        done = lost | truncated
        info_out = {"costs": costs, "violations": {"plasma_lost": lost, "coil_overcurrent": over > 0.0}, "truncated": truncated, "converged": info["residual"] < 1e-2,
                    "lost": lost, "diverted": info["diverted"], "picard_residual": info["residual"],
                    "Z_axis_m": pl.axis[1], "R_axis_m": pl.axis[0], "Ip_A": pl.Ip,
                    "gap_rms_m": jnp.sqrt(jnp.mean(gaps**2))}
        return ns, self.observe(ns, params, k_o), reward.astype(jnp.float32), done, info_out

    @core.full_precision
    def observe(self, state, params, key):
        tf = state.t.astype(jnp.float32) / params.horizon
        if self.obs_level == "full":
            return {"axis": state.pl.axis, "Ip": state.pl.Ip, "gaps": state.gaps, "I": state.pl.I,
                    "profile": jnp.stack([self.prof0["beta0"] + state.beta0, self.prof0["alpha_n"] + state.alphan, state.Rp * 1e6]),
                    "time": tf}
        return {"magnetics": state.meas_lag + self._noise(key, params), "v_last": state.v_last, "time": tf}

    def privileged(self, state, params):
        return {"axis": state.pl.axis, "Ip": state.pl.Ip, "gaps": state.gaps, "I_vessel": state.pl.I[self.ncoil:],
                "beta0": state.beta0, "alphan": state.alphan, "Rp": state.Rp, "alpha_m": state.alpha_m, "vessel_scale": state.vessel_scale}

    @core.full_precision
    def measurement_log_likelihood(self, obs, state, params):
        """log p(magnetics | state) of the "sensors" record (Gaussian, independent channels)."""
        sd = self.noise_sd(params)
        e = (obs["magnetics"] - state.meas_lag) / sd
        return -0.5 * jnp.sum(e**2) - jnp.sum(jnp.log(sd)) - 0.5 * self.n_meas * jnp.log(2 * jnp.pi)

    fixed_estimator_prior = True

    def estimator(self, params=None):
        """Real-time state reconstruction from the magnetics (estimator.MagneticEstimator), built on the twin."""
        from .estimator import estimator_for
        return estimator_for(self)

    def baselines(self, **kw):
        """{"random", "rule", "rule_over_cap", "lqg", "twin_mpc"} -> Policy, see policies.py."""
        from .policies import baselines as make
        return make(self, **kw)

    def render_spec(self, params):
        m = self.mats
        return {"scenario": self.name, "dt_s": self.dt_s,
                "geometry": {"type": "tokamak_poloidal", "R": np.asarray(m["R"]).tolist(), "Z": np.asarray(m["Z"]).tolist(),
                             "limiter": np.asarray(m["lim"]).tolist(), "vessel": np.asarray(m["vessel"]).tolist(),
                             "coils": [[list(r) for r in c.rects] for c in Machine().coils],
                             "probes": np.asarray(m["probe_pos"]).tolist(), "gap_points": np.asarray(m["gap_pts"]).tolist()},
                "variables": {"Z_axis": {"unit": "m"}, "Ip": {"unit": "A"}, "gaps": {"unit": "m"}},
                "events": [{"type": "lost", "info_key": "lost", "label": "plasma lost (VDE / control loss)"}],
                "series": {"info/costs/gap_cm": {"unit": "cm"}, "info/costs/ip_pct": {"unit": "%"}}}

    def frame(self, state, params):
        return {"axis": state.pl.axis, "Ip": state.pl.Ip[None], "gaps": state.gaps, "J": state.pl.Ip * state.pl.w}


def belief_env(env):
    """The environment with the estimate of its state in the observation."""
    from ...assim import BeliefEnv
    return BeliefEnv(env, env.estimator())


def make_env(role: str = "plant", obs_level: str = "sensors", obs: str | None = None, **options):
    """The machine ("plant") or its mechanistic model ("twin"); options as in TokamakEnv (config "limited" | "lsn", grid "33x65",
    episode "full" | "short", n_iter). obs_level, or obs for short: "sensors" raw magnetics, "sensors_ideal" the same without noise,
    "belief" magnetics plus reconstructed state, "full" true state (for reference runs only)."""
    level = obs or obs_level
    if level == "belief":
        return belief_env(TokamakEnv(role, "sensors", **options))
    return TokamakEnv(role, level, **options)

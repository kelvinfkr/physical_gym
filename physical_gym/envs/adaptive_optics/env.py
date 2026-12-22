# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Closed-loop control of an 8 m telescope's deformable mirror (500 frames per second).

    env = make_env(role="plant")      the telescope: drifting FFT phase screens, gusts, imperfect mirror, latency
    env = make_env(role="twin")       the mechanistic model: plane-wave frozen-flow state space (turb.py), nominal mirror

Both roles have the same observation, action, reward, cost and violation fields; MISMATCH lists what differs and why.
The physics was first written as a double-precision simulator of one telescope, compared with an independent program (docs/envs/adaptive_optics.md)
and then rewritten so that thousands of telescopes fit on one GPU: a shared library of phase screens instead of three private 230 m screens
each, wavefronts in micrometres and single precision, everything per step.

Timing: the policy sees the slopes of frame t and returns a command that acts from frame t + 1 (plus the hidden extra latency).
Tip and tilt belong to another mirror and are removed from every slope and wavefront.
"""
from __future__ import annotations

import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core import spaces as S
from physical_gym.core.env import Env

from . import optsim as O, turb as T
from .control import MT, STROKE, pupil_basis
from .layout import HERE, NS

FS = 500.0                                  # [Hz] fastest CIAO loop rate (GRAVITY Collaboration 2017, sect. 2.3.2)
T_EPISODE = 1000                            # frames (2 s)
LEAK = 0.99                                 # leak of the integrator inside the mirror computer (action = increment)
SENSOR_RANGE = 2.0                          # [px] half of the 2 arcsec unvignetted field of view at 0.5 arcsec / px (ibid., sect. 2.3.1)
KRAD = 2 * np.pi / (O.LAM_K * 1e6)          # rad at 2.2 um per um of wavefront
PAD = 3                                     # extra grid points around the mirror maps, so that they can be shifted
NOMINAL = dict(r0=0.14, L0=22.0, noise=0.03)         # prior centres of the twin; never the truth of an episode

MISMATCH = {
    "atmosphere": dict(plant="drifting periodic FFT phase screens (115 m, 0.1125 m grid, bicubic interpolation), frozen flow",
                       twin="348 plane waves per layer (<= 1.25 cycles/m) that also decorrelate while they drift (Matern-3/2)",
                       source="fixed before the original control experiment"),
    "wind": dict(plant="speed oscillates by 2.4-8 % at 0.1-0.5 Hz (gusts)", twin="constant wind", source="fixed before the original control experiment"),
    "mirror_gain": dict(plant="every electrode's gain is 1 + 0.05 N(0,1), hidden", twin="nominal interaction matrix",
                        source="fixed before the original control experiment"),
    "latency": dict(plant="1 + d frames, d ~ U(0, 1), hidden", twin="exactly 1 frame",
                    source="new here. 1 frame fits the recorded loop best (docs/envs/adaptive_optics/loop_identification.json); a laboratory bench measured about "
                           "1.3 frames and studied slightly over 2 (Nousiainen et al. 2024, arXiv:2401.00242, sect. 7.3-7.4)"),
    "registration": dict(plant="mirror shifted against the sensor by N(0, 0.05) subaperture per axis, cut at 0.15, hidden", twin="aligned",
                         source="new here, size assumed. Shifts up to 0.22 subaperture are simulated, and an accuracy well below 0.1 is the goal, "
                                "in arXiv:2406.15336, table 1 and sect. 5"),
    "calibration_matrix": dict(plant="the true response differs from the calibrated matrix through mirror_gain and registration",
                               twin="recorded matrix of UT1 is exact", source="consequence of the two rows above"),
    "sensor_floor": dict(plant="white read noise only, 0.03-0.09 px", twin="read noise plus a slow error of every subaperture (about 0.06 px, 17 /s)",
                         source="fixed before the original control experiment; fitted on UT1"),
    "parameters": dict(plant="r0 U(0.10, 0.20) m, L0 15-30 m, strengths Dirichlet(5,5,2), speeds 0.5-5 / 5-14 / 18-38 m/s",
                       twin="prior around fixed constants: r0 0.14 m, L0 22 m, strengths 0.42/0.42/0.16, speeds 0.5-6 / 4-14 / 14-38 m/s",
                       source="fixed before the original control experiment; twin prior: chosen centres"),
}


class PlantInstance(NamedTuple):
    """One telescope and its atmosphere (hidden)."""
    r0: Any            # Fried parameter at 500 nm [m]
    screen: Any        # (3,) index of the phase screen of every layer (all from the same outer-scale stratum)
    x0: Any            # (3, 2) start position on the screens [grid points]
    frac: Any          # (3,) share of every layer in r0^(-5/3)
    vx: Any            # (3,) [m/s]
    vy: Any
    gust: Any          # (3, 3) relative size, frequency [Hz], phase
    noise: Any         # read noise [px]
    act_gain: Any      # (60,) true / calibrated electrode gain
    latency: Any       # extra latency [frames], 0..1
    shift: Any         # (2,) mirror-to-sensor shift [subapertures]


class TwinInstance(NamedTuple):
    """One draw from the twin's prior."""
    r0: Any
    L0: Any
    frac: Any
    vx: Any
    vy: Any
    gam: Any           # (3,) decorrelation rate at 1 cycle/m [1/s]
    pw: Any            # its exponent
    noise: Any         # [px]
    slow_sd: Any       # slow error of a subaperture [px]
    slow_rate: Any     # [1/s]


class AOParams(NamedTuple):
    """Parameters of an episode: the telescope, whether every reset draws a new one, and the length in frames."""
    resample: Any      # 1: every reset draws a new instance; 0: every reset uses `instance`
    instance: Any
    horizon: Any = T_EPISODE      # frames


class AOState(NamedTuple):
    """Simulator state: frame number, telescope, turbulence, commands, slopes and image quality."""
    t: Any             # frame number
    instance: Any
    turb: Any          # twin only: plane-wave amplitudes and slow errors; empty for the plant
    cmd: Any           # (60,) last command
    cmd_prev: Any      # (60,) the one before
    slopes: Any        # (136,) noise-free slopes of this frame [px]
    var_um2: Any       # mean square residual wavefront over the pupil [um^2]
    strehl: Any


def _mm(a, b):
    """Matrix product at full single precision (the GPU default for float32 is lower)."""
    return jnp.matmul(a, b, precision="highest")


@functools.lru_cache(None)
def _bench():
    """Calibrated instrument, from a CC BY 4.0 data set (DATA_LICENSES.md): interaction matrix and mirror shapes of UT1."""
    im = np.load(HERE / "data" / "interaction_matrix_ut1.npz")["im1"].astype(float).transpose(1, 0, 2).reshape(2 * NS, 60)
    m = T.Modes()
    S0 = T.slope_matrix(m)
    v = np.tile(np.asarray(T.var_modes(m, 0.14, 22.0), float), 2)                  # nominal turbulence: the prior of the shapes
    c = (np.arange(O.NG + 2 * PAD) - (O.NG + 2 * PAD - 1) / 2) * O.DX
    y, x = np.meshgrid(c, c, indexing="ij")
    G = np.linalg.solve((S0 * v) @ S0.T + 1e-3 * np.eye(2 * NS), im)
    wide = (T.phase_matrix(m, x.ravel(), y.ravel()) @ (v[:, None] * (S0.T @ G))).T.reshape(60, len(c), len(c))
    return im, m, wide, wide[:, PAD:-PAD, PAD:-PAD]


def mirror_modes(shapes, m, r0=NOMINAL["r0"], L0=NOMINAL["L0"], mu=1e-3):
    """Karhunen-Loeve modes of the mirror under von Karman turbulence.  Returns V (60, 60), commands per um rms of wavefront,
    and sd (60,), the rms [um] of the turbulence along every mode, largest first."""
    F, sel, B = pupil_basis(shapes)
    F = F * 1e6
    G = F.T @ F / len(sel)
    G = G + mu * np.trace(G) / 60 * np.eye(60)
    P = T.phase_matrix(m, O.XX.ravel()[sel], O.YY.ravel()[sel])
    v = np.tile(np.asarray(T.var_modes(m, r0, L0), float), 2) * 1e12
    C = F.T @ (P - B @ (B.T @ P)) / len(sel)
    L = np.linalg.inv(np.linalg.cholesky(G))
    w, U = np.linalg.eigh(L @ (C * v) @ C.T @ L.T)
    U = U[:, ::-1]
    U = U * np.where(U[np.abs(U).argmax(0), range(60)] < 0, -1.0, 1.0)
    return L.T @ U, np.sqrt(np.maximum(w[::-1], 0.0))


@functools.lru_cache(4)
def _screens(seed, n=1024, strata=8, per=2):
    """(strata * per, n, n) phase screens [um] for r0 = 1 m; outer scales at the centres of `strata` bins of 15-30 m."""
    rng = np.random.default_rng(seed)
    out = []
    for L0 in 15.0 + 15.0 * (np.arange(strata) + 0.5) / strata:
        f = O.screen_filter(L0, n) * 1e6
        for _ in range(per):
            out.append(np.fft.ifft2((rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * f).real.astype(np.float32))
    return np.stack(out)


def _shift_axis(w, d):
    """Catmull-Rom interpolation of w (n + 2 PAD, ...) at grid point PAD + i - d along axis 0; |d| < PAD - 2 points."""
    j = jnp.floor(-d)
    u = O._cubic(-d - j)
    n = w.shape[0] - 2 * PAD
    a = jax.lax.dynamic_slice_in_dim(w, PAD - 1 + j.astype(jnp.int32), n + 3, 0)
    return sum(u[i] * a[i:i + n] for i in range(4))


class AdaptiveOpticsEnv(Env):
    """See the module docstring and the page docs/envs/adaptive_optics.md.

    role        "plant" | "twin"
    obs_level   "sensors": noisy slopes; "sensors_ideal": without read noise; "full": plus the hidden wavefront (now and when the next
                command acts), r0, wind, noise and latency: reference (sees the true state), not ranked.  For the reconstruction from the telemetry
                use make(name, obs="belief")
    n_modes     None: the action moves the 60 electrodes; k <= 57: the k leading mirror modes, and slopes are given as modal residuals
    reward      "wavefront": -(residual rms at 2.2 um)^2 [rad^2]; "strehl": Strehl ratio at 2.2 um (neither is seen by the sensor);
                "slopes": -(mean square measured slope) [px^2], what a real telescope can compute
    mismatch    plant only. "default": everything in MISMATCH; "registered": without the two assumed differences (no extra latency, no shift)
    """

    dt_s = 1.0 / FS
    obs_levels = ("full", "sensors_ideal", "sensors")
    differentiable = True
    # Discount for learners; the score is the undiscounted return.  A command acts after one frame plus a hidden fraction and its error shows
    # within a few frames; the longest memory is that of the leaky command, 1 / (1 - LEAK) = 100 frames = 1 / (1 - gamma).  Nothing ends an
    # episode early, so a shorter horizon hides no terminal cost; the rule was found best against doing nothing for discounts from 0.9 to 1.
    gamma = 0.99
    gamma_alternative = 0.97
    estimator_has_prior = True       # the estimator holds the centres of the prior itself and takes no parameters

    def __init__(self, role="plant", obs_level="sensors", n_modes=None, reward="wavefront", mismatch="default", episode_frames=T_EPISODE, screen_seed=0, screens=None, estimator_settings="v1"):
        if role not in ("plant", "twin") or obs_level not in self.obs_levels or reward not in ("wavefront", "strehl", "slopes") or mismatch not in ("default", "registered"):
            raise ValueError(f"unknown option: {role}, {obs_level}, {reward}, {mismatch}")
        self.role, self.obs_level, self.n_modes, self.reward_kind, self.mismatch = role, obs_level, n_modes, reward, mismatch
        self.estimator_settings = estimator_settings                # numbers used by env.estimator(): estimator.py, SETTINGS
        self.T = int(episode_frames)
        self.name = "adaptive-optics" + ("" if n_modes is None else f"-modal{n_modes}") + ("-twin" if role == "twin" else "") + "-" + estimator_settings
        im, m, wide, shapes = _bench()
        f = lambda a: jnp.asarray(np.asarray(a), jnp.float32)      # noqa: E731
        self.im, self.shapes, self.modes = im, shapes, m           # calibration available to every controller
        self._MT, self._IM = f(MT), f(MT @ im)
        self._sel = np.flatnonzero(O.PUPIL.ravel() > 0)
        self._B = f(O.detilt_basis())
        if role == "plant":
            self._screens = f(_screens(screen_seed) * 1.0 if screens is None else screens)
            self._per = 2
            self._wide = f(wide.reshape(60, -1) * 1e6)
        else:
            self._mk, self._mk2 = f(np.stack([m.kx, m.ky])), f(m.k ** 2)
            self._logk, self._area = f(np.log(m.k)), f(m.area)
            self._Sl = f(MT @ T.slope_matrix(m) * 1e-6)            # px per um
            P = T.phase_matrix(m, O.XX.ravel()[self._sel], O.YY.ravel()[self._sel])
            self._Ph = f(P)
            self._F = f(shapes.reshape(60, -1)[:, self._sel].T * 1e6)
        # ---- action and observation maps
        self.V, self.mode_sd = mirror_modes(shapes, m)             # numpy, for controllers
        if n_modes is None:
            self.act_dim, self.act_scale = 60, np.full(60, DELTA_ELECTRODE)
            self._act = f(np.diag(self.act_scale))
            self.cmd_map = np.eye(60)
            self.slope_map = np.eye(2 * NS)
        else:
            k = int(n_modes)
            if not 1 <= k <= 57:
                raise ValueError("n_modes must be 1..57 (60 electrodes minus piston, tip and tilt)")
            V = self.V[:, :k]
            self.act_dim, self.act_scale = k, DELTA_MODE * self.mode_sd[:k]
            self._act = f(V * self.act_scale)
            self.cmd_map = np.linalg.pinv(V)                       # command -> modal amplitude [um]
            self.slope_map = self._modal_reconstructor(V)          # slopes [px] -> modal residual [um]
        F, sel, _ = pupil_basis(shapes)                            # tilt-free, so tilt in the wavefront drops out
        self._proj = f((F @ self.V[:, :57 if n_modes is None else self.act_dim]).T * 1e6 / len(sel))
        self._cmap, self._smap = f(self.cmd_map), f(self.slope_map)
        self._osd = np.linalg.cholesky(self.slope_map @ MT @ MT.T @ self.slope_map.T) if n_modes is not None else None

    def _modal_reconstructor(self, V):
        """Minimum-variance estimate of the modal residual from one frame of slopes at the nominal r0, L0 and noise."""
        F, sel, B = pupil_basis(self.shapes)
        S0 = MT @ T.slope_matrix(self.modes)
        v = np.tile(np.asarray(T.var_modes(self.modes, NOMINAL["r0"], NOMINAL["L0"]), float), 2)
        P = T.phase_matrix(self.modes, O.XX.ravel()[sel], O.YY.ravel()[sel])
        P = P - B @ (B.T @ P)
        return ((F @ V).T * 1e6 / len(sel)) @ ((P * v) @ S0.T) @ np.linalg.inv((S0 * v) @ S0.T + NOMINAL["noise"] ** 2 * np.eye(2 * NS)) @ MT * 1e6

    # ---------------------------------------------------------------- instances
    def _draw_plant(self, key):
        k = jax.random.split(key, 12)
        U = lambda i, lo, hi, s=(): jax.random.uniform(k[i], s, jnp.float32, lo, hi)      # noqa: E731
        lo, hi = jnp.array([0.5, 5.0, 18.0]), jnp.array([5.0, 14.0, 38.0])
        sp = lo + (hi - lo) * U(0, 0.0, 1.0, (3,))
        an = U(1, 0.0, 2 * np.pi) + jnp.array([1.2, 0.0, 0.6]) * jax.random.normal(k[2], (3,), jnp.float32)
        frac = jax.random.dirichlet(k[3], jnp.array([5.0, 5.0, 2.0], jnp.float32))
        g = jnp.stack([0.08 * U(4, 0.3, 1.0, (3,)), U(5, 0.1, 0.5, (3,)), jax.random.uniform(jax.random.fold_in(k[5], 1), (3,), jnp.float32, 0.0, 2 * np.pi)])
        n, per = self._screens.shape[0], self._per
        stratum = jax.random.randint(k[6], (), 0, n // per)
        d = 1.0 if self.mismatch == "default" else 0.0
        return PlantInstance(r0=U(7, 0.10, 0.20), screen=stratum * per + jax.random.randint(jax.random.fold_in(k[6], 1), (3,), 0, per),
                             x0=U(8, 0.0, float(self._screens.shape[-1]), (3, 2)), frac=frac, vx=sp * jnp.cos(an), vy=sp * jnp.sin(an), gust=g,
                             noise=0.03 * jnp.exp(U(9, 0.0, float(np.log(3.0)))), act_gain=1.0 + 0.05 * jax.random.normal(k[10], (60,), jnp.float32),
                             latency=d * jax.random.uniform(k[11], (), jnp.float32),
                             shift=d * jnp.clip(0.05 * jax.random.normal(jax.random.fold_in(k[11], 1), (2,), jnp.float32), -0.15, 0.15))

    def _draw_twin(self, key):
        """The twin's own prior: chosen centres and widths, wider than the plant's distribution."""
        k = jax.random.split(key, 10)
        N = lambda i, s=(): jnp.clip(jax.random.normal(k[i], s, jnp.float32), -2.0, 2.0)      # noqa: E731
        lo, hi = jnp.array([0.5, 4.0, 14.0]), jnp.array([6.0, 14.0, 38.0])
        sp = lo + (hi - lo) * jax.random.uniform(k[0], (3,), jnp.float32)
        an = jax.random.uniform(k[1], (3,), jnp.float32, 0.0, 2 * np.pi)
        w = jnp.array([0.4, 0.4, 0.15]) * jnp.exp(0.3 * N(2, (3,)))
        return TwinInstance(r0=0.14 * jnp.exp(0.2 * N(3)), L0=22.0 * jnp.exp(0.5 * N(4)), frac=w / w.sum(), vx=sp * jnp.cos(an), vy=sp * jnp.sin(an),
                            gam=jnp.exp(1.0 + 1.5 * N(5, (3,))), pw=jnp.exp(np.log(2 / 3) + 0.3 * N(6)), noise=0.03 * jnp.exp(0.4 * N(7)),
                            slow_sd=0.06 * jnp.exp(0.25 * N(8)), slow_rate=17.0 * jnp.exp(0.5 * N(9)))

    def draw_instance(self, key):
        return self._draw_plant(key) if self.role == "plant" else self._draw_twin(key)

    def nominal_instance(self):
        f = lambda *a: jnp.asarray(a if len(a) > 1 else a[0], jnp.float32)      # noqa: E731
        sp, an = np.array([2.75, 9.5, 28.0]), np.array([0.3, 0.0, -0.2])
        if self.role == "plant":
            n = self._screens.shape[-1]
            return PlantInstance(r0=f(0.14), screen=jnp.array([self._screens.shape[0] // 2] * 3, jnp.int32), x0=f(np.array([[0.1, 0.2], [0.4, 0.7], [0.8, 0.5]]) * n),
                                 frac=f(5 / 12, 5 / 12, 2 / 12), vx=f(sp * np.cos(an)), vy=f(sp * np.sin(an)), gust=jnp.zeros((3, 3), jnp.float32) + f([[0.0], [0.3], [0.0]]),
                                 noise=f(0.05), act_gain=jnp.ones(60, jnp.float32), latency=f(0.0), shift=jnp.zeros(2, jnp.float32))
        return TwinInstance(r0=f(0.14), L0=f(22.0), frac=f(0.42, 0.42, 0.16), vx=f(sp * np.cos(an)), vy=f(sp * np.sin(an)), gam=f(3.0, 3.0, 3.0), pw=f(2 / 3),
                            noise=f(0.03), slow_sd=f(0.06), slow_rate=f(17.0))

    def default_params(self):
        """Every reset draws a new telescope and atmosphere from this role's distribution."""
        return AOParams(jnp.ones((), bool), self.nominal_instance(), jnp.asarray(self.T, jnp.int32))

    def nominal_params(self):
        """One fixed instance at the nominal values."""
        return AOParams(jnp.zeros((), bool), self.nominal_instance(), jnp.asarray(self.T, jnp.int32))

    def sample_params(self, key):
        """One fixed instance drawn from this role's distribution (every reset with it meets the same atmosphere)."""
        return AOParams(jnp.zeros((), bool), self.draw_instance(key), jnp.asarray(self.T, jnp.int32))

    # ---------------------------------------------------------------- physics
    def _mirror_um(self, inst, c):
        w = _mm(c * inst.act_gain, self._wide).reshape(O.NG + 2 * PAD, O.NG + 2 * PAD)
        w = _shift_axis(w, inst.shift[1] * O.NPS)
        return _shift_axis(w.T, inst.shift[0] * O.NPS).T

    def _plant_turbulence(self, inst, t):
        """Wavefront [um] on the pupil grid at time t [s]."""
        a, f, ph = inst.gust
        s = t + a * (jnp.sin(2 * jnp.pi * f * t + ph) - jnp.sin(ph)) / (2 * jnp.pi * f)
        n = self._screens.shape[-1]
        amp = inst.r0 ** (-5 / 6) * jnp.sqrt(inst.frac)

        def layer(i, u, v, o, si):
            px, py = jnp.mod(o[0] - u * si / O.DX, n), jnp.mod(o[1] - v * si / O.DX, n)
            ix, iy = jnp.floor(px), jnp.floor(py)
            wx, wy = O._cubic(px - ix), O._cubic(py - iy)
            c = (ix.astype(jnp.int32) - 1 + jnp.arange(O.NG + 3)) % n
            r = (iy.astype(jnp.int32) - 1 + jnp.arange(O.NG + 3)) % n
            w = self._screens[i, r[:, None], c[None]]
            w = sum(wx[j] * w[:, j:j + O.NG] for j in range(4))
            return sum(wy[j] * w[j:j + O.NG] for j in range(4))
        return jnp.tensordot(amp, jax.vmap(layer)(inst.screen, inst.vx, inst.vy, inst.x0, s), 1)

    def _twin_layers(self, inst):
        lam = inst.gam[:, None] * jnp.exp(inst.pw * self._logk)                                       # (3, K) [1/s]
        th = 2 * jnp.pi * (inst.vx[:, None] * self._mk[0] + inst.vy[:, None] * self._mk[1]) / FS
        psd = 0.0229 * (self._mk2 + inst.L0 ** -2) ** (-11 / 6)
        sd = inst.r0 ** (-5 / 6) * jnp.sqrt(inst.frac)[:, None] * jnp.sqrt(2 * psd * self._area) * (T.LAM * 1e6 / (2 * np.pi))      # [um]
        return lam / FS, th, sd

    def _twin_advance(self, inst, turb, key):
        """One frame of x' = A x + noise with stationary variance 1 (Matern-3/2 process), wave by wave, in closed form."""
        x, slow = turb                                                                                # x: (2 [cos, sin], 2 [value, rate], 3, K)
        l, th, _ = self._twin_layers(inst)
        e = jnp.exp(-l)
        y0, y1 = e * ((1 + l) * x[:, 0] + l * x[:, 1]), e * (-l * x[:, 0] + (1 - l) * x[:, 1])
        c, s = jnp.cos(th), jnp.sin(th)
        rot = lambda q: jnp.stack([c * q[0] - s * q[1], s * q[0] + c * q[1]])      # noqa: E731
        z = 2 * l
        q00 = jnp.exp(-z) * z ** 3 / 6 * (1 + z / 4 * (1 + z / 5 * (1 + z / 6 * (1 + z / 7 * (1 + z / 8)))))      # 1 - e^-z (1 + z + z^2/2)
        q01 = 2 * l * l * jnp.exp(-z)
        q11 = -jnp.expm1(-z) + jnp.exp(-z) * (z - z * z / 2)
        a = jnp.sqrt(q00)
        b = q01 / a
        k1, k2 = jax.random.split(key)
        n = jax.random.normal(k1, x.shape, jnp.float32)
        x = jnp.stack([rot(y0) + a * n[:, 0], rot(y1) + b * n[:, 0] + jnp.sqrt(jnp.maximum(q11 - b * b, 0.0)) * n[:, 1]], 1)
        r = jnp.exp(-inst.slow_rate / FS)
        return x, r * slow + jnp.sqrt(1 - r * r) * jax.random.normal(k2, slow.shape, jnp.float32)

    def _measure(self, inst, turb, t, c):
        """Noise-free slopes [px], mean square wavefront [um^2] and Strehl ratio with mirror command c acting."""
        if self.role == "plant":
            w = self._plant_turbulence(inst, t / FS) + self._mirror_um(inst, c)
            s = _mm(self._MT, O.slopes_of(w * 1e-6))
            v = w.ravel()[self._sel]
        else:
            x, slow = turb
            a = (x[:, 0] * self._twin_layers(inst)[2]).sum(1).ravel()                                 # (cos, sin) amplitudes [um]
            s = _mm(self._Sl, a) + _mm(self._IM, c) + inst.slow_sd * _mm(self._MT, slow)
            v = _mm(self._Ph, a) + _mm(self._F, c)
        v = v - _mm(self._B, _mm(v, self._B))
        p = KRAD * v
        return s, (v ** 2).mean(), jnp.cos(p).mean() ** 2 + jnp.sin(p).mean() ** 2

    # ---------------------------------------------------------------- interface
    def reset(self, key, params):
        k_inst, k_turb, k_obs = jax.random.split(key, 3)
        inst = jax.tree.map(lambda a, b: jnp.where(params.resample, a, b), self.draw_instance(k_inst), params.instance)
        turb = ()
        if self.role == "twin":
            turb = (jax.random.normal(k_turb, (2, 2, 3, self.modes.n), jnp.float32), jax.random.normal(jax.random.fold_in(k_turb, 1), (2 * NS,), jnp.float32))
        z = jnp.zeros(60, jnp.float32)
        s, var, st = self._measure(inst, turb, jnp.float32(0.0), z)
        state = AOState(jnp.zeros((), jnp.int32), inst, turb, z, z, s, var, st)
        return state, self.observe(state, params, k_obs)

    def step(self, state, action, key, params):
        k_turb, k_obs = jax.random.split(key)
        inst, t = state.instance, state.t + 1
        want = LEAK * state.cmd + _mm(self._act, jnp.clip(jnp.asarray(action, jnp.float32), -1.0, 1.0))
        cmd = jnp.clip(want, -STROKE, STROKE)
        if self.role == "plant":
            acting, turb = (1 - inst.latency) * cmd + inst.latency * state.cmd, ()
        else:
            acting, turb = cmd, self._twin_advance(inst, state.turb, k_turb)
        s, var, st = self._measure(inst, turb, t.astype(jnp.float32), acting)
        new = AOState(t, inst, turb, cmd, state.cmd, s, var, st)
        raw = self._slopes(new, k_obs)
        costs = {"wavefront_rad2": KRAD ** 2 * var, "strehl_loss": 1.0 - st, "slope_px2": (raw ** 2).mean()}
        reward = {"wavefront": -costs["wavefront_rad2"], "strehl": st, "slopes": -costs["slope_px2"]}[self.reward_kind]
        done = t >= params.horizon
        info = {"truncated": done, "converged": jnp.ones((), bool), "costs": costs,
                "violations": {"stroke": (jnp.abs(want) > STROKE).any(), "sensor_range": (jnp.abs(raw) > SENSOR_RANGE).any()},
                "metrics": {"strehl": st, "wfe_nm": 1e3 * jnp.sqrt(var)}}                             # privileged: scoring only
        return new, self._assemble(new, raw), reward, done, info

    def _slopes(self, state, key):
        if self.obs_level != "sensors":
            return state.slopes
        return state.slopes + state.instance.noise * _mm(self._MT, jax.random.normal(key, (2 * NS,), jnp.float32))

    def _assemble(self, state, slopes):
        o = (slopes, state.cmd, state.cmd_prev) if self.n_modes is None else (_mm(self._smap, slopes), _mm(self._cmap, state.cmd), _mm(self._cmap, state.cmd_prev))
        return jnp.concatenate(o + ((self.truth(state),) if self.obs_level == "full" else ()))

    def observe(self, state, params, key):
        return self._assemble(state, self._slopes(state, key))

    def split_obs(self, obs):
        """(slopes or modal residuals, last command, command before)."""
        n = 2 * NS if self.n_modes is None else self.n_modes
        k = self.act_dim
        return obs[..., :n], obs[..., n:n + k], obs[..., n + k:n + 2 * k]

    def log_likelihood(self, obs, state, params):
        """Of the slopes (or modal residuals) given the state; the two mean slopes are removed, so 134 directions remain."""
        y = self.split_obs(obs)[0]
        sd = state.instance.noise
        if self.n_modes is None:
            return -0.5 * ((y - state.slopes) ** 2).sum() / sd ** 2 - 134 * (jnp.log(sd) + 0.5 * np.log(2 * np.pi))
        e = jax.scipy.linalg.solve_triangular(jnp.asarray(self._osd, jnp.float32), y - _mm(self._smap, state.slopes), lower=True) / sd
        return -0.5 * (e ** 2).sum() - self.n_modes * (jnp.log(sd) + 0.5 * np.log(2 * np.pi)) - float(np.log(np.diag(self._osd)).sum())

    def observation_space(self, params):
        if self.n_modes is None:
            names = [f"slope_{a}{i}" for a in "xy" for i in range(NS)] + [f"{p}{i}" for p in ("command_", "previous_command_") for i in range(60)]
            unit = ["px"] * (2 * NS) + ["stroke"] * 120
        else:
            names = [f"{p}{i}" for p in ("residual_mode_", "command_mode_", "previous_command_mode_") for i in range(self.n_modes)]
            unit = ["um"] * (3 * self.n_modes)
        if self.obs_level == "full":                               # reference (sees the true state): the hidden wavefront and atmosphere
            from .estimator import _dataclass_fields
            t = _dataclass_fields(57 if self.n_modes is None else self.n_modes, self.n_modes is not None)
            names, unit = names + ["true_" + f.name for f in t], unit + [f.unit for f in t]
        return S.Box(-np.inf, np.inf, (len(names),), unit=unit, names=names, description="sensor slopes of this frame and the last two commands")

    def action_space(self, params):
        k = self.act_dim
        return S.Box(-1.0, 1.0, (k,), unit="1", names=[("electrode_" if self.n_modes is None else "mode_") + str(i) for i in range(k)],
                     description=f"increment of the command: c <- {LEAK} c + scale * a", meta={"scale": [float(x) for x in self.act_scale],
                                                                                              "scale_unit": "stroke" if self.n_modes is None else "um rms wavefront"})

    def estimator(self, params=None, **options):
        """Reconstruction of the wavefront, r0, wind, read noise and latency from the telemetry (estimator)."""
        from . import estimator
        return estimator.make_estimator(self, params, **options)

    def truth(self, state):
        """The estimator's fields for a state (scoring and obs_level "full" only): turbulence along the mirror modes now and when the
        next command acts, [um], then r0, wind, read noise, latency."""
        from .estimator import true_params
        inst, t = state.instance, state.t.astype(jnp.float32)
        if self.role == "plant":
            w = [self._plant_turbulence(inst, x / FS).ravel()[self._sel] for x in (t, t + 1 + inst.latency)]
        else:
            x = state.turb[0]
            l, th, sd = self._twin_layers(inst)
            ahead = jnp.exp(-l) * ((1 + l) * x[:, 0] + l * x[:, 1])                                   # conditional mean one frame ahead
            ahead = jnp.stack([jnp.cos(th) * ahead[0] - jnp.sin(th) * ahead[1], jnp.sin(th) * ahead[0] + jnp.cos(th) * ahead[1]])
            w = [_mm(self._Ph, (a * sd).sum(1).ravel()) for a in (x[:, 0], ahead)]
        return jnp.concatenate([_mm(self._proj, w[0]), _mm(self._proj, w[1]), true_params(self, inst)])

    def privileged(self, state, params):
        return {"truth": self.truth(state), "slopes": state.slopes}

    def baselines(self):
        from . import policies
        return policies.baselines(self)


DELTA_ELECTRODE = 0.2                       # [stroke per frame] at |a| = 1
DELTA_MODE = 0.5                            # [turbulence rms of the mode per frame] at |a| = 1


def make_env(role="plant", obs_level="sensors", **kw):
    """The environment as plant or twin; options as in `AdaptiveOpticsEnv`."""
    return AdaptiveOpticsEnv(role=role, obs_level=obs_level, **kw)

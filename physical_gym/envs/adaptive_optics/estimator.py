# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""State reconstruction from the telemetry of the running episode: wavefront, r0, wind, read noise, latency.

The estimator reads the observation (slopes of the frame and the commands issued) and the instrument calibration, nothing else.
Model: the twin's frozen-flow turbulence (turb.slope_cov).  Three steps:

1. Identification.  The twin's lagged slope covariance is linear in the strength of a layer with a given wind.  A bank of winds is
   fitted to the measured lagged covariances of the pseudo-open-loop slopes y = s - IM c by non-negative least squares (whitened with
   the nominal covariance, with a weak pull to an isotropic prior); read noise and the twin's slow sensor error are two more members.
2. Latency.  y(d) = y0 - d D (c_before - c_last) is linear in the extra latency d, and so is its one-frame prediction error under the
   nominal model; d minimises the sum of squared prediction errors (whitened).  A prediction error is uncorrelated with past slopes, hence
   with the commands computed from them, so read noise does not bias the fit.
3. Reconstruction.  Minimum-mean-square estimate of the mirror-mode amplitudes of the turbulence, now and 1 + latency frames ahead, from
   the slopes of a few recent frames under the fitted covariance: the finite-memory form of a steady-state Kalman filter.  Its
   error variance is that of the fitted model, without any inflation.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ...core.fast import map_batched
from . import control as C, optsim as O, turb as T
from .env import FS, NOMINAL, _mm

SPEEDS = (1.0, 3.0, 5.5, 8.5, 12.0, 16.0, 21.0, 27.0, 34.0)            # [m/s] of the bank, each in n_dir directions, plus still air
LAGS = (0, 5, 10, 20, 40)                                               # [frames] of the covariance fit
SLOW_SD, SLOW_RATE, GAM, PW = 0.06, 17.0, 3.0, 2 / 3                    # the twin's prior centres


def _dataclass_fields(k, modal):
    """Names, units and warnings of the belief.  Numbers: version 1, 128 plant episodes, frames 700-1000 (docs/envs/adaptive_optics/env_estimator.json)."""
    from physical_gym.assim import Field
    prior = "NOT ESTIMATED in the modal versions (set with 14 modes): in effect the constant prior centre. "
    text = dict(
        r0="Fried parameter at 500 nm.",
        wind_x="Mean wind over the layers, x.", wind_y="Mean wind over the layers, y.",
        wind_speed="Mean wind speed over the layers (5/3 moment). Biased: about 2.4 m/s too high on the plant.",
        read_noise="UNRELIABLE on the plant, do not use: about 0.02 px too low, and the 90 % interval covered the true value in 0 % of late frames.",
        latency="Extra delay of the command beyond one frame. Biased: about 0.1 frame too short on the plant.")
    if modal:
        text.update({q: prior + t for q, t in dict(r0="Fried parameter at 500 nm.", wind_x="Mean wind, x.", wind_y="Mean wind, y.", wind_speed="Mean wind speed.",
                                                   read_noise="UNRELIABLE on the plant: about 0.02 px too low.").items()})
    m = [Field(f"turbulence_mode_{i}", "um", "state", description="Turbulence along this mirror mode, now.") for i in range(k)]
    m += [Field(f"turbulence_ahead_mode_{i}", "um", "state", description="The same when the next command acts, 1 + latency frames ahead.") for i in range(k)]
    return tuple(m) + tuple(Field(n, u, "param", lo, description=text[n]) for n, u, lo in (
        ("r0", "m", 0.0), ("wind_x", "m/s", -np.inf), ("wind_y", "m/s", -np.inf), ("wind_speed", "m/s", 0.0), ("read_noise", "px", 0.0), ("latency", "frames", 0.0)))


class Model:
    """Everything the estimator needs, computed once from the calibration of `env` (never from an instance)."""

    def __init__(self, env, memory=None, n_dir=16, ridge=None, prior=None):
        table = SETTINGS[env.estimator_settings]
        cfg = table["full" if env.n_modes is None else "modes"]
        memory, ridge, PRIOR = cfg["memory"] if memory is None else memory, cfg["ridge"] if ridge is None else ridge, table["prior"] if prior is None else prior
        self.param_sd = cfg["param_sd"]
        m, n = env.modes, env.modes.n
        f = lambda a: jnp.asarray(np.asarray(a), jnp.float32)      # noqa: E731
        M = env.slope_map @ C.MT
        S0 = M @ T.slope_matrix(m) * 1e-6                                                 # per um
        Sc = S0[:, :n] + 1j * S0[:, n:]                                                   # C(tau) = Re[Sc diag(d) Sc^H], d = var rho exp(-i th tau)
        F, sel, B = C.pupil_basis(env.shapes)
        P = T.phase_matrix(m, O.XX.ravel()[sel], O.YY.ravel()[sel])
        P = P - B @ (B.T @ P)
        self.k = 57 if env.n_modes is None else env.n_modes
        self.V = env.V[:, :self.k]
        Q0 = (F @ self.V * 1e6).T @ P / len(sel)                                          # projection of a wavefront on the mirror modes
        self.Sr, self.Si, self.Qr, self.Qi = f(Sc.real), f(Sc.imag), f(Q0[:, :n]), f(Q0[:, n:])
        self.p = p = S0.shape[0]
        self.D = f((env.slope_map @ C.MT @ env.im @ (np.eye(60) if env.n_modes is None else self.V)).T)      # command, as observed -> slopes
        var = np.asarray(T.var_modes(m, NOMINAL["r0"], NOMINAL["L0"]), float) * 1e12
        winds = np.array([[0.0, 0.0]] + [[v * np.cos(a), v * np.sin(a)] for v in SPEEDS for a in 2 * np.pi * np.arange(n_dir) / n_dir])
        nv = self.nv = len(winds)
        self.winds, self.speed53 = f(winds), f(np.hypot(*winds.T) ** (5 / 3))
        th = 2 * np.pi * winds @ np.stack([m.kx, m.ky]) / FS                              # rad per frame
        spec = lambda tau: var * np.asarray(T.autocov(GAM * m.k ** PW * abs(tau) / FS)) * np.exp(-1j * th * tau)      # noqa: E731  (nv, K)
        slow = lambda tau: np.exp(-SLOW_RATE * abs(tau) / FS)      # noqa: E731
        MM = M @ M.T
        N = NOMINAL["noise"] ** 2 * (MM + 1e-3 * np.trace(MM) / p * np.eye(p))
        self.N, self.slowM, self.M, self.MM = f(N), f(SLOW_SD ** 2 * MM), f(M), f(MM + 1e-3 * np.trace(MM) / p * np.eye(p))
        # ---- 1. identification
        C0 = np.real((Sc * var) @ Sc.conj().T) + 4 * N
        w, U = np.linalg.eigh(C0)
        Wh = (U / np.sqrt(w)) @ U.T
        Sw = Wh @ Sc
        E = np.stack([spec(t) for t in LAGS], 1)                                          # (nv, lags, K)
        X, Y = np.abs(Sw.conj().T @ Sw) ** 2, np.abs(Sw.T @ Sw) ** 2
        extra = (Wh @ N @ Wh, SLOW_SD ** 2 * Wh @ MM @ Wh)
        gram = np.zeros((nv + 2, nv + 2))
        for i, tau in enumerate(LAGS):
            d = E[:, i]
            gram[:nv, :nv] += 0.5 * np.real(d.conj() @ X @ d.T + d @ Y @ d.T)
            ex = (extra[0] * (tau == 0), extra[1] * slow(tau))
            for a in range(2):
                g = np.real(d @ np.real(np.einsum("ik,ij,jk->k", Sw.conj(), ex[a], Sw)))
                gram[nv + a, :nv] += g
                gram[:nv, nv + a] += g
                for b in range(2):
                    gram[nv + a, nv + b] += (ex[a] * ex[b]).sum()
        cls = np.array([0] + [1 + i for i in range(len(SPEEDS)) for _ in range(n_dir)])
        prior = np.concatenate([np.array(PRIOR[0])[cls] / np.array([(cls == c).sum() for c in cls]), PRIOR[1:]])
        sc = np.sqrt(np.diag(gram))
        H = gram / np.outer(sc, sc) + ridge * np.eye(nv + 2)
        self.w0, self.gsc, self.prior, self.H, self.ridge, self.lr = f(prior), f(sc), f(prior * sc), f(H), ridge, float(1 / np.linalg.eigvalsh(H)[-1])
        self.Wh, self.Er, self.Ei, self.Swr, self.Swi = f(Wh.T), f(E.real), f(E.imag), f(Sw.real), f(Sw.imag)
        self.noise_w, self.slow_w, self.slow_id = f(extra[0]), f(extra[1]), f([slow(t) for t in LAGS])
        # ---- 3. reconstruction
        L = self.memory = np.array(memory)
        self.nm = len(L)
        dl = sorted({int(abs(a - b)) for a in L for b in L})
        self.ix = np.array([[dl.index(abs(a - b)) for b in L] for a in L])
        self.up = np.array([[b >= a for b in L] for a in L])                              # frame -a against frame -b: tau = b - a
        Pd, Pf = np.stack([spec(t) for t in dl]), np.stack([[spec(h + l) for l in L] for h in (0, 1, 2)])
        self.Pdr, self.Pdi, self.Pfr, self.Pfi, self.slow_d = f(Pd.real), f(Pd.imag), f(Pf.real), f(Pf.imag), f([slow(t) for t in dl])
        self.var_modes_unit = f(np.real(np.einsum("ik,k,ik->i", Q0[:, :n] + 1j * Q0[:, n:], var, Q0[:, :n] - 1j * Q0[:, n:])))      # per unit strength
        self.hist = max(max(LAGS), int(L.max())) + 2
        # ---- 2. latency: one-frame prediction of the slopes at the nominal strengths, from one frame (start) or from five
        L = self.lat_memory = np.array([0, 1, 2, 4, 8])
        cov = lambda tau: np.real((Sc * (prior[:nv] @ spec(tau))) @ Sc.conj().T) + SLOW_SD ** 2 * slow(tau) * MM      # noqa: E731  isotropic: symmetric in tau
        N1 = prior[nv] * N
        Cyy = np.block([[cov(b - a) + (N1 if a == b else 0) for b in L] for a in L])
        Cfy = np.concatenate([cov(1 + b) for b in L], 1)
        tot = cov(0) + N1
        K1, Kn = cov(1) @ np.linalg.inv(tot), Cfy @ np.linalg.inv(Cyy)
        whiten = lambda S: np.linalg.inv(np.linalg.cholesky(S)).T      # noqa: E731
        self.K1, self.Kn = f(K1.T), f(Kn.T)
        self.W1, self.Wn = f(whiten(tot - K1 @ cov(1).T)), f(whiten(tot - Kn @ Cfy.T))

    def fit(self, R, count):
        """Strengths of the bank from the summed lagged products R (lags, p, p) of whitened slopes."""
        R = R / jnp.maximum(count, 1.0)[:, None, None]
        Ar, Ai = jnp.einsum("ip,tpj->tij", self.Swr.T, R, precision="highest"), jnp.einsum("ip,tpj->tij", self.Swi.T, R, precision="highest")
        qr = jnp.einsum("tij,ji->ti", Ar, self.Swr) + jnp.einsum("tij,ji->ti", Ai, self.Swi)
        qi = jnp.einsum("tij,ji->ti", Ar, self.Swi) - jnp.einsum("tij,ji->ti", Ai, self.Swr)
        h = jnp.einsum("vtk,tk->v", self.Er, qr) + jnp.einsum("vtk,tk->v", self.Ei, qi)
        h = jnp.concatenate([h, jnp.stack([(self.noise_w * R[0]).sum(), (self.slow_w * jnp.tensordot(self.slow_id, R, 1)).sum()])]) / self.gsc + self.ridge * self.prior

        def it(s, _):
            w, y, tk = s
            w1 = jnp.maximum(y - self.lr * (_mm(self.H, y) - h), 0.0)
            t1 = 0.5 * (1 + jnp.sqrt(1 + 4 * tk * tk))
            return (w1, w1 + (tk - 1) / t1 * (w1 - w), t1), None
        return jax.lax.scan(it, (self.prior, self.prior, jnp.float32(1.0)), None, length=300)[0][0] / self.gsc

    def _cov(self, dr, di, Lr, Li):                                                       # Re[L diag(d) S^H]
        return _mm(Lr * dr - Li * di, self.Sr.T) + _mm(Lr * di + Li * dr, self.Si.T)

    def gain(self, w, lat):
        """Gain (2 k, memory p) and error standard deviation (2 k,) of the mode amplitudes now and 1 + lat frames ahead."""
        wl, noise, slow = w[:self.nv], jnp.maximum(w[self.nv], 0.3), w[self.nv + 1]
        d = jnp.einsum("tvk,v->tk", self.Pdr, wl), jnp.einsum("tvk,v->tk", self.Pdi, wl)
        bl = jax.vmap(lambda a, b, s: self._cov(a, b, self.Sr, self.Si) + slow * s * self.slowM)(d[0], d[1], self.slow_d)
        Cyy = jnp.block([[(bl[self.ix[a, b]] if self.up[a, b] else bl[self.ix[a, b]].T) + (noise * self.N if a == b else 0.0) for b in range(self.nm)] for a in range(self.nm)])
        e = jnp.einsum("htvk,v->htk", self.Pfr, wl), jnp.einsum("htvk,v->htk", self.Pfi, wl)
        B = jax.vmap(jax.vmap(lambda a, b: self._cov(a, b, self.Qr, self.Qi)))(*e)        # (3, memory, k, p)
        B = jnp.stack([B[0], (1 - lat) * B[1] + lat * B[2]]).transpose(0, 2, 1, 3).reshape(2 * self.k, self.nm * self.p)
        K = jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(Cyy, lower=True), B.T).T
        return K, jnp.sqrt(jnp.maximum(jnp.tile(self.var_modes_unit * wl.sum(), 2) - (K * B).sum(1), 0.0))

    def physical(self, w, lat):
        """r0, mean wind vector, mean wind speed (5/3 moment), read noise, latency."""
        wl = w[:self.nv]
        tot = jnp.maximum(wl.sum(), 1e-3)
        v = _mm(wl, self.winds) / tot
        return jnp.stack([NOMINAL["r0"] * tot ** -0.6, v[0], v[1], (wl @ self.speed53 / tot) ** 0.6, NOMINAL["noise"] * jnp.sqrt(w[self.nv]), lat])


def true_params(env, inst):
    """The same quantities of a hidden instance (scoring only)."""
    v53 = jnp.hypot(inst.vx, inst.vy) ** (5 / 3)
    lat = inst.latency if env.role == "plant" else jnp.float32(0.0)
    return jnp.stack([inst.r0, inst.frac @ inst.vx, inst.frac @ inst.vy, (inst.frac @ v53) ** 0.6, inst.noise, lat])


def _on_hit(fresh, chunk):
    """fresh(args) where hit, else args["old"]; under vmap the work is skipped unless some member of the batch is due."""
    @jax.custom_batching.custom_vmap
    def f(hit, args):
        return jax.lax.cond(hit, fresh, lambda a: a["old"], args)

    @f.def_vmap
    def rule(n, batched, hit, args):
        full = lambda b, x: x if b else jnp.broadcast_to(x, (n,) + jnp.shape(x))      # noqa: E731
        hit, args = jax.tree.map(full, tuple(batched), (hit, args))

        def go(a):
            new = map_batched(fresh, a, chunk)
            return jax.tree.map(lambda x, y: jnp.where(hit.reshape((n,) + (1,) * (x.ndim - 1)), x, y), new, a["old"])
        out = jax.lax.cond(hit.any(), go, lambda a: a["old"], args)
        return out, jax.tree.map(lambda _: True, out)
    return f


def make_estimator(env, params=None, fits=(50, 100, 200, 400, 700), chunk=64, **model_options):
    """`env` gives the calibration only.  params: twin parameters; the prior centres are built in, so None is the only choice."""
    from physical_gym.assim import BeliefEstimator
    if params is not None:
        raise ValueError("the twin's prior centres are fixed (estimator.py); pass None")
    mod = Model(env, **model_options)
    k0, sd0 = jax.jit(mod.gain)(mod.w0, jnp.float32(0.0))
    lags, mem, lmem = jnp.asarray(LAGS), jnp.asarray(mod.memory), jnp.asarray(mod.lat_memory)
    fits = tuple(int(q) for q in fits if q <= env.T)                                      # fits after the end of the episode never happen
    fits_, span = jnp.asarray(fits, jnp.int32), max(fits, default=1)                      # frames kept for the fit
    from .env import AdaptiveOpticsEnv
    twin = AdaptiveOpticsEnv(role="twin", n_modes=env.n_modes, episode_frames=env.T)      # same model for reconstruction, planning and gradients
    to_cmd = jnp.asarray((np.eye(60) if env.n_modes is None else mod.V).T, jnp.float32)
    psd = jnp.asarray(mod.param_sd)

    def fresh(a):
        """Lagged products y(t) y(t - tau)^T of the whitened slopes over the frames so far, made only when a fit is due: keeping running
        sums would write five p x p matrices per environment in every frame."""
        n = jnp.arange(span)
        yw = _mm(a["rec"][0] - a["lat"] * a["rec"][1], mod.Wh)                             # frame n + 1 in row n
        lag = lambda tau: jnp.where(((n + 1 <= a["t"]) & (n + 1 > tau + 12))[:, None], jnp.roll(yw, tau, 0), 0.0)      # noqa: E731
        R = jnp.stack([_mm(yw.T, lag(int(tau))) for tau in LAGS])
        w = mod.fit(R, a["count"])
        K, sd = mod.gain(w, a["lat"])
        ok = jnp.isfinite(w).all() & jnp.isfinite(K).all() & jnp.isfinite(sd).all()          # a failed factorisation keeps the previous fit
        return jax.tree.map(lambda x, y: jnp.where(ok, x, y), dict(w=w, K=K, sd=sd), a["old"])
    refit = _on_hit(fresh, chunk)

    class AOEstimator(BeliefEstimator):
        dt_s = 1.0 / FS
        fields = _dataclass_fields(mod.k, env.n_modes is not None)
        model = mod

        def init(self, key, params, context=None):
            z = jnp.zeros
            return dict(t=z((), jnp.int32), y0=z((mod.hist, mod.p)), dd=z((mod.hist, mod.p)), rec=z((2, span, mod.p)), num=z(()), den=z(()), lat=z(()),
                        fit=dict(w=mod.w0, K=k0, sd=sd0), mean=z(2 * mod.k), c=z(env.act_dim), c1=z(env.act_dim))

        def records(self, obs, t, params):
            return obs

        def predict(self, belief, applied_actions, t_next, key, params):
            return belief                                                                 # the forecast is part of the gain; the command arrives with the records

        def update(self, s, obs, key, params):
            r, c, c1 = env.split_obs(obs)
            t = s["t"] + 1
            y0, dd = r - _mm(c, mod.D), _mm(c1 - c, mod.D)                                # r = y + D [(1 - latency) c + latency c1]
            H0, Hd = jnp.concatenate([y0[None], s["y0"][:-1]]), jnp.concatenate([dd[None], s["dd"][:-1]])
            full = t > int(mod.lat_memory[-1]) + 1

            def err(H):                                                                   # whitened one-frame prediction error of this frame
                return jnp.where(full, _mm(H[0] - _mm(H[1 + lmem].ravel(), mod.Kn), mod.Wn), _mm(H[0] - _mm(H[1], mod.K1), mod.W1))
            a, b = err(H0), err(Hd)
            on = (t >= 2).astype(jnp.float32)
            num, den = s["num"] + on * (a @ b), s["den"] + on * (b @ b)
            lat = jnp.clip(num / jnp.maximum(den, 1e-3), 0.0, 1.0) * (t >= 3)
            hist = H0 - lat * Hd
            rec = s["rec"].at[:, (t - 1) % span].set(jnp.stack([y0, dd]))
            count = jnp.maximum(t - lags - 12, 0).astype(jnp.float32)
            hit = (t == fits_).any()
            # the atmosphere does not depend on the commands: for gradients the fit is a constant.  Otherwise a read noise fitted to exactly 0 (sqrt in `physical`) makes them NaN
            fit = jax.lax.stop_gradient(refit(hit, jax.lax.stop_gradient(dict(rec=rec, t=t, count=count, lat=lat, old=s["fit"]))))
            m = jnp.minimum(mem, t - 1)                                                   # before the memory is full, repeat the oldest frame
            mean = _mm(fit["K"], hist[m].ravel())
            s = dict(t=t, y0=H0, dd=Hd, rec=rec, num=num, den=den, lat=lat, fit=fit, mean=mean, c=c, c1=c1)
            return s, {"refit": hit, "latency": lat}

        def summary(self, s):
            stage = (s["t"] >= fits_).sum()
            # latency: its own least squares (at most the width of U(0, 1)) and the error of the prediction model, seen on twin draws
            sd = psd[stage].at[5].set(jnp.sqrt(psd[stage, 5] ** 2 + 1.0 / jnp.maximum(s["den"], 12.0)))
            return {"mean": jnp.concatenate([s["mean"], mod.physical(s["fit"]["w"], s["lat"])]), "std": jnp.concatenate([s["fit"]["sd"], sd])}

        def ensemble(self, s, key, n):
            """n states of the twin environment drawn from the belief: winds from the fitted bank, then the plane waves of a prior sample path
            corrected by the difference between the recorded and the simulated slopes (conditional simulation, exact for the drawn winds)."""
            y = (s["y0"] - s["lat"] * s["dd"])[mem]
            c, c1 = _mm(s["c"], to_cmd), _mm(s["c1"], to_cmd)
            return map_batched(lambda k: twin_sample(twin, mod, s["fit"]["w"], y, c, c1, s["t"] - 1, k), jax.random.split(key, n), chunk)
    return AOEstimator()


def twin_sample(twin, mod, w, y, c, c1, t, key):
    """One state of the twin drawn from the belief."""
    from .env import AOState, TwinInstance
    k = jax.random.split(key, 8)
    wl = w[:mod.nv]
    pick = jax.random.categorical(k[0], jnp.log(wl + 1e-12), shape=(3,))
    v = mod.winds[pick] * (1 + 0.1 * jax.random.normal(k[1], (3, 1)))                     # within a cell of the bank
    inst = TwinInstance(r0=NOMINAL["r0"] * jnp.maximum(wl.sum(), 1e-3) ** -0.6, L0=jnp.float32(NOMINAL["L0"]), frac=jnp.full(3, 1 / 3, jnp.float32), vx=v[:, 0], vy=v[:, 1],
                        gam=jnp.full(3, GAM, jnp.float32), pw=jnp.float32(PW), noise=NOMINAL["noise"] * jnp.sqrt(jnp.maximum(w[mod.nv], 0.3)),
                        slow_sd=SLOW_SD * jnp.sqrt(w[mod.nv + 1]), slow_rate=jnp.float32(SLOW_RATE))
    # a prior sample path of the twin over the memory, and its slopes
    turb = jax.random.normal(k[2], (2, 2, 3, mod.Sr.shape[1])), jax.random.normal(k[3], (mod.M.shape[1],))
    l, th, sd = twin._twin_layers(inst)
    slopes = lambda q: _mm(mod.Sr, (q[0][0, 0] * sd).sum(0)) + _mm(mod.Si, (q[0][1, 0] * sd).sum(0)) + inst.slow_sd * _mm(mod.M, q[1])      # noqa: E731

    def adv(q, kk):
        return twin._twin_advance(inst, q, kk), slopes(q)
    m = int(mod.memory[-1])
    turb, path = jax.lax.scan(adv, turb, jax.random.split(k[4], m))
    path = jnp.concatenate([path, slopes(turb)[None]])[m - jnp.asarray(mod.memory)]
    path = path + inst.noise * _mm(jax.random.normal(k[5], (mod.nm, mod.M.shape[1])), mod.M.T)
    # covariances of the state now, and of the recorded slopes with each other
    r = jnp.exp(-inst.slow_rate / FS)

    def cross(lag):
        e, cs, sn = jnp.exp(-l * lag), jnp.cos(th * lag), jnp.sin(th * lag)
        g = jnp.stack([e * (1 + l * lag), -e * l * lag])[:, :, None] * sd[None, :, None]      # value and rate against the value `lag` frames ago
        a, b = cs[:, None] * mod.Sr - sn[:, None] * mod.Si, sn[:, None] * mod.Sr + cs[:, None] * mod.Si      # (3, p, K)
        return jnp.stack([g * a, g * b]).transpose(0, 1, 2, 4, 3), inst.slow_sd * r ** lag * mod.M.T
    X = [cross(int(q)) for q in mod.memory]

    def cyy(tau):
        d = sd ** 2 * (1 + l * tau) * jnp.exp(-l * tau)
        return mod._cov((d * jnp.cos(th * tau)).sum(0), -(d * jnp.sin(th * tau)).sum(0), mod.Sr, mod.Si) + inst.slow_sd ** 2 * r ** tau * _mm(mod.M, mod.M.T)
    bl = {int(q): cyy(float(q)) for q in np.unique(np.abs(mod.memory[:, None] - mod.memory[None]))}
    L = mod.memory
    Cyy = jnp.block([[(bl[int(b - a)] if b >= a else bl[int(a - b)].T) + (inst.noise ** 2 * mod.MM if a == b else 0.0) for b in L] for a in L])
    # before the memory is full the older rows of y are padding, not readings: they must not correct the sample
    there = jnp.asarray(L) <= t
    pair = jnp.repeat(there, mod.p)[:, None] & jnp.repeat(there, mod.p)[None]
    Cyy, y = jnp.where(pair, Cyy, jnp.eye(Cyy.shape[0], dtype=Cyy.dtype)), jnp.where(there[:, None], y, path)
    z = jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(Cyy, lower=True), (y - path).ravel()).reshape(mod.nm, mod.p)
    x = turb[0] + sum(_mm(X[i][0], z[i]) for i in range(mod.nm))
    slow = turb[1] + sum(_mm(X[i][1], z[i]) for i in range(mod.nm))
    q = (x, slow)
    s, var, st = twin._measure(inst, q, None, c)
    return AOState(jnp.asarray(t, jnp.int32), inst, q, c, c1, s, var, st)


# Numbers of the estimator by version of the environment; the constructor argument `estimator_settings` picks one.  A released row is never edited.
#   prior      strength per speed (all directions together), read noise, slow error, in units of the nominal values
#   memory     [frames back] of the reconstruction;  ridge: pull of the fit to the prior.  "modes" = modal versions (set with 14 modes)
#   param_sd   rms error of r0, wind x, wind y, wind speed, read noise, latency on twin draws after 0, 50, 100, 200, 400, 700 frames
#
# v1: prior = means over the twin's own instance distribution; memory and ridge chosen on twin episodes by a rule fixed before the run
#.  14 modes do not identify the atmosphere: the choice is to stay at the prior.
SETTINGS = {
    "v1": dict(prior=((0.0, 0.1203, 0.1931, 0.2592, 0.1447, 0.1663, 0.0319, 0.0386, 0.0458, 0.0529), 1.3339, 1.1233),
               full=dict(memory=(0, 1, 2, 3, 4, 6, 9, 14), ridge=0.3,
                         param_sd=np.array([[0.0298, 4.0999, 4.4165, 2.417, 0.0119, 0.0232], [0.0162, 1.9505, 1.7445, 5.5755, 0.0115, 0.0441], [0.0142, 1.6568, 1.6153, 3.1938, 0.0102, 0.0638],
                                     [0.0123, 1.3265, 1.5649, 2.7322, 0.0098, 0.0805], [0.0107, 1.1073, 1.2767, 2.3484, 0.0095, 0.092], [0.0101, 1.0231, 1.119, 2.0694, 0.0091, 0.0978]], np.float32)),
               modes=dict(memory=(0, 1, 2, 3, 4, 6, 9, 14), ridge=3e4,
                          param_sd=np.array([[0.0298, 4.0999, 4.4165, 2.417, 0.0119, 0.0297], [0.0297, 4.0994, 4.4161, 2.4164, 0.0119, 0.0509], [0.0297, 4.0989, 4.4155, 2.416, 0.0119, 0.0779],
                                     [0.0297, 4.0991, 4.4157, 2.4164, 0.0119, 0.104], [0.0297, 4.0991, 4.4157, 2.4166, 0.0119, 0.1224], [0.0297, 4.0991, 4.4156, 2.4164, 0.0119, 0.1322]], np.float32)))}

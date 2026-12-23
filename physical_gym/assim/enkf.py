# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Ensemble Kalman filter with delayed, out-of-order and missing records.

Members are full twin states, forecast with the twin's own step. A record measured ``l`` steps ago is
compared with what each member read ``l`` steps ago: the belief stores the last ``max_lag`` predicted
readings of every member, and the analysis updates the present state and that stored history together
through their sample covariance (asynchronous ensemble filtering, Sakov, Evensen & Bertino 2010). For
linear dynamics this is the Kalman filter on the state augmented by its past readings.

Analysis schemes
  "stochastic"  perturbed observations (Evensen 1994; Burgers, van Leeuwen & Evensen 1998), all records
                at once; the linear system is solved in observation or ensemble space, whichever is smaller
  "serial"      deterministic square-root filter, one record after another (Whitaker & Hamill 2002);
                its mean and covariance are exact given the prior sample moments
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ..core.env import tree_where
from ..core.twin import _split_time_f32
from .protocol import BeliefEstimator, TwinModel, resample, usable


class EnsembleBelief(NamedTuple):
    """Belief of the ensemble Kalman filter: twin states and the readings they predicted lately."""
    ensemble: Any            # twin states, leading axis E
    past: jax.Array          # [E, max_lag, S] predicted readings 1..max_lag steps ago
    t: jax.Array             # s, high part
    t_lo: jax.Array          # s, low part


def _taper_between_sensors(taper):
    """[S, S] factor on the reading predicted for sensor q when sensor s is assimilated: the smallest ratio
    taper[i, s] / taper[i, q], at most 1, over the variables i that q moves. A later record of q then cannot
    carry s to a variable from which s is excluded; with equal factors for all sensors it is 1."""
    q, s = taper[:, :, None], taper[:, None, :]
    return jnp.where(q > 0, jnp.minimum(s / jnp.where(q > 0, q, 1.0), 1.0), 1.0).min(0)


class EnKF(BeliefEstimator):
    """model: TwinModel; records_fn(obs, t, params) -> ObsBatch.

    max_lag    longest measurement delay (control steps) that is assimilated at its own time
    inflation  factor on the prior anomalies (1 = none)
    taper      optional [n, S] factors in [0, 1] on the gain of variable i for sensor s. 0: sensor s does not
               move variable i, neither directly nor through the readings predicted for another sensor
    """

    def __init__(self, model: TwinModel, params, records_fn, dt_s: float, members: int = 64, max_lag: int = 0,
                 analysis: str = "stochastic", inflation: float = 1.0, taper=None, validate_fn=None):
        if int(members) < 2:
            raise ValueError("members must be at least 2")
        if analysis not in ("stochastic", "serial"):
            raise ValueError(analysis)
        self.model, self.params, self.records_fn, self.dt_s = model, params, records_fn, float(dt_s)
        self.members, self.max_lag, self.analysis = int(members), int(max_lag), analysis
        self.inflation, self.validate_fn = float(inflation), validate_fn
        self.taper = None if taper is None else jnp.asarray(taper, jnp.float32)
        self.taper_read = None if taper is None else _taper_between_sensors(self.taper)
        self.fields = tuple(model.fields)

    # ---- protocol
    def records(self, obs, t, params):
        return self.records_fn(obs, t, params)

    def init(self, key, params, context=None):
        x = jax.vmap(lambda k: self.model.init(k, params, context))(jax.random.split(key, self.members))
        y = self._read(x, params)
        past = jnp.broadcast_to(y[:, None], (self.members, self.max_lag, self.model.n_sensors))
        return EnsembleBelief(x, past, jnp.float32(0.0), jnp.float32(0.0))

    def _read(self, x, params):
        return jax.vmap(lambda s: self.model.sensors(s, params))(x)

    def project(self, state, params):
        return self.model.sensors(state, params)

    def predict(self, belief, applied_actions, t_next, key, params):
        past = belief.past
        if self.max_lag:
            past = jnp.concatenate([self._read(belief.ensemble, params)[:, None], past[:, :-1]], 1)
        v = jax.eval_shape(jax.vmap(self.model.vec), belief.ensemble)
        w = jax.random.normal(key, (self.members, self.model.n_w), v.dtype)
        x = jax.vmap(lambda s, wi: self.model.step(s, applied_actions, wi, params))(belief.ensemble, w)
        return EnsembleBelief(x, past, *_split_time_f32(t_next))

    def update(self, prior, observed, key, params):
        m, E, L, S = self.model, self.members, self.max_lag, self.model.n_sensors
        ok, lag, sid, y, r = usable(observed, (prior.t, prior.t_lo), self.dt_s, L, S)
        X = jax.vmap(m.vec)(prior.ensemble)
        n, dt = X.shape[1], X.dtype
        H = jnp.concatenate([self._read(prior.ensemble, params)[:, None], prior.past], 1).astype(dt)   # [E, L+1, S]
        cols = lag * S + sid
        Yr = H.reshape(E, -1)
        ok = ok & jnp.all(jnp.isfinite(Yr), 0)[cols]
        Z = jnp.concatenate([X, jnp.where(jnp.isfinite(Yr), Yr, 0.0)], 1)                     # joint vector
        zm = Z.mean(0)
        A = (Z - zm) * self.inflation
        y, r = y.astype(dt), r.astype(dt)
        taper = None
        if self.taper is not None:
            taper = jnp.concatenate([self.taper[:, sid].T, jnp.tile(self.taper_read[:, sid].T, (1, L + 1))], 1).astype(dt)   # [M, nz]
        Ay0 = A[:, n + cols]
        nis = jnp.where(ok, (y - zm[n + cols]) ** 2 / ((Ay0**2).sum(0) / (E - 1) + r), 0.0)
        if self.analysis == "stochastic":
            Za = self._stochastic(zm, A, n + cols, y, r, ok, key, taper)
        else:
            Za = self._serial(zm, A, n + cols, y, r, ok, taper)
        any_ok = jnp.any(ok)
        x = tree_where(any_ok, jax.vmap(m.set)(prior.ensemble, Za[:, :n]), prior.ensemble)
        past = jnp.where(any_ok, Za[:, n + S:].reshape(E, L, S).astype(prior.past.dtype), prior.past)
        used = ok.sum()
        stats = {"n_used": used, "n_dropped": observed.valid.sum() - used,
                 "nis": nis.sum() / jnp.maximum(used, 1)}      # mean normalised innovation squared, about 1 if consistent
        return EnsembleBelief(x, past, prior.t, prior.t_lo), dict(stats, **self.validate(x, params))

    def _stochastic(self, zm, A, cols, y, r, ok, key, taper):
        E, M = A.shape[0], cols.shape[0]
        c = 1.0 / jnp.sqrt(jnp.asarray(E - 1, A.dtype))
        w = jnp.where(ok, 1.0 / jnp.sqrt(r), 0.0)
        eps = jax.random.normal(key, (E, M), A.dtype)
        eps = eps - eps.mean(0)                                                             # keeps the mean update exact
        Ay = A[:, cols]
        D = (y - zm[cols] - Ay) * w + jnp.where(ok, eps, 0.0)                               # whitened innovations
        Sy = Ay * w * c                                                                     # [E, M]
        if taper is None and E < M:
            G = jnp.linalg.cholesky(jnp.eye(E, dtype=A.dtype) + Sy @ Sy.T)
            inc = (D @ Sy.T) @ jax.scipy.linalg.cho_solve((G, True), A * c)
        else:
            G = jnp.linalg.cholesky(jnp.eye(M, dtype=A.dtype) + Sy.T @ Sy)
            Czy = Sy.T @ (A * c)                                                            # [M, nz]
            if taper is None:
                inc = jax.scipy.linalg.cho_solve((G, True), D.T).T @ Czy
            else:                                       # on the gain: after the solve, which mixes the sensors
                inc = D @ (jax.scipy.linalg.cho_solve((G, True), Czy) * taper)
        return zm + A + inc

    def _serial(self, zm, A, cols, y, r, ok, taper):
        E = A.shape[0]

        def one(c, rec):
            zm, A = c
            col, yi, ri, oki, tap = rec
            dv = A[:, col]
            cvv = dv @ dv / (E - 1)
            K = (dv @ A) / (E - 1) / (cvv + ri) * tap
            alpha = 1.0 / (1.0 + jnp.sqrt(ri / (cvv + ri)))
            zm1 = zm + K * (yi - zm[col])
            A1 = A - alpha * dv[:, None] * K[None]
            return (jnp.where(oki, zm1, zm), jnp.where(oki, A1, A)), None

        tap = jnp.ones((cols.shape[0], 1), A.dtype) if taper is None else taper
        (zm, A), _ = jax.lax.scan(one, (zm, A), (cols, y, r, ok, tap))
        return zm + A

    def validate(self, state, params):
        if self.validate_fn is None:
            return {}
        f = jax.vmap(lambda s: self.validate_fn(s, params))(state)
        return {k: jnp.mean(jnp.asarray(v, jnp.float32)) for k, v in f.items()}

    def summary(self, belief):
        q = jax.vmap(lambda s: self.model.report_of(s, self.params))(belief.ensemble)
        return {"mean": q.mean(0), "std": q.std(0, ddof=1), "ensemble": q}

    def ensemble(self, belief, key, n):
        return resample(belief.ensemble, key, n)

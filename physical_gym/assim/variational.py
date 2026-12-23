# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Fixed-window variational reconstruction (weak-constraint 4D-Var, moving-horizon form).

At every decision the last ``window`` control steps are re-estimated from all records that have arrived:

    J(z, w) = 1/2 |z|^2 + 1/2 sum_j |w_j|^2 + 1/2 sum_{j,s} (y_js - h_s(x_j))^2 / r_js
    x_0 = xb + Lb z,    x_{j+1} = step(x_j, a_j, w_j)

(xb, Lb Lb^T) summarises everything before the window: it is carried forward by the extended Kalman filter
as the window slides (the arrival cost of moving-horizon estimation), so on a linear-Gaussian problem the
result is the exact posterior. A late or reordered record goes to the slot of the time it was measured.

Minimisation: Gauss-Newton with step halving. solver="dense" forms the Jacobian in forward mode (small
problems); solver="adjoint" is matrix-free, with tangent and adjoint runs of the twin inside conjugate
gradients (incremental 4D-Var, Courtier, Thepaut & Hollingsworth 1994), for large state or long windows.
The posterior covariance of the present state is the Gauss-Newton one, at the last linearisation.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg

from ..core.env import tree_where
from ..core.twin import _split_time_f32
from .ekf import gaussian_sample, gaussian_summary, kalman_update, linear_step, psd_factor
from .protocol import BeliefEstimator, TwinModel, usable


class WindowBelief(NamedTuple):
    """Belief of the variational estimator over its window of recent records."""
    xb: Any                  # background at the window start, given the records before it
    Pb: jax.Array            # [n, n]
    actions: Any             # leading axis W; action j leads from slot j to slot j + 1
    y: jax.Array             # [W+1, S]
    r: jax.Array             # [W+1, S]
    ok: jax.Array            # [W+1, S]
    m: jax.Array             # slot of the present (0..W)
    x: Any                   # analysis at the present
    P: jax.Array             # its covariance
    t: jax.Array             # s, high part
    t_lo: jax.Array          # s, low part


class Variational(BeliefEstimator):
    """window: control steps re-estimated (also the longest usable delay). iterations: Gauss-Newton
    steps per analysis. action_example: an action pytree (shapes only)."""

    def __init__(self, model: TwinModel, params, records_fn, dt_s: float, window: int, action_example,
                 iterations: int = 2, solver: str = "dense", cg_iterations: int = 50):
        if model.mean_prior is None:
            raise ValueError("the variational method needs TwinModel.mean_prior")
        if solver not in ("dense", "adjoint"):
            raise ValueError(solver)
        self.model, self.params, self.records_fn, self.dt_s = model, params, records_fn, float(dt_s)
        self.window, self.iterations, self.solver = int(window), int(iterations), solver
        self.cg_iterations, self.fields = int(cg_iterations), tuple(model.fields)
        self._a0 = jax.tree.map(lambda a: jnp.zeros((self.window,) + jnp.shape(a), jnp.asarray(a).dtype), action_example)

    def records(self, obs, t, params):
        return self.records_fn(obs, t, params)

    def project(self, state, params):
        return self.model.sensors(state, params)

    def init(self, key, params, context=None):
        x, P = self.model.mean_prior(params, context)
        sh = (self.window + 1, self.model.n_sensors)
        return WindowBelief(x, P, self._a0, jnp.zeros(sh, P.dtype), jnp.ones(sh, P.dtype), jnp.zeros(sh, bool),
                            jnp.int32(0), x, P, jnp.float32(0.0), jnp.float32(0.0))

    # ---- sliding
    def _slide(self, b, params):
        """Absorb slot 0 into the background and advance it one step."""
        m, z = self.model, jnp.zeros(b.Pb.shape[0], b.Pb.dtype)
        h0 = m.sensors(b.xb, params)
        H = jax.jacfwd(lambda d: m.sensors(m.move(b.xb, d), params))(z)
        ok = b.ok[0] & jnp.isfinite(h0)
        d, P = kalman_update(b.Pb, jnp.where(ok[:, None], H, 0.0), jnp.where(ok, b.y[0] - h0, 0.0), b.r[0], ok)
        x, F, G = linear_step(m, m.move(b.xb, d), jax.tree.map(lambda a: a[0], b.actions), params)
        P = F @ P @ F.T + G @ G.T
        roll = lambda a: jnp.concatenate([a[1:], a[-1:]])
        return b._replace(xb=x, Pb=0.5 * (P + P.T), actions=jax.tree.map(roll, b.actions), y=roll(b.y), r=roll(b.r),
                          ok=roll(b.ok), m=b.m - 1)

    def predict(self, belief, applied_actions, t_next, key, params):
        b = tree_where(belief.m >= self.window, self._slide(belief, params), belief)
        acts = jax.tree.map(lambda s, a: s.at[b.m].set(jnp.asarray(a, s.dtype)), b.actions, applied_actions)
        x = self.model.step(b.x, applied_actions, jnp.zeros(self.model.n_w, b.P.dtype), params)
        t, t_lo = _split_time_f32(t_next)
        return b._replace(actions=acts, ok=b.ok.at[b.m + 1].set(False), m=b.m + 1, x=x, t=t, t_lo=t_lo)

    # ---- analysis
    def _run(self, b, u, params):
        """Control vector -> (whitened predicted readings, present state)."""
        md, n, dt = self.model, b.Pb.shape[0], b.Pb.dtype
        w = u[n:].reshape(self.window, md.n_w)
        x0 = md.move(b.xb, psd_factor(b.Pb) @ u[:n])
        scale = jnp.where(b.ok, 1.0 / jnp.sqrt(b.r), 0.0)

        def body(x, inp):
            j, a, wj = inp
            x = tree_where(j < b.m, md.step(x, a, wj, params), x)
            return x, md.sensors(x, params)
        x, ys = jax.lax.scan(body, x0, (jnp.arange(self.window), b.actions, w))
        ys = jnp.concatenate([md.sensors(x0, params)[None], ys]).astype(dt)
        return (jnp.where(b.ok, ys, 0.0) * scale).ravel(), x

    def _solve(self, b, params):
        md, n, dt = self.model, b.Pb.shape[0], b.Pb.dtype
        nu = n + self.window * md.n_w
        yw = (jnp.where(b.ok, b.y, 0.0) * jnp.where(b.ok, 1.0 / jnp.sqrt(b.r), 0.0)).ravel()
        eye = jnp.eye(nu, dtype=dt)

        def cost(u):
            c = 0.5 * jnp.sum((yw - self._run(b, u, params)[0]) ** 2) + 0.5 * u @ u
            return jnp.where(jnp.isfinite(c), c, jnp.inf)

        def newton(u, last):
            """One Gauss-Newton step; on the last one also the covariance of the present state."""
            hx, x = self._run(b, u, params)
            f = lambda v: (lambda o: (o[0], md.diff(o[1], x)))(self._run(b, v, params))
            if self.solver == "dense":
                J, D = jax.jacfwd(f)(u)
                c = jnp.linalg.cholesky(eye + J.T @ J)
                du = jax.scipy.linalg.cho_solve((c, True), J.T @ (yw - hx) - u)
                P = None
                if last:
                    T = jax.scipy.linalg.solve_triangular(c, D.T, lower=True)
                    P = T.T @ T
            else:
                _, jvp = jax.linearize(f, u)
                vjp = jax.linear_transpose(jvp, u)
                zx = jnp.zeros(n, dt)
                A = lambda v: v + vjp((jvp(v)[0], zx))[0]
                sol = lambda q: cg(A, q, tol=1e-10 if dt == jnp.float64 else 1e-6, maxiter=self.cg_iterations)[0]
                du = sol(vjp((yw - hx, zx))[0] - u)
                P = None
                if last:
                    Dt = jax.vmap(lambda e: vjp((jnp.zeros_like(hx), e))[0])(jnp.eye(n, dtype=dt))   # D^T, rows
                    P = Dt @ jax.vmap(sol)(Dt).T
            alphas = jnp.array([1.0, 0.5, 0.25, 0.0], dt)
            cs = jax.vmap(lambda al: cost(u + al * du))(alphas)
            return u + alphas[jnp.argmin(cs)] * du, P, cs.min()

        u = jnp.zeros(nu, dt)
        for i in range(self.iterations):
            u, P, c = newton(u, i == self.iterations - 1)
        return self._run(b, u, params)[1], 0.5 * (P + P.T), c

    def update(self, prior, observed, key, params):
        ok, lag, sid, y, r = usable(observed, (prior.t, prior.t_lo), self.dt_s, self.window, self.model.n_sensors)
        slot = prior.m - lag
        ok = ok & (slot >= 0)
        s = jnp.where(ok, slot, self.window + 1)                     # out of range = dropped by the scatter
        put = lambda a, v: a.at[s, sid].set(v.astype(a.dtype), mode="drop")
        b = prior._replace(y=put(prior.y, y), r=put(prior.r, r), ok=put(prior.ok, ok))
        x, P, c = self._solve(b, params)
        used, nobs = ok.sum(), b.ok.sum()
        stats = {"n_used": used, "n_dropped": observed.valid.sum() - used,
                 "nis": 2.0 * c / jnp.maximum(nobs, 1)}              # 2 J / number of records, about 1 if consistent
        return b._replace(x=x, P=P), stats

    def summary(self, belief):
        return gaussian_summary(self.model, belief.x, belief.P, self.params)

    def ensemble(self, belief, key, n):
        return gaussian_sample(self.model, belief.x, belief.P, key, n)

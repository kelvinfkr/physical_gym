# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Iterative LQR with action bounds (box-DDP) for one problem instance; map it over a batch with vmap.

References (equation numbers of the papers):

[1] "Control-Limited Differential Dynamic Programming", ICRA 2014.
    Q expansion Eq. 4 without the second derivatives of the dynamics (that is iLQR), box-constrained step
    Eq. 11, zero feedback rows for clamped actions (Section III-C2).
[2] "Synthesis and Stabilization of Complex Behaviors through Online Trajectory
    Optimization", IROS 2012. State regularisation Eq. 10, value update Eq. 11, line search Eq. 12-13,
    regularisation schedule Section II-F (mu_min = 1e-6, Delta_0 = 2).

Differences: the line search tries all step sizes in parallel and keeps the lowest cost that passes Eq. 13; a failed
iteration raises mu and keeps the trajectory instead of restarting the backward pass; the Hessian of
the stage cost is projected on the positive semidefinite cone, so Q_uu is positive definite for every mu > 0.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .boxqp import box_qp
from .problem import Problem, split_state
sym = lambda m: 0.5 * (m + jnp.swapaxes(m, -1, -2))


class ILQRSolution(NamedTuple):
    us: jax.Array      # [K, d]
    zs: jax.Array      # [K + 1, n] float part of the nominal states
    gains: jax.Array   # [K, d, n]
    cost: jax.Array
    cost0: jax.Array   # cost of the starting plan
    mu: jax.Array
    steps: jax.Array   # accepted iterations


def psd(H, floor: float = 0.0):
    w, v = jnp.linalg.eigh(sym(H))
    return (v * jnp.maximum(w, floor)) @ v.T


def make_ilqr(prob: Problem, hold: int = 1, iterations: int = 10, u_reg: float = 1e-6, mu0: float = 1e-6,
              c1: float = 1e-4, step_sizes: int = 8, hessian: str = "psd", with_gains: bool = True):
    """-> solve(x0, p, us) -> ILQRSolution. One decision is held for ``hold`` control steps. ``with_gains=False`` skips
    the last backward pass, which costs one iteration."""
    alphas = 0.5 ** jnp.arange(step_sizes)

    def stage(x, u, p):
        def body(x, _):
            x, c = prob.step(x, u, p)
            return x, c
        x, c = jax.lax.scan(body, x, None, length=hold)
        return x, jnp.sum(c)

    def solve(x0, p, us) -> ILQRSolution:
        sp = split_state(x0)
        n, d = sp.size, prob.act_dim

        def rollout(us):
            def body(x, u):
                x2, c = stage(x, u, p)
                return x2, (sp.vec(x), sp.aux(x), c)
            xT, (zs, auxs, cs) = jax.lax.scan(body, x0, us)
            return (jnp.concatenate([zs, sp.vec(xT)[None]]), auxs, sp.aux(xT), jnp.sum(cs) + prob.final(xT, p))

        def stage_zu(zu, aux):
            x2, c = stage(sp.join(zu[:n], aux), zu[n:], p)
            return sp.vec(x2), c

        def derivs(z, u, aux):
            zu = jnp.concatenate([z, u])
            J, g = jax.jacfwd(stage_zu)(zu, aux)
            H = jax.hessian(lambda v: stage_zu(v, aux)[1])(zu)
            H = jnp.nan_to_num(sym(H))
            return jnp.nan_to_num(J), jnp.nan_to_num(g), psd(H) if hessian == "psd" else H

        def backward(J, g, H, us, VT, mu):
            Vz, Vzz = VT

            def back(V, s):
                Vz, Vzz = V
                J, g, H, u = s
                fz, fu = J[:, :n], J[:, n:]
                Qz, Qu = g[:n] + fz.T @ Vz, g[n:] + fu.T @ Vz
                Qzz = H[:n, :n] + fz.T @ Vzz @ fz
                Quz = H[n:, :n] + fu.T @ Vzz @ fz
                Quu = H[n:, n:] + fu.T @ Vzz @ fu
                Vm = Vzz + mu * jnp.eye(n)                                              # [2] Eq. 10
                Quur = sym(H[n:, n:] + fu.T @ Vm @ fu) + u_reg * jnp.eye(d)
                Quzr = H[n:, :n] + fu.T @ Vm @ fz
                k, free = box_qp(Quur, Qu, -1.0 - u, 1.0 - u, jnp.zeros(d))            # [1] Eq. 11
                f = free.astype(z_dtype)
                Hf = Quur * f[:, None] * f[None, :] + jnp.diag(1.0 - f)
                K = -jnp.linalg.solve(Hf, Quzr * f[:, None])
                Vz2 = Qz + K.T @ Quu @ k + K.T @ Qu + Quz.T @ k                        # [2] Eq. 11
                Vzz2 = sym(Qzz + K.T @ Quu @ K + K.T @ Quz + Quz.T @ K)
                return (Vz2, Vzz2), (k, K, k @ Qu, 0.5 * k @ Quu @ k)
            _, out = jax.lax.scan(back, (Vz, Vzz), (J, g, H, us), reverse=True)
            return out

        def forward(zs, us, ks, Ks, a):
            def body(x, s):
                z, u, k, K = s
                un = jnp.clip(u + a * k + K @ (sp.vec(x) - z), -1.0, 1.0)              # [2] Eq. 12
                x2, c = stage(x, un, p)
                return x2, (sp.vec(x), sp.aux(x), un, c)
            xT, (z2, aux2, u2, cs) = jax.lax.scan(body, x0, (zs[:-1], us, ks, Ks))
            return jnp.concatenate([z2, sp.vec(xT)[None]]), aux2, sp.aux(xT), u2, jnp.sum(cs) + prob.final(xT, p)

        z_dtype = sp.vec(x0).dtype

        def policy(us, zs, auxs, auxT, mu):
            J, g, H = jax.vmap(derivs)(zs[:-1], us, auxs)
            fT = lambda z: prob.final(sp.join(z, auxT), p)
            VT = jnp.nan_to_num(jax.grad(fT)(zs[-1])), psd(jnp.nan_to_num(jax.hessian(fT)(zs[-1])))
            return backward(J, g, H, us, VT, mu)

        def iteration(c, _):
            us, zs, auxs, auxT, cost, mu, dl, acc = c
            ks, Ks, d1, d2 = policy(us, zs, auxs, auxT, mu)
            z2, a2, aT2, u2, c2 = jax.vmap(lambda a: forward(zs, us, ks, Ks, a))(alphas)
            want = -(alphas * jnp.sum(d1) + alphas**2 * jnp.sum(d2))                   # [2] before Eq. 13
            ok = jnp.isfinite(c2) & (cost - c2 > c1 * want) & (c2 < cost)
            i = jnp.argmin(jnp.where(ok, c2, jnp.inf))
            good = jnp.any(ok)
            pick = lambda new, old: jax.tree.map(lambda x, y: jnp.where(good, x[i], y), new, old)
            up = jnp.maximum(2.0, dl * 2.0)                                            # [2] Section II-F
            dn = jnp.minimum(0.5, dl / 2.0)
            mu_dn = jnp.where(mu * dn > 1e-6, mu * dn, 0.0)
            easy = good & (i < 2)
            dl2 = jnp.where(easy, dn, up)
            mu2 = jnp.clip(jnp.where(easy, mu_dn, jnp.maximum(1e-6, mu * up)), 0.0, 1e10)
            return (pick(u2, us), pick(z2, zs), pick(a2, auxs), pick(aT2, auxT), pick(c2, cost), mu2, dl2,
                    acc + good), None

        zs, auxs, auxT, cost = rollout(us)
        cost = jnp.where(jnp.isfinite(cost), cost, 1e30)
        c = (us, zs, auxs, auxT, cost, jnp.asarray(mu0, z_dtype), jnp.asarray(1.0, z_dtype),
             jnp.int32(0))
        us, zs, auxs, auxT, cost1, mu, _, acc = jax.lax.scan(iteration, c, None, length=iterations)[0]
        # gains along the returned trajectory; those of the last iteration belong to the one before and, once no
        # further improvement is found, to a large regularisation
        gains = policy(us, zs, auxs, auxT, mu0)[1] if with_gains else jnp.zeros((us.shape[0], d, n), z_dtype)
        gains = jnp.where(jnp.all(jnp.isfinite(gains)), gains, 0.0)
        return ILQRSolution(us, zs, gains, cost1, cost, mu, acc)

    return solve

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Calibration of twin parameters on recorded plant data.

One plant instance:  minimise |r(theta)|^2 + |(theta - mu) / sd|^2 by Levenberg-Marquardt (``fit``), r = normalised
prediction errors; the Laplace covariance (J'J + S^-1)^-1 comes with it.

Many instances (every episode is another cell, another machine): theta_i ~ N(mu, S), S diagonal. ``fit_population``
alternates ``fit`` for every instance with the closed-form update of (mu, S) (expectation-maximisation with a Gaussian
approximation of each posterior). mu keeps a Gaussian prior and S an inverse-gamma prior centred on the registered spread,
so with little data the result stays near the registered prior and unobservable parameters do not move.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp


class Fit(NamedTuple):
    theta: jax.Array
    cov: jax.Array
    loss: jax.Array


def fit(residual: Callable, theta0, mu, sd, iterations: int = 12) -> Fit:
    """``residual(theta) -> [R]`` (sd-normalised, zeros where masked). Parameters with sd = 0 stay at mu."""
    free = sd > 0
    s = jnp.where(free, sd, 1.0)
    n = theta0.shape[0]
    f = lambda z: residual(jnp.where(free, mu + s * z, mu))              # z: prior-whitened parameters
    z0 = jnp.where(free, (theta0 - mu) / s, 0.0)

    def loss(z):
        r = f(z)
        return jnp.where(jnp.all(jnp.isfinite(r)), 0.5 * jnp.sum(r * r) + 0.5 * jnp.sum(z * z), 1e30)

    def body(c, _):
        z, val, lam = c
        r, J = f(z), jnp.nan_to_num(jax.jacfwd(f)(z)) * free
        A = J.T @ J + jnp.eye(n)
        g = J.T @ jnp.nan_to_num(r) + z
        steps = jnp.stack([lam * 0.1, lam, lam * 10.0, lam * 100.0])
        cand = jax.vmap(lambda m: z - jnp.linalg.solve(A + m * jnp.diag(jnp.diag(A)), g))(steps)
        cand = jnp.clip(cand, -6.0, 6.0)                                  # six prior sd: leaves no room for a runaway
        v = jax.vmap(loss)(cand)
        i = jnp.argmin(v)
        ok = v[i] < val
        return (jnp.where(ok, cand[i], z), jnp.where(ok, v[i], val), jnp.clip(jnp.where(ok, steps[i], lam * 100.0), 1e-6, 1e6)), None

    (z, val, _), _ = jax.lax.scan(body, (z0, loss(z0), jnp.asarray(1e-2, z0.dtype)), None, length=iterations)
    J = jnp.nan_to_num(jax.jacfwd(f)(z)) * free
    cov = jnp.linalg.inv(J.T @ J + jnp.eye(n)) * (s[:, None] * s[None, :]) * free[:, None] * free[None, :]
    return Fit(jnp.where(free, mu + s * z, mu), cov, val)


def fit_population(residual: Callable, data, weight, mu0, sd0, sd_mu, *, rounds: int = 6, iterations: int = 8,
                   prior_count: float = 4.0):
    """``residual(theta, record)``; ``data`` has a leading instance axis; ``weight [I]`` is 0 for padding.
    sd0: registered spread between instances; sd_mu: prior sd of the population centre (0: fixed).
    Returns (mu, sd, thetas, covs)."""
    many = jax.jit(jax.vmap(lambda rec, th, mu, sd: fit(lambda t: residual(t, rec), th, mu, sd, iterations),
                            in_axes=(0, 0, None, None)))
    free = sd_mu > 0
    mu, sd = mu0, sd0
    th = jnp.broadcast_to(mu0, (weight.shape[0], mu0.shape[0]))
    n = jnp.sum(weight)
    for _ in range(rounds):
        r = many(data, th, mu, sd)
        th, var = r.theta, jax.vmap(jnp.diag)(r.cov)
        w = weight[:, None]
        # centre: precision-weighted combination of the instances and the prior of the centre
        tau = jnp.where(sd > 0, n / jnp.maximum(sd, 1e-12) ** 2, 0.0)
        prior = jnp.where(free, 1.0 / jnp.where(free, sd_mu, 1.0) ** 2, 1.0)
        mean = jnp.sum(w * th, 0) / jnp.maximum(n, 1.0)
        mu = jnp.where(free, (tau * mean + prior * mu0) / (tau + prior), mu0)
        s2 = (jnp.sum(w * ((th - mu) ** 2 + var), 0) + prior_count * sd0**2) / (n + prior_count)
        sd = jnp.where(sd0 > 0, jnp.sqrt(s2), 0.0)
    return mu, sd, th, r.cov

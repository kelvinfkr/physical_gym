# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Moving turbulence of the adaptive optics twin by a network trained on its transport equation.

The twin carries three layers of turbulence. Each layer phi(r, t) drifts with its wind v and slowly forgets itself:

    d phi / dt  + v . grad phi  =  Lam zeta
    d zeta / dt + v . grad zeta = -Lam (phi + 2 zeta)  (+ random forcing),        Lam = gam |grad / 2 pi|^p

zeta is the second variable of the twin's smooth (Matern-3/2) memory. With gam = 0 this is pure frozen flow, d phi / dt + v . grad phi = 0.
The network stands for the part without the forcing. The forcing itself, the slow sensor error, the sensor, the mirror, the reward and
the draw of an episode are the code of the twin.

What is built in, for any weights:
  * superposition and translation: the equation is linear and the same everywhere, so its solution is a sum of plane waves, each multiplied
    by a 2 x 2 complex matrix G that depends on the wave only through two numbers, the angle  th = 2 pi k . v tau  by which it drifts and
    the memory  l = gam |k|^p tau  that it loses. The network learns G(th, l) and nothing else. Its error is therefore relative to the wave, for any
    strength of turbulence, and no controller can lead it to states it has not seen;
  * the initial value: G = 1 + th A + l B with networks A and B, so nothing changes for tau = 0.
Learned: A and B, from the residual of the equation for one wave, with the derivative in time taken by automatic differentiation and divided by
the size of the step, |th| + l, averaged over the range of angles and memories. This is not the error of the wavefront over the pupil, which is
measured separately. No step of the twin is used.

The mirror is not learned. In the twin its response is instantaneous and one frame late by construction (a matrix product), so there is no
equation to train on; the extra delay and the gain errors of the telescope are unknown to the twin and have no place here.

Nothing guarantees that a wave does not grow. Inside the range of the training the largest factor per frame is 1.0005 or less; outside it can be
2 and an episode diverges. `info["converged"]` is False when a wave leaves the range.

The twin takes this step in closed form (an exponential, a sine and a cosine). The network cannot be more accurate and is slower; it is
the example of a physics-informed network for a transport equation. Numbers: docs/envs/pinn.md.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...mbrl.common import adam_init, adam_update, mlp_init
from ..adaptive_optics import env as A
from .battery import exact

TH, L = 2.5, 0.6                                       # range of the training: four frames of the fastest wave of the twin (0.60 rad, 0.143 per frame)
M = np.array([[0.0, 1.0], [-1.0, -2.0]], np.float32)   # d(phi, zeta) = l M (phi, zeta)


class Sizes(NamedTuple):
    hidden: tuple = (32, 32)


# ---- network -----------------------------------------------------------------------------------------------------
def init(key, sizes: Sizes = Sizes()):
    return mlp_init(key, (2, *sizes.hidden, 16), out_scale=0.1)


@exact
def propagator(net, th, l):
    """G(th, l) as (real, imaginary), each [2, 2, ...] for angles and memories of shape [...]."""
    h = jnp.stack([th / TH, 2 * l / L - 1], -1)
    for p in net[:-1]:
        h = jnp.tanh(h @ p.w + p.b)
    h = jnp.moveaxis(h @ net[-1].w + net[-1].b, -1, 0).reshape((2, 2, 2, 2) + jnp.shape(th))      # [A | B, real | imaginary, 2, 2, ...]
    g = th * h[0] + l * h[1]
    return g[0] + jnp.eye(2, dtype=g.dtype).reshape((2, 2) + (1,) * jnp.ndim(th)), g[1]


@exact
def residual(net, th, l):
    """Residual of the equation along a wave's own time, d G / d tau - (i th + l M) G at tau = 1, over the size |th| + l of the change."""
    (re, im), (dre, dim) = jax.jvp(lambda s: propagator(net, s * th, s * l), (jnp.ones(()),), (jnp.ones(()),))
    m = jnp.asarray(M, re.dtype)
    mul = lambda g: l * jnp.einsum("ij,jk...->ik...", m, g)      # noqa: E731
    size = jnp.abs(th) + l + 1e-12
    return jnp.stack([dre - mul(re) + th * im, dim - mul(im) - th * re]) / size


def closed_form(th, l):
    """The twin's own step in the same form (for tests and errors; not used in training)."""
    e = jnp.exp(-l)
    d = jnp.stack([jnp.stack([e * (1 + l), e * l]), jnp.stack([-e * l, e * (1 - l)])])
    return d * jnp.cos(th), d * jnp.sin(th)


@exact
def apply_propagator(g, x):
    """x [2 (cos, sin), 2 (phi, zeta), ...] -> the same one step later: a + i b is multiplied by G."""
    re, im = g
    f = lambda q, y: jnp.einsum("ij...,j...->i...", q, y)      # noqa: E731
    return jnp.stack([f(re, x[0]) - f(im, x[1]), f(im, x[0]) + f(re, x[1])])


# ---- training ----------------------------------------------------------------------------------------------------
def points(key, n):
    """Half of the points fill the range, half crowd towards small steps, where most waves of the twin are."""
    k = jax.random.split(key, 3)
    s = jnp.where(jnp.arange(n) % 2 == 0, 1.0, jax.random.uniform(k[2], (n,)) ** 3)
    return s * TH * jax.random.uniform(k[0], (n,), minval=-1.0), s * L * jax.random.uniform(k[1], (n,))


def fit(iterations: int = 200_000, seed: int = 0, sizes: Sizes = Sizes(), batch: int = 4096, lr: float = 3e-3):
    """From the equation alone. -> (net, sizes, about)"""
    k0, k1 = jax.random.split(jax.random.PRNGKey(seed))
    net = init(k0, sizes)

    def it(c, x):
        net, opt = c
        i, k = x
        v, g = jax.value_and_grad(lambda n: (residual(n, *points(k, batch)) ** 2).mean())(net)
        rate = lr * jnp.minimum(1.0, (i + 1) / 500) * 0.5 * (1 + jnp.cos(jnp.pi * i / iterations)) + 1e-7
        net, opt, _ = adam_update(net, g, opt, rate, eps=1e-12)
        return (net, opt), v
    (net, _), curve = jax.jit(lambda c: jax.lax.scan(it, c, (jnp.arange(iterations), jax.random.split(k1, iterations))))((net, adam_init(net)))
    return net, sizes, {"twin": "adaptive-optics-twin-v1", "loss": "equation", "iterations": iterations, "seed": seed, "twin_steps": 0,
                        "last_loss": float(curve[-1000:].mean()), "range": {"angle": TH, "memory": L}, "curve": [float(x) for x in np.asarray(curve)[:: max(iterations // 200, 1)]]}


# ---- environment -------------------------------------------------------------------------------------------------
class AdaptiveOpticsPinnEnv(A.AdaptiveOpticsEnv):
    """`adaptive-optics-twin-v1` whose layers are moved by the network. `info["converged"]`: every wave of the episode is inside the range of the training and
    none has a residual above `residual_limit`; `network_error` gives the numbers. This does not prove that long episodes are stable."""
    residual_limit = 1e-2
    is_surrogate = True
    net = None

    def _drift(self, inst):
        """Angle and memory of every wave in one frame, and its strength [um]."""
        l, th, sd = self._twin_layers(inst)
        return th, l, sd

    def _twin_advance(self, inst, turb, key):
        # The forcing is the twin's: its step of a state of zeros. The step of the state itself is the network's
        x, slow = turb
        # (its formula divides 0 by 0 for a layer that forgets nothing; the floor is 1/100 of the smallest rate of the prior)
        forcing, slow = super()._twin_advance(inst._replace(gam=jnp.maximum(inst.gam, 1e-3)), (jnp.zeros_like(x), slow), key)
        th, l, _ = self._drift(inst)
        return apply_propagator(propagator(self.net, th, l), x) + forcing, slow

    def network_error(self, instance) -> dict:
        """What the network is worth for the draw of an episode (`state.instance`): residual of the equation, averaged over the waves by their power and for the
        worst wave, and whether a wave lies outside the range of the training. It depends on the draw only and stays the same for the whole episode."""
        th, l, sd = self._drift(instance)
        res = jnp.sqrt((residual(self.net, th, l) ** 2).mean((0, 1, 2)))
        outside = ~((jnp.abs(th) <= TH) & (l >= 0) & (l <= L)).all()
        return {"equation_residual": (res * sd ** 2).sum() / (sd ** 2).sum(), "residual_max": res.max(), "outside_training": outside}

    def step(self, state, action, key, params):
        """As in the twin; `info["converged"]` is False when the network must not be trusted: a wave outside the training or a residual above `residual_limit`."""
        new, obs, r, done, info = super().step(state, action, key, params)
        e = self.network_error(state.instance)
        return new, obs, r, done, {**info, "converged": (e["residual_max"] < self.residual_limit) & ~e["outside_training"]}

    def truth(self, state):
        out, k = super().truth(state), self._proj.shape[0]
        th, l, sd = self._drift(state.instance)
        ahead = apply_propagator(propagator(self.net, th, l), state.turb[0])[:, 0]
        return out.at[k:2 * k].set(A._mm(self._proj, A._mm(self._Ph, (ahead * sd).sum(1).ravel())))


AdaptiveOpticsPinnEnv.__module__ = A.__name__                 # planners and estimators find the scene through the module of the environment

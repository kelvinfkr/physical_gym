# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Controllers for the environment, as policies.  They read the observation vector and the instrument calibration
(interaction matrix and mirror shapes of `env`), never the state, the parameters of an episode or `info`."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core.rollout import Policy, random_policy

from . import control as C
from .control import STROKE
from .env import LEAK, NOMINAL, _mm

# Version 1: 36 settings per controller from a list fixed before the run (docs/envs/adaptive_optics/env_tuning36.json): "polc" and "integrator" on the plant
# (4,608,000 steps each), "twin_mpc" on the twin (no plant step)
TUNED = {"full": {"integrator": (54, 0.406, 0.99173), "polc": (0.00548, 0.646, 0.425), "twin_mpc": (2.15e-05, 0.001)},
         "modal": {"integrator": (0.454, 0.99822), "polc": (0.456,), "twin_mpc": (0.0001, 0.000215)}}      # tuned with 14 modes
# the rule after 180 settings and 23,040,000 plant steps (docs/envs/adaptive_optics/env_baseline_tuning.json): listed beside the capped one
MORE_TUNING = {"full": (3e-3, 1.0, 0.4), "modal": (0.4488,)}


def tuned(env):
    """Tuned settings of the controllers for this version of the environment."""
    return TUNED["full" if env.n_modes is None else "modal"]


def _policy(env, law, carry=lambda n: ()):
    """law(residual, last command, command before) -> wanted command, in the units of the observation; turned into an increment."""
    sc = jnp.asarray(env.act_scale, jnp.float32)

    def apply(pp, state, obs, done, key):
        y, c, c1 = env.split_obs(obs)
        return jnp.clip((law(y, c, c1) - LEAK * c) / sc, -1.0, 1.0), state
    return Policy(apply, carry)


def integrator(env, *g):
    """Leaky integrator c <- leak c - gain R s, R = truncated inverse of the calibrated matrix (control.modal_reconstructor)."""
    if env.n_modes is None:
        n, gain, leak = g
        R = jnp.asarray(C.modal_reconstructor(env.im, int(n)).T, jnp.float32)
        return _policy(env, lambda y, c, c1: leak * c - gain * _mm(y, R))
    gain, leak = g
    return _policy(env, lambda y, c, c1: leak * c - gain * y)


def polc(env, *g):
    """Pseudo-open-loop minimum-variance control (control.polc_reconstructor) at the nominal r0, L0 and noise.
    The original script gives it the values identified by the twin for each telescope; here nothing is identified."""
    if env.n_modes is None:
        mu, nz, gain = g
        E = jnp.asarray(C.polc_reconstructor(env.modes, env.shapes, NOMINAL["r0"], NOMINAL["L0"], nz * NOMINAL["noise"] ** 2, mu).T, jnp.float32)
        H = jnp.asarray((C.MT @ env.im).T, jnp.float32)
        return _policy(env, lambda y, c, c1: c + gain * (_mm(y - _mm(c, H), E) - c))
    gain, = g
    D = jnp.asarray((env.slope_map @ C.MT @ env.im @ env.V[:, :env.n_modes]).T, jnp.float32)
    return _policy(env, lambda y, c, c1: c - gain * (y - _mm(c, D) + c))


def law_arrays(env, mu, rho):
    """Weights of the stage cost: mean square of [predicted wavefront + mirror(c)] + g0 (mu |c|^2 + rho |c - last|^2)."""
    F, sel, _ = C.pupil_basis(env.shapes)
    k = 57 if env.n_modes is None else env.n_modes
    G = F.T @ F * 1e12 / len(sel)
    if env.n_modes is None:
        P = np.linalg.inv(env.V).T[:, :k]                                                 # mode amplitudes -> gradient on the electrodes
    else:
        V = env.V[:, :k]
        G, P = V.T @ G @ V, np.eye(k)
    g0 = np.trace(G) / len(G)
    r, A = rho * g0, G + (mu + rho) * g0 * np.eye(len(G))
    J, (w, U) = np.linalg.inv(A), np.linalg.eigh(A)
    sig = np.sqrt(max(w[0], 1e-3 * w[-1]) * w[-1])                                        # step of the ADMM below
    return jax.tree.map(lambda a: jnp.asarray(a, jnp.float32), dict(Jb=(J @ P).T, Jc=r * J, P=P.T, r=r, sig=sig, R=(U / (w + sig)) @ U.T))


def solve_law(env, a, y, c, box_iters=40):
    """Command that minimises the stage cost for predicted modes y and last command c.  Horizon 1: the mirror has no memory (an earlier controller gained
    0.3 nm from horizon 2).  The electrodes saturate and their increment is limited.  Clipping the unconstrained optimum is far from the
    constrained one when the weights are small (neighbouring electrodes push against each other), so the box is part of the problem:
    ADMM, one matrix product per iteration.  In the modal versions the limits are not reached and the closed form is used."""
    free = _mm(c, a["Jc"]) - _mm(y, a["Jb"])
    if env.n_modes is not None or not box_iters:
        return free
    sc = jnp.asarray(env.act_scale, jnp.float32)
    q = _mm(y, a["P"]) - a["r"] * c
    lo, hi = jnp.maximum(-STROKE, LEAK * c - sc), jnp.minimum(STROKE, LEAK * c + sc)
    z = jnp.clip(free, lo, hi)

    def it(s, _):
        z, u = s
        x = 1.6 * _mm(a["sig"] * (z - u) - q, a["R"]) - 0.6 * z
        z1 = jnp.clip(x + u, lo, hi)
        return (z1, u + x - z1), None
    return jax.lax.scan(it, (z, jnp.zeros_like(z)), None, length=box_iters)[0][0]


def command_law(env, mu, rho, box_iters=40):
    """Returns law(predicted modes, last command) -> command."""
    a = law_arrays(env, mu, rho)
    return lambda y, c: solve_law(env, a, y, c, box_iters)


def twin_mpc(env, *g, **estimator_options):
    """Predictive control on the reconstruction of env.estimator(): the belief lives in the policy's memory, so the plant can stay sealed."""
    mu, rho = g
    est, law, sc = env.estimator(**estimator_options), command_law(env, mu, rho), jnp.asarray(env.act_scale, jnp.float32)
    k = est.model.k
    b0 = est.init(None, None)

    def apply(pp, s, obs, done, key):
        s, _ = jax.vmap(lambda b, o: est.update(b, o, None, None))(s, obs)
        c = env.split_obs(obs)[1]
        return jnp.clip((law(s["mean"][:, k:], c) - LEAK * c) / sc, -1.0, 1.0), s
    return Policy(apply, lambda n: jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + x.shape), b0))


def rules(env):
    """The two controllers without prediction, with their tuned settings."""
    t = tuned(env)
    return {"integrator": integrator(env, *t["integrator"]), "polc": polc(env, *t["polc"])}


def baselines(env):
    """The controllers of this module by name."""
    r = rules(env)
    return {"random": random_policy(env, env.default_params()), "rule": r["polc"], "integrator": r["integrator"], "twin_mpc": twin_mpc(env, *tuned(env)["twin_mpc"]),
            "rule_more_tuning": polc(env, *MORE_TUNING["full" if env.n_modes is None else "modal"])}

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Drop-in replacements for a few ``jax.numpy`` functions that are slow on a GPU when they are called on small arrays
inside a simulator step.

``jnp.interp`` looks its interval up with ``jnp.searchsorted``, which by default is a binary search written as a loop. On a GPU
every turn of that loop is several kernels plus a read-back of the loop condition, about 0.1 ms per call, although
the arithmetic takes well below a microsecond. ``interp`` here compares with all knots at once, so the call melts into the
surrounding kernel. ``jnp.linalg.solve`` of a 3 x 3 or 4 x 4 system calls the vendor's batched LU; ``cho_factor_small`` writes the
factorisation out.

Values are those of the originals (``interp``: the same interval and the same formula). Limits: finite, ascending knots.

``run_if`` skips work also under ``vmap``, where ``lax.cond`` computes both branches.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

__all__ = ["run_if", "map_batched", "interp", "bracket", "cho_factor_small", "cho_solve_small", "solve_spd_small"]


def run_if(pred, fn, default=None):
    """``fn()`` where ``pred`` is True, ``default`` (a pytree like ``fn()``, or None: zeros) elsewhere.

    The same values as ``lax.cond(pred, fn, lambda: default)``, but under ``vmap`` ``fn`` is computed only if ``pred`` is True for at
    least one member of the batch: a ``while_loop`` of at most one turn, whose batched condition is "any". Worth it if
    ``fn`` is dear and rarely needed. No reverse-mode derivative flows through ``fn`` or ``default``."""
    if default is None:
        default = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), jax.eval_shape(fn))
    default = jax.lax.stop_gradient(default)
    cast = lambda new: jax.tree.map(lambda n, d: jax.lax.stop_gradient(jnp.asarray(n, jnp.result_type(d))), new, default)
    return jax.lax.while_loop(lambda c: c[0], lambda c: (jnp.zeros_like(c[0]), cast(fn())), (jnp.asarray(pred, bool), default))[1]


def map_batched(fn, xs, batch_size=None):
    """``jax.lax.map(fn, xs, batch_size=batch_size)``. That of JAX 0.5.0 divides by zero if ``fn`` returns an empty array."""
    if not batch_size:
        return jax.lax.map(fn, xs)
    n = jax.tree.leaves(xs)[0].shape[0]
    m = n // batch_size * batch_size
    parts = []
    if m:
        blocks = jax.tree.map(lambda x: x[:m].reshape(m // batch_size, batch_size, *x.shape[1:]), xs)
        out = jax.lax.scan(lambda _, x: ((), jax.vmap(fn)(x)), (), blocks)[1]
        parts.append(jax.tree.map(lambda y: y.reshape(m, *y.shape[2:]), out))
    if m < n:
        parts.append(jax.vmap(fn)(jax.tree.map(lambda x: x[m:], xs)))
    return parts[0] if len(parts) == 1 else jax.tree.map(lambda a, b: jnp.concatenate([a, b]), *parts)


def bracket(x, xp):
    """Index i in [1, n - 1] with ``xp[i - 1] <= x < xp[i]`` (clipped at the ends), as ``jnp.interp`` uses it."""
    n = xp.shape[0]
    if n <= 64:
        i = jnp.sum(jnp.asarray(x)[..., None] >= xp, -1, dtype=jnp.int32)
    else:
        i = jnp.searchsorted(xp, x, side="right", method="scan_unrolled").astype(jnp.int32)
    return jnp.clip(i, 1, n - 1)


def interp(x, xp, fp, left=None, right=None):
    """``jnp.interp`` for ascending finite knots, without a loop. Differentiable in ``x``, ``xp`` and ``fp``."""
    x, xp = jnp.asarray(x), jnp.asarray(xp)
    ty = jnp.promote_types(jnp.result_type(x, xp), jnp.float32)
    x, xp, fp = x.astype(ty), xp.astype(ty), jnp.asarray(fp)
    if not jnp.issubdtype(fp.dtype, jnp.floating):
        fp = fp.astype(ty)
    i = bracket(jax.lax.stop_gradient(x), jax.lax.stop_gradient(xp))
    f0, f1, x0, x1 = fp[i - 1], fp[i], xp[i - 1], xp[i]
    dx = x1 - x0
    flat = dx == 0
    xc = jnp.where(x > xp[-1], xp[-1], jnp.where(x < xp[0], xp[0], x))
    f = jnp.where(flat, jnp.where(x >= x1, f1, f0), f0 + (xc - x0) / jnp.where(flat, 1, dx) * jnp.where(flat, 0, f1 - f0))
    f = jnp.where(x < xp[0], fp[0] if left is None else left, f)
    return jnp.where(x > xp[-1], fp[-1] if right is None else right, f)


def cho_factor_small(A):
    """Lower Cholesky factor of one symmetric positive definite matrix, as nested lists of scalars. For n <= 8 or so."""
    n = A.shape[-1]
    L = [[None] * n for _ in range(n)]
    for j in range(n):
        d = A[j, j] - sum((L[j][k] ** 2 for k in range(j)), 0.0)
        L[j][j] = jnp.sqrt(d)
        for i in range(j + 1, n):
            L[i][j] = (A[i, j] - sum((L[i][k] * L[j][k] for k in range(j)), 0.0)) / L[j][j]
    return L


def cho_solve_small(L, b):
    """Solve ``L L' x = b`` for ``b`` [n] or [n, m] with the factor of ``cho_factor_small``."""
    n, y, x = len(L), [], [None] * len(L)
    for i in range(n):
        y.append((b[i] - sum((L[i][k] * y[k] for k in range(i)), 0.0)) / L[i][i])
    for i in reversed(range(n)):
        x[i] = (y[i] - sum((L[k][i] * x[k] for k in range(i + 1, n)), 0.0)) / L[i][i]
    return jnp.stack(x)


def solve_spd_small(A, b):
    """``jnp.linalg.solve`` for a small symmetric positive definite ``A``."""
    return cho_solve_small(cho_factor_small(A), b)

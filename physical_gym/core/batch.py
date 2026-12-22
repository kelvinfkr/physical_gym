# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Batch-level helpers for envs that implement `step_batch`.

Measured throughput is compute-bound: a fixed-iteration solver under
vmap pays for the slowest member of the batch. The usual fix is to run a few iterations on the
whole batch and continue only the unconverged members on a compacted sub-batch.
"""
from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp


def compact_apply(fn: Callable, mask: jax.Array, args, out, chunk: int):
    """Return `out` with rows i where mask[i] replaced by fn(*args)[i], evaluating `fn` only on
    compacted sub-batches of at most `chunk` masked rows (a while_loop over chunks; zero
    iterations when no row is masked).

    fn: batched function taking the gathered args (leading axis = chunk) and returning a pytree
        shaped like `out` with leading axis chunk.
    mask: bool[B]; args: tuple of pytrees with leading axis B; out: pytree with leading axis B.
    """
    b = mask.shape[0]
    chunk = max(1, min(int(chunk), b))

    def cond(c):
        return jnp.any(c[0])

    def body(c):
        m, o = c
        idx = jnp.nonzero(m, size=chunk, fill_value=b)[0]
        safe = jnp.where(idx < b, idx, 0)
        sub = jax.tree.map(lambda a: a[safe], args)
        res = fn(*sub)
        o = jax.tree.map(lambda x, y: x.at[idx].set(y.astype(x.dtype), mode="drop"), o, res)
        m = m.at[idx].set(False, mode="drop")
        return m, o

    return jax.lax.while_loop(cond, body, (mask, out))[1]

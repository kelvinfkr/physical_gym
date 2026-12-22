# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Fixed-capacity ring buffer for off-policy data, as a pytree (usable inside jit / scan)."""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp


class Buffer(NamedTuple):
    """Ring buffer of a pytree of rows."""
    data: Any            # pytree of arrays [capacity, ...]
    ptr: jax.Array       # int32 next write position
    size: jax.Array      # int32 number of valid rows


def capacity(buf: Buffer) -> int:
    """Number of rows the buffer can hold."""
    return jax.tree.leaves(buf.data)[0].shape[0]


def buffer_init(example: Any, cap: int) -> Buffer:
    """``example``: one transition (pytree without batch axis) giving shapes and dtypes."""
    data = jax.tree.map(lambda x: jnp.zeros((cap,) + jnp.shape(x), jnp.asarray(x).dtype), example)
    return Buffer(data, jnp.int32(0), jnp.int32(0))


def buffer_add(buf: Buffer, batch: Any, mask: jax.Array | None = None) -> Buffer:
    """Append the rows of ``batch`` ([B, ...]) whose ``mask`` is True (default: all), overwriting
    the oldest rows when full. Rows are written in order; masked rows take no space."""
    cap = capacity(buf)
    b = jax.tree.leaves(batch)[0].shape[0]
    mask = jnp.ones((b,), bool) if mask is None else jnp.asarray(mask, bool)
    rank = jnp.cumsum(mask.astype(jnp.int32)) - 1
    n = jnp.sum(mask.astype(jnp.int32))
    idx = jnp.where(mask, (buf.ptr + rank) % cap, cap)   # cap = out of range, dropped
    data = jax.tree.map(lambda d, x: d.at[idx].set(x.astype(d.dtype), mode="drop"), buf.data, batch)
    return Buffer(data, (buf.ptr + n) % cap, jnp.minimum(buf.size + n, cap))


def buffer_sample(buf: Buffer, key, n: int) -> Any:
    """``n`` rows uniformly with replacement from the valid part (row 0 if the buffer is empty)."""
    idx = jax.random.randint(key, (n,), 0, jnp.maximum(buf.size, 1))
    return jax.tree.map(lambda d: d[idx], buf.data)


def buffer_valid(buf: Buffer) -> jax.Array:
    """Mask of the rows that hold data."""
    return jnp.arange(capacity(buf)) < buf.size

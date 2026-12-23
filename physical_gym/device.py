# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Precision of matrix products on the graphics card."""
from __future__ import annotations

import functools

import jax


def full_precision(fn):
    """Decorator of the entry points for training and scoring: full 32-bit matrix products inside `fn`, unless you have chosen a precision yourself
    (`jax.config`, `JAX_DEFAULT_MATMUL_PRECISION` or `jax.default_matmul_precision`). By default JAX shortens them on many GPUs."""
    @functools.wraps(fn)
    def inner(*args, **kwargs):
        if jax.config.jax_default_matmul_precision is not None:
            return fn(*args, **kwargs)
        with jax.default_matmul_precision("float32"):      # the same as "highest", which older JAX versions do not know
            return fn(*args, **kwargs)
    return inner

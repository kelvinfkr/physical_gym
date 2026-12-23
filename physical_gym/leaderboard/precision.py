# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Matrix products in full precision, without the user having to know about it.

Some GPUs multiply 32 bit matrices in reduced precision by default. Over a few hundred updates the rounding grows until
two runs that should be equal differ in the third digit. Training and scoring therefore run in full precision unless
``jax_default_matmul_precision`` has been set to something else on purpose ("default" is the fast one).
"""
import functools

import jax


def full_precision(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kw):
        if jax.config.jax_default_matmul_precision is not None:
            return fn(*args, **kw)
        with jax.default_matmul_precision("highest"):
            return fn(*args, **kw)
    return wrapped

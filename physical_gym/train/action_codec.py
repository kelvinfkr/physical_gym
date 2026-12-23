# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Flat ``[-1, 1]^d`` view of any bounded action space, for algorithms with continuous actions.

Every bounded ``Box`` element is one coordinate, mapped affinely. Every ``Discrete`` /
``MultiDiscrete`` / integer ``Box`` element is also one coordinate: ``[-1, 1]`` is cut into ``n``
equal bins. A critic therefore sees a piecewise-constant value along such a coordinate; the
alternative (dropping the discrete part) would give the algorithm a smaller action set than the
others have.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core import spaces as S


class BoxCodec:
    """Maps [-1, 1]^d to the action space of an environment."""
    def __init__(self, space: S.Space):
        self.space = space
        self.dim = 0
        self._plan = self._build(space, "action")

    def _take(self, shape) -> tuple[int, int]:
        n = int(np.prod(shape, dtype=np.int64))
        o, self.dim = self.dim, self.dim + n
        return o, n

    def _build(self, sp, name):
        if isinstance(sp, S.Dict):
            return ("dict", [(k, self._build(v, f"{name}.{k}")) for k, v in sp.spaces.items()])
        if isinstance(sp, S.Tuple):
            return ("tuple", [self._build(v, f"{name}.{i}") for i, v in enumerate(sp.spaces)])
        if isinstance(sp, S.Discrete):
            return ("int", *self._take(()), (), np.asarray(sp.n), np.asarray(sp.start), sp.dtype)
        if isinstance(sp, S.MultiDiscrete):
            return ("int", *self._take(sp.shape), sp.shape, np.asarray(sp.nvec), np.zeros(sp.shape, int), sp.dtype)
        if isinstance(sp, S.Box):
            lo = np.broadcast_to(np.asarray(sp.low, np.float64), sp.shape)
            hi = np.broadcast_to(np.asarray(sp.high, np.float64), sp.shape)
            if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
                raise ValueError(f"action leaf {name!r} is unbounded")
            if jnp.issubdtype(sp.dtype, jnp.floating):
                return ("box", *self._take(sp.shape), sp.shape, lo.astype(np.float32), hi.astype(np.float32), sp.dtype)
            return ("int", *self._take(sp.shape), sp.shape, (hi - lo + 1).astype(int), lo.astype(int), sp.dtype)
        raise TypeError(f"unsupported action leaf {name!r}: {type(sp)}")

    @property
    def discrete(self) -> bool:
        """Whether any coordinate is cut into bins."""
        find = lambda node: any(find(v[1] if node[0] == "dict" else v) for v in node[1]) if node[0] in ("dict", "tuple") else node[0] == "int"
        return find(self._plan)

    def decode(self, u: jax.Array):
        """``u [..., dim]`` in [-1, 1] -> action pytree with the same leading axes."""
        u = jnp.clip(u, -1.0, 1.0)

        def rec(node):
            if node[0] == "dict":
                return {k: rec(v) for k, v in node[1]}
            if node[0] == "tuple":
                return tuple(rec(v) for v in node[1])
            kind, o, n, shape, a, b, dtype = node
            x = u[..., o:o + n].reshape(u.shape[:-1] + tuple(shape))
            if kind == "box":
                return jnp.clip(a + 0.5 * (x + 1.0) * (b - a), a, b).astype(dtype)
            idx = jnp.clip(jnp.floor(0.5 * (x + 1.0) * a), 0, a - 1).astype(jnp.int32)
            return (idx + b).astype(dtype)

        return rec(self._plan)

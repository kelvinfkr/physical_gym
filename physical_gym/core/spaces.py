# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Observation and action spaces.

Spaces describe ONE environment (no batch axis). `sample(key)` and `contains(x)` are pure JAX and
work under `jit` / `vmap`; shape checks are static and dtype checks are by kind (float / int / bool).
Every space can carry JSON-able metadata (units, names, description) and serialises with
`to_dict()`, which the exporter and docs use.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np


def _kind(dtype) -> str:
    dtype = jnp.dtype(dtype)
    if jnp.issubdtype(dtype, jnp.bool_):
        return "b"
    if jnp.issubdtype(dtype, jnp.integer):
        return "i"
    if jnp.issubdtype(dtype, jnp.floating):
        return "f"
    return dtype.kind


def _jsonable(v):
    if v is None or isinstance(v, (str, bool, int)):
        return v
    a = np.asarray(v)
    if a.ndim == 0:
        x = a.item()
        if isinstance(x, float) and not np.isfinite(x):
            return None if np.isnan(x) else ("inf" if x > 0 else "-inf")
        return x
    return [_jsonable(x) for x in a]


class Space:
    """Base class. Subclasses define `shape`, `dtype`, `sample`, `contains`, `to_dict`."""

    shape: tuple = ()
    dtype: Any = jnp.float32

    def sample(self, key: jax.Array):
        raise NotImplementedError

    def contains(self, x) -> jax.Array:
        raise NotImplementedError

    def to_dict(self) -> dict:
        raise NotImplementedError

    def _meta(self) -> dict:
        out = {}
        for k in ("unit", "names", "description"):
            v = getattr(self, k, None)
            if v is not None:
                out[k] = v if isinstance(v, str) else _jsonable(v)
        if getattr(self, "meta", None):
            out["meta"] = dict(self.meta)
        return out


class Box(Space):
    """Array of values in [low, high] (bounds may be +-inf, broadcast to `shape`).

    `unit`: one unit string for the whole box or a sequence per element of the last axis;
    `names`: optional element names (last axis). `meta`: free JSON-able metadata; the
    observation conventions use meta={"role": "value"|"age"|"valid"|"cost", "of": <name>,
    "age_unit": "s"} to mark measurement ages and validity masks (see README). Integer dtypes sample uniformly in [low, high].
    Unbounded floats sample from N(0, 1) (shifted exponential if half bounded).
    """

    def __init__(self, low, high, shape: Sequence[int] | None = None, dtype=jnp.float32,
                 unit: str | Sequence[str] | None = None, names: Sequence[str] | None = None,
                 description: str | None = None, meta: Mapping | None = None):
        self.meta = dict(meta or {})
        if shape is None:
            shape = np.broadcast_shapes(np.shape(low), np.shape(high))
        self.shape = tuple(int(s) for s in shape)
        self.dtype = jnp.dtype(dtype)
        self.low, self.high = low, high
        self.unit, self.names, self.description = unit, names, description

    def _bounds(self):
        f = jnp.float32 if _kind(self.dtype) != "f" else self.dtype
        lo = jnp.broadcast_to(jnp.asarray(self.low, f), self.shape)
        hi = jnp.broadcast_to(jnp.asarray(self.high, f), self.shape)
        return lo, hi

    def sample(self, key):
        lo, hi = self._bounds()
        if _kind(self.dtype) == "i":
            return jax.random.randint(key, self.shape, lo.astype(jnp.int32),
                                      hi.astype(jnp.int32) + 1).astype(self.dtype)
        if _kind(self.dtype) == "b":
            return jax.random.bernoulli(key, 0.5, self.shape)
        k1, k2 = jax.random.split(key)
        u = jax.random.uniform(k1, self.shape, self.dtype)
        fin_lo, fin_hi = jnp.isfinite(lo), jnp.isfinite(hi)
        lo0, hi0 = jnp.where(fin_lo, lo, 0.0), jnp.where(fin_hi, hi, 0.0)
        bounded = lo0 + u * (hi0 - lo0)
        e = jax.random.exponential(k2, self.shape, self.dtype)
        n = jax.random.normal(k2, self.shape, self.dtype)
        x = jnp.where(fin_lo & fin_hi, bounded,
                      jnp.where(fin_lo, lo0 + e, jnp.where(fin_hi, hi0 - e, n)))
        return x.astype(self.dtype)

    def contains(self, x):
        x = jnp.asarray(x)
        if tuple(x.shape) != self.shape or _kind(x.dtype) != _kind(self.dtype):
            return jnp.bool_(False)
        if _kind(self.dtype) == "b":
            return jnp.bool_(True)
        lo, hi = self._bounds()
        return jnp.all((x >= lo) & (x <= hi))

    def to_dict(self):
        return {"type": "Box", "shape": list(self.shape), "dtype": str(self.dtype),
                "low": _jsonable(self.low), "high": _jsonable(self.high),
                **self._meta()}

    def __repr__(self):
        return f"Box(shape={self.shape}, dtype={self.dtype}, unit={self.unit!r})"


class Discrete(Space):
    """One integer in {start, ..., start + n - 1}."""

    def __init__(self, n: int, start: int = 0, dtype=jnp.int32, names: Sequence[str] | None = None,
                 description: str | None = None, meta: Mapping | None = None):
        self.meta = dict(meta or {})
        self.n, self.start, self.shape, self.dtype = int(n), int(start), (), jnp.dtype(dtype)
        self.names, self.description, self.unit = names, description, None

    def sample(self, key):
        return jax.random.randint(key, (), self.start, self.start + self.n).astype(self.dtype)

    def contains(self, x):
        x = jnp.asarray(x)
        if x.shape != () or _kind(x.dtype) != "i":
            return jnp.bool_(False)
        return (x >= self.start) & (x < self.start + self.n)

    def to_dict(self):
        return {"type": "Discrete", "n": self.n, "start": self.start, "dtype": str(self.dtype),
                **self._meta()}

    def __repr__(self):
        return f"Discrete({self.n})"


class MultiDiscrete(Space):
    """Array of integers, element i in {0, ..., nvec[i] - 1}."""

    def __init__(self, nvec, dtype=jnp.int32, names: Sequence[str] | None = None,
                 description: str | None = None, meta: Mapping | None = None):
        self.meta = dict(meta or {})
        self.nvec = np.asarray(nvec, np.int64)
        self.shape, self.dtype = tuple(self.nvec.shape), jnp.dtype(dtype)
        self.names, self.description, self.unit = names, description, None

    def sample(self, key):
        u = jax.random.uniform(key, self.shape)
        return jnp.floor(u * jnp.asarray(self.nvec, jnp.float32)).astype(self.dtype)

    def contains(self, x):
        x = jnp.asarray(x)
        if tuple(x.shape) != self.shape or _kind(x.dtype) != "i":
            return jnp.bool_(False)
        return jnp.all((x >= 0) & (x < jnp.asarray(self.nvec)))

    def to_dict(self):
        return {"type": "MultiDiscrete", "nvec": _jsonable(self.nvec), "dtype": str(self.dtype),
                **self._meta()}

    def __repr__(self):
        return f"MultiDiscrete(shape={self.shape})"


class Dict(Space):
    """Mapping of named sub-spaces; samples are plain dicts (insertion order of `spaces`)."""

    def __init__(self, spaces: Mapping[str, Space], description: str | None = None):
        self.spaces = dict(spaces)
        self.description, self.unit, self.names = description, None, None

    def __getitem__(self, k):
        return self.spaces[k]

    def sample(self, key):
        keys = jax.random.split(key, len(self.spaces))
        return {k: s.sample(kk) for (k, s), kk in zip(self.spaces.items(), keys)}

    def contains(self, x):
        if not hasattr(x, "keys"):
            x = x._asdict() if hasattr(x, "_asdict") else None
        if x is None or set(x.keys()) != set(self.spaces):
            return jnp.bool_(False)
        ok = jnp.bool_(True)
        for k, s in self.spaces.items():
            ok = ok & s.contains(x[k])
        return ok

    def to_dict(self):
        return {"type": "Dict", "spaces": {k: s.to_dict() for k, s in self.spaces.items()},
                **self._meta()}

    def __repr__(self):
        return "Dict(" + ", ".join(f"{k}: {s!r}" for k, s in self.spaces.items()) + ")"


class Tuple(Space):
    """Fixed-length tuple of sub-spaces; samples are tuples."""

    def __init__(self, spaces: Sequence[Space], description: str | None = None):
        self.spaces = tuple(spaces)
        self.description, self.unit, self.names = description, None, None

    def __getitem__(self, i):
        return self.spaces[i]

    def __len__(self):
        return len(self.spaces)

    def sample(self, key):
        keys = jax.random.split(key, len(self.spaces))
        return tuple(s.sample(k) for s, k in zip(self.spaces, keys))

    def contains(self, x):
        if not isinstance(x, (tuple, list)) or len(x) != len(self.spaces):
            return jnp.bool_(False)
        ok = jnp.bool_(True)
        for s, xi in zip(self.spaces, x):
            ok = ok & s.contains(xi)
        return ok

    def to_dict(self):
        return {"type": "Tuple", "spaces": [s.to_dict() for s in self.spaces], **self._meta()}


def flat_dim(space: Space) -> int:
    """Number of scalars in one sample (for flattening observations into a vector)."""
    if isinstance(space, Dict):
        return sum(flat_dim(s) for s in space.spaces.values())
    if isinstance(space, Tuple):
        return sum(flat_dim(s) for s in space.spaces)
    return int(np.prod(space.shape, dtype=np.int64))


def flatten(space: Space, x, dtype=jnp.float32) -> jax.Array:
    """Concatenate a sample of `space` into one vector (Dict in its key order). Works on a
    leading batch axis too: any extra leading axes of the leaves are kept."""
    if isinstance(space, Dict):
        if not hasattr(x, "keys"):
            x = x._asdict()
        return jnp.concatenate([flatten(s, x[k], dtype) for k, s in space.spaces.items()], -1)
    if isinstance(space, Tuple):
        return jnp.concatenate([flatten(s, xi, dtype) for s, xi in zip(space.spaces, x)], -1)
    x = jnp.asarray(x, dtype)
    lead = x.shape[: x.ndim - len(space.shape)]
    return x.reshape(lead + (-1,))

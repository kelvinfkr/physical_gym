# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Generic JAX pytree observation flattener and hybrid action distribution adapter.

Supports all ``physical_gym.core.spaces`` types (``Box``, ``Discrete``, ``MultiDiscrete``,
``Dict``, ``Tuple``) so a single PPO trainer works unchanged across all of them.
"""
from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from physical_gym.core import spaces as S

_LOG_2PI = math.log(2.0 * math.pi)
_LOG_2 = math.log(2.0)
_TANH_EPS = 1e-5
_LOG_STD_MIN = -5.0
_LOG_STD_MAX = 2.0


def sanitize_array(x: jax.Array, clip: float = 1e6) -> jax.Array:
    """Replace NaN/Inf with finite values and clip to ``[-clip, clip]``."""
    x = jnp.asarray(x, jnp.float32)
    x = jnp.nan_to_num(x, nan=0.0, posinf=clip, neginf=-clip)
    return jnp.clip(x, -clip, clip)


# ---------------------------------------------------------------------------
# Observation flattener
# ---------------------------------------------------------------------------

def _obs_leaf_dim(space: S.Space, one_hot_discrete: bool) -> int:
    if isinstance(space, S.Dict):
        return sum(_obs_leaf_dim(s, one_hot_discrete) for s in space.spaces.values())
    if isinstance(space, S.Tuple):
        return sum(_obs_leaf_dim(s, one_hot_discrete) for s in space.spaces)
    if isinstance(space, S.Discrete):
        return space.n if (one_hot_discrete and space.n <= 64) else 1
    if isinstance(space, S.MultiDiscrete):
        return int(np.prod(space.shape, dtype=np.int64))
    if isinstance(space, S.Box):
        return int(np.prod(space.shape, dtype=np.int64))
    raise TypeError(f"Unsupported observation space type: {type(space)}")


_x, _w = np.polynomial.hermite.hermgauss(16)
_NORMAL_NODES = [(float(x * np.sqrt(2.0)), float(w / np.sqrt(np.pi))) for x, w in zip(_x, _w)]      # E f(z), z standard normal


class ObsFlattener:
    """Flatten any ``physical_gym.core.spaces.Space`` observation pytree to a float32 vector.

    Safely clips/sanitizes ``+-inf`` bounds and non-finite observation values, preserves any
    leading batch/time dimensions ``(...)``, and encodes small ``Discrete`` observations as
    one-hot vectors.
    """

    def __init__(self, space: S.Space, clip: float = 1e6, one_hot_discrete: bool = True):
        self.space = space
        self.clip = float(clip)
        self.one_hot_discrete = bool(one_hot_discrete)
        self.dim = _obs_leaf_dim(space, self.one_hot_discrete)

    def _flatten_node(self, space: S.Space, x: Any) -> jax.Array:
        if isinstance(space, S.Dict):
            if not hasattr(x, "keys"):
                x = x._asdict()
            parts = [self._flatten_node(s, x[k]) for k, s in space.spaces.items()]
            if not parts:
                raise ValueError("Empty Dict observation space is not supported")
            return jnp.concatenate(parts, axis=-1)

        if isinstance(space, S.Tuple):
            parts = [self._flatten_node(s, xi) for s, xi in zip(space.spaces, x)]
            if not parts:
                raise ValueError("Empty Tuple observation space is not supported")
            return jnp.concatenate(parts, axis=-1)

        if isinstance(space, S.Discrete):
            arr = jnp.asarray(x)
            idx = arr.astype(jnp.int32) - space.start
            if self.one_hot_discrete and space.n <= 64:
                return jax.nn.one_hot(idx, space.n, dtype=jnp.float32)
            denom = max(space.n - 1, 1)
            return (idx.astype(jnp.float32) / float(denom))[..., None]

        if isinstance(space, S.MultiDiscrete):
            arr = jnp.asarray(x, jnp.float32)
            lead = arr.shape[: arr.ndim - len(space.shape)]
            denom = jnp.asarray(np.maximum(space.nvec - 1, 1), jnp.float32)
            normed = arr / denom
            return normed.reshape(lead + (-1,))

        if isinstance(space, S.Box):
            arr = sanitize_array(x, clip=self.clip)
            lead = arr.shape[: arr.ndim - len(space.shape)]
            lo = np.broadcast_to(np.asarray(space.low, dtype=np.float64), space.shape)
            hi = np.broadcast_to(np.asarray(space.high, dtype=np.float64), space.shape)
            safe_lo = np.where(np.isfinite(lo), np.maximum(lo, -self.clip), -self.clip).astype(np.float32)
            safe_hi = np.where(np.isfinite(hi), np.minimum(hi, self.clip), self.clip).astype(np.float32)
            # Guard against malformed spaces where lo > hi
            safe_hi = np.maximum(safe_hi, safe_lo)
            clipped = jnp.clip(arr, jnp.asarray(safe_lo), jnp.asarray(safe_hi))
            return clipped.reshape(lead + (-1,))

        raise TypeError(f"Unsupported observation space type: {type(space)}")

    def __call__(self, obs: Any) -> jax.Array:
        return self._flatten_node(self.space, obs)


# ---------------------------------------------------------------------------
# Hybrid action distribution adapter
# ---------------------------------------------------------------------------

class DistParams(NamedTuple):
    """Flat actor head outputs consumed by :class:`ActionAdapter`.

    Attributes:
        head: ``[..., head_dim]`` concatenation of continuous means and discrete logits.
        log_std: ``[..., cont_dim]`` (or ``[cont_dim]``) log standard deviations for continuous dims.
    """
    head: jax.Array
    log_std: jax.Array


class _BoxLeaf:
    """Continuous Box action component (Tanh-squashed Gaussian for finite bounds, Gaussian otherwise).

    Degenerate dimensions where ``high - low <= 1e-8`` (an action that is fixed) emit constant ``low`` and contribute 0 to ``log_prob`` and ``entropy``.
    """

    def __init__(self, space: S.Box, head_offset: int, cont_offset: int):
        self.space = space
        self.shape = space.shape
        self.size = int(np.prod(space.shape, dtype=np.int64))
        self.head_offset = head_offset
        self.cont_offset = cont_offset
        self.dtype = space.dtype

        lo = np.broadcast_to(np.asarray(space.low, dtype=np.float64), space.shape).reshape(-1)
        hi = np.broadcast_to(np.asarray(space.high, dtype=np.float64), space.shape).reshape(-1)
        fin_lo = np.isfinite(lo)
        fin_hi = np.isfinite(hi)
        both_fin = fin_lo & fin_hi
        span = np.where(both_fin, hi - lo, 2.0)
        degenerate = both_fin & (span <= 1e-8)

        mid = np.where(both_fin, 0.5 * (lo + hi), 0.0)
        half = np.where(both_fin & ~degenerate, 0.5 * (hi - lo), 1.0)
        safe_lo = np.where(fin_lo, lo, -1e6)
        safe_hi = np.where(fin_hi, hi, 1e6)

        self.both_fin = jnp.asarray(both_fin, jnp.bool_)
        self.fin_lo = jnp.asarray(fin_lo, jnp.bool_)
        self.fin_hi = jnp.asarray(fin_hi, jnp.bool_)
        self.active = jnp.asarray(~degenerate, jnp.bool_)
        self.unbounded = not (fin_lo | fin_hi)[~degenerate].any()
        self.lo = jnp.asarray(safe_lo, jnp.float32)
        self.hi = jnp.asarray(safe_hi, jnp.float32)
        self.mid = jnp.asarray(mid, jnp.float32)
        self.half = jnp.asarray(half, jnp.float32)
        self.log_half = jnp.asarray(np.log(np.maximum(half, 1e-8)), jnp.float32)

    def _slice(self, dp: DistParams) -> tuple[jax.Array, jax.Array]:
        mean = dp.head[..., self.head_offset : self.head_offset + self.size]
        log_std = dp.log_std[..., self.cont_offset : self.cont_offset + self.size]
        log_std = jnp.clip(log_std, _LOG_STD_MIN, _LOG_STD_MAX)
        # Broadcast state-independent log_std [size] to mean.shape
        log_std = jnp.broadcast_to(log_std, mean.shape)
        return mean, log_std

    def _u_to_action(self, u: jax.Array) -> jax.Array:
        # Bounded dims: tanh-squashed into (lo, hi)
        z = jnp.tanh(u)
        bounded = self.mid + self.half * z
        # Half-bounded / unbounded fallback
        unbounded = u
        unbounded = jnp.where(self.fin_lo & ~self.fin_hi, self.lo + jax.nn.softplus(u), unbounded)
        unbounded = jnp.where(~self.fin_lo & self.fin_hi, self.hi - jax.nn.softplus(-u), unbounded)
        raw = jnp.where(self.both_fin, bounded, unbounded)
        # Degenerate dims stay fixed at lo
        out = jnp.where(self.active, raw, self.lo)
        out = jnp.where(self.both_fin, jnp.clip(out, self.lo, self.hi), out)
        lead = u.shape[:-1]
        return out.reshape(lead + self.shape).astype(self.dtype)

    def _action_to_u(self, action: jax.Array) -> jax.Array:
        a = jnp.asarray(action, jnp.float32)
        lead = a.shape[: a.ndim - len(self.shape)]
        a_flat = a.reshape(lead + (self.size,))
        # Bounded inverse
        z = (a_flat - self.mid) / self.half
        z = jnp.clip(z, -1.0 + _TANH_EPS, 1.0 - _TANH_EPS)
        u_bounded = jnp.arctanh(z)
        # Half-bounded / unbounded inverse (softplus^-1(y) = log(expm1(y)))
        y_lo = jnp.maximum(a_flat - self.lo, 1e-6)
        u_lo = jnp.where(y_lo > 20.0, y_lo, jnp.log(jnp.expm1(y_lo)))
        y_hi = jnp.maximum(self.hi - a_flat, 1e-6)
        u_hi = -jnp.where(y_hi > 20.0, y_hi, jnp.log(jnp.expm1(y_hi)))
        u = a_flat
        u = jnp.where(self.fin_lo & ~self.fin_hi, u_lo, u)
        u = jnp.where(~self.fin_lo & self.fin_hi, u_hi, u)
        u = jnp.where(self.both_fin, u_bounded, u)
        return jnp.where(self.active, u, 0.0)

    def sample(self, dp: DistParams, key: jax.Array) -> jax.Array:
        return self._u_to_action(self.sample_latent(dp, key))

    def sample_latent(self, dp: DistParams, key: jax.Array) -> jax.Array:
        """The Gaussian sample ``u`` [..., size] before it is squashed into the bounds."""
        mean, log_std = self._slice(dp)
        return mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape, jnp.float32)

    from_latent = _u_to_action

    def mode(self, dp: DistParams) -> jax.Array:
        mean, _ = self._slice(dp)
        return self._u_to_action(mean)

    def log_prob(self, dp: DistParams, action: jax.Array) -> jax.Array:
        """From the action itself. Near a bound the inverse of the squashing loses all digits (it is cut at
        ``|u|`` of about 7), so an algorithm that has drawn the action should keep ``u`` and call ``latent_log_prob``."""
        return self.latent_log_prob(dp, self._action_to_u(action))

    def latent_log_prob(self, dp: DistParams, u: jax.Array) -> jax.Array:
        """Log density of the squashed action, computed from the sample before squashing."""
        mean, log_std = self._slice(dp)
        std = jnp.exp(log_std)
        # Base Gaussian log density
        lp_gauss = -0.5 * jnp.square((u - mean) / std) - log_std - 0.5 * _LOG_2PI
        lp = jnp.where(self.active, lp_gauss - self._log_det(u), 0.0)
        return jnp.sum(lp, axis=-1)

    def _log_det(self, u: jax.Array) -> jax.Array:
        """log |d action / d u| per dimension."""
        # Stable tanh Jacobian: log(1 - tanh(u)^2) = 2 * (log 2 - u - softplus(-2u))
        log_det_tanh = 2.0 * (_LOG_2 - u - jax.nn.softplus(-2.0 * u)) + self.log_half
        # Softplus Jacobian for half-bounded dims: log(sigmoid(u)) = -softplus(-u)
        log_det_lo = -jax.nn.softplus(-u)
        log_det_hi = -jax.nn.softplus(u)
        log_det = jnp.zeros_like(u)
        log_det = jnp.where(self.fin_lo & ~self.fin_hi, log_det_lo, log_det)
        log_det = jnp.where(~self.fin_lo & self.fin_hi, log_det_hi, log_det)
        log_det = jnp.where(self.both_fin, log_det_tanh, log_det)
        return log_det

    def entropy(self, dp: DistParams) -> jax.Array:
        """Differential entropy of the action: that of the Gaussian plus the mean log derivative of the squashing (Gauss-Hermite
        quadrature). The Gaussian part alone does not depend on the mean and pays for noise that the bounds swallow."""
        mean, log_std = self._slice(dp)
        ent = 0.5 * (1.0 + _LOG_2PI) + log_std
        if not self.unbounded:
            std = jnp.exp(log_std)
            ent = ent + sum(w * self._log_det(mean + std * x) for x, w in _NORMAL_NODES)
        return jnp.sum(jnp.where(self.active, ent, 0.0), axis=-1)


class _DiscreteLeaf:
    """Categorical distribution for ``Discrete(n, start=start)``."""

    def __init__(self, space: S.Discrete, head_offset: int):
        self.space = space
        self.n = space.n
        self.start = space.start
        self.dtype = space.dtype
        self.head_offset = head_offset

    def _logits(self, dp: DistParams) -> jax.Array:
        return dp.head[..., self.head_offset : self.head_offset + self.n]

    def sample(self, dp: DistParams, key: jax.Array) -> jax.Array:
        logits = self._logits(dp)
        idx = jax.random.categorical(key, logits, axis=-1)
        return (idx + self.start).astype(self.dtype)

    def mode(self, dp: DistParams) -> jax.Array:
        logits = self._logits(dp)
        return (jnp.argmax(logits, axis=-1) + self.start).astype(self.dtype)

    def log_prob(self, dp: DistParams, action: jax.Array) -> jax.Array:
        logits = self._logits(dp)
        log_p = jax.nn.log_softmax(logits, axis=-1)
        idx = jnp.clip(jnp.asarray(action, jnp.int32) - self.start, 0, self.n - 1)
        return jnp.take_along_axis(log_p, idx[..., None], axis=-1)[..., 0]

    def entropy(self, dp: DistParams) -> jax.Array:
        logits = self._logits(dp)
        log_p = jax.nn.log_softmax(logits, axis=-1)
        p = jnp.exp(log_p)
        return -jnp.sum(p * log_p, axis=-1)


class _MultiDiscreteLeaf:
    """Factorized independent Categoricals for ``MultiDiscrete(nvec)``.

    Uses a fast vectorized path when all entries of ``nvec`` share the same cardinality (e.g.,
    hundreds of switches with 3 choices each), and a general masked-padded path otherwise.
    """

    def __init__(self, space: S.MultiDiscrete, head_offset: int):
        self.space = space
        self.shape = space.shape
        self.dtype = space.dtype
        self.nvec_flat = np.asarray(space.nvec, dtype=np.int64).reshape(-1)
        self.num_elem = int(self.nvec_flat.size)
        self.total_logits = int(np.sum(self.nvec_flat))
        self.head_offset = head_offset
        self.uniform = bool(self.num_elem > 0 and np.all(self.nvec_flat == self.nvec_flat[0]))
        self.uniform_k = int(self.nvec_flat[0]) if self.uniform else 0
        # Precompute offsets for heterogeneous fallback
        self._offsets = np.concatenate([[0], np.cumsum(self.nvec_flat)])

    def _raw(self, dp: DistParams) -> jax.Array:
        return dp.head[..., self.head_offset : self.head_offset + self.total_logits]

    def sample(self, dp: DistParams, key: jax.Array) -> jax.Array:
        raw = self._raw(dp)
        lead = raw.shape[:-1]
        if self.uniform:
            logits = raw.reshape(lead + (self.num_elem, self.uniform_k))
            idx = jax.random.categorical(key, logits, axis=-1)
            return idx.reshape(lead + self.shape).astype(self.dtype)
        keys = jax.random.split(key, self.num_elem)
        parts = []
        for i in range(self.num_elem):
            li = raw[..., int(self._offsets[i]) : int(self._offsets[i + 1])]
            parts.append(jax.random.categorical(keys[i], li, axis=-1))
        return jnp.stack(parts, axis=-1).reshape(lead + self.shape).astype(self.dtype)

    def mode(self, dp: DistParams) -> jax.Array:
        raw = self._raw(dp)
        lead = raw.shape[:-1]
        if self.uniform:
            logits = raw.reshape(lead + (self.num_elem, self.uniform_k))
            return jnp.argmax(logits, axis=-1).reshape(lead + self.shape).astype(self.dtype)
        parts = []
        for i in range(self.num_elem):
            li = raw[..., int(self._offsets[i]) : int(self._offsets[i + 1])]
            parts.append(jnp.argmax(li, axis=-1))
        return jnp.stack(parts, axis=-1).reshape(lead + self.shape).astype(self.dtype)

    def log_prob(self, dp: DistParams, action: jax.Array) -> jax.Array:
        raw = self._raw(dp)
        lead = raw.shape[:-1]
        act = jnp.asarray(action, jnp.int32).reshape(lead + (self.num_elem,))
        if self.uniform:
            logits = raw.reshape(lead + (self.num_elem, self.uniform_k))
            log_p = jax.nn.log_softmax(logits, axis=-1)
            idx = jnp.clip(act, 0, self.uniform_k - 1)
            lp = jnp.take_along_axis(log_p, idx[..., None], axis=-1)[..., 0]
            return jnp.sum(lp, axis=-1)
        total = jnp.zeros(lead, jnp.float32)
        for i in range(self.num_elem):
            k = int(self.nvec_flat[i])
            li = raw[..., int(self._offsets[i]) : int(self._offsets[i + 1])]
            log_p = jax.nn.log_softmax(li, axis=-1)
            idx = jnp.clip(act[..., i], 0, k - 1)
            total = total + jnp.take_along_axis(log_p, idx[..., None], axis=-1)[..., 0]
        return total

    def entropy(self, dp: DistParams) -> jax.Array:
        raw = self._raw(dp)
        lead = raw.shape[:-1]
        if self.uniform:
            logits = raw.reshape(lead + (self.num_elem, self.uniform_k))
            log_p = jax.nn.log_softmax(logits, axis=-1)
            p = jnp.exp(log_p)
            return -jnp.sum(p * log_p, axis=(-2, -1))
        total = jnp.zeros(lead, jnp.float32)
        for i in range(self.num_elem):
            li = raw[..., int(self._offsets[i]) : int(self._offsets[i + 1])]
            log_p = jax.nn.log_softmax(li, axis=-1)
            p = jnp.exp(log_p)
            total = total - jnp.sum(p * log_p, axis=-1)
        return total


class _IntBoxLeaf:
    """Discrete adapter for integer or boolean ``Box`` action spaces."""

    def __init__(self, space: S.Box, head_offset: int):
        self.space = space
        self.shape = space.shape
        self.dtype = space.dtype
        if jnp.issubdtype(space.dtype, jnp.bool_):
            lo = np.zeros(space.shape, dtype=np.int64)
            nvec = np.full(space.shape, 2, dtype=np.int64)
        else:
            lo = np.broadcast_to(np.asarray(space.low, dtype=np.int64), space.shape)
            hi = np.broadcast_to(np.asarray(space.high, dtype=np.int64), space.shape)
            nvec = np.maximum(hi - lo + 1, 1)
        self.lo = jnp.asarray(lo, jnp.int32)
        self._md = _MultiDiscreteLeaf(S.MultiDiscrete(nvec, dtype=jnp.int32), head_offset)
        self.total_logits = self._md.total_logits

    def sample(self, dp: DistParams, key: jax.Array) -> jax.Array:
        return (self._md.sample(dp, key) + self.lo).astype(self.dtype)

    def mode(self, dp: DistParams) -> jax.Array:
        return (self._md.mode(dp) + self.lo).astype(self.dtype)

    def log_prob(self, dp: DistParams, action: jax.Array) -> jax.Array:
        return self._md.log_prob(dp, jnp.asarray(action, jnp.int32) - self.lo)

    def entropy(self, dp: DistParams) -> jax.Array:
        return self._md.entropy(dp)


class ActionAdapter:
    """Hybrid action distribution adapter over any ``physical_gym.core.spaces.Space``.

    Maps a flat actor output head ``DistParams(head, log_std)`` to structured actions matching
    ``space`` (``Box``, ``Discrete``, ``MultiDiscrete``, ``Dict``, ``Tuple``), supporting
    sampling, deterministic mode, exact ``log_prob``, and ``entropy`` for arbitrary leading
    batch/time dimensions.
    """

    def __init__(self, space: S.Space):
        self.space = space
        self._head_dim = 0
        self._cont_dim = 0
        self._tree = self._build(space)

    @property
    def head_dim(self) -> int:
        return self._head_dim

    @property
    def cont_dim(self) -> int:
        return self._cont_dim

    def _build(self, space: S.Space) -> Any:
        if isinstance(space, S.Dict):
            return ("dict", [(k, self._build(s)) for k, s in space.spaces.items()])
        if isinstance(space, S.Tuple):
            return ("tuple", [self._build(s) for s in space.spaces])
        if isinstance(space, S.Box):
            if jnp.issubdtype(space.dtype, jnp.floating):
                leaf = _BoxLeaf(space, self._head_dim, self._cont_dim)
                self._head_dim += leaf.size
                self._cont_dim += leaf.size
                return ("leaf", leaf)
            leaf = _IntBoxLeaf(space, self._head_dim)
            self._head_dim += leaf.total_logits
            return ("leaf", leaf)
        if isinstance(space, S.Discrete):
            leaf = _DiscreteLeaf(space, self._head_dim)
            self._head_dim += leaf.n
            return ("leaf", leaf)
        if isinstance(space, S.MultiDiscrete):
            leaf = _MultiDiscreteLeaf(space, self._head_dim)
            self._head_dim += leaf.total_logits
            return ("leaf", leaf)
        raise TypeError(f"Unsupported action space type: {type(space)}")

    def sample(self, dp: DistParams, key: jax.Array) -> Any:
        def _rec(node, k):
            kind, payload = node
            if kind == "leaf":
                return payload.sample(dp, k)
            if kind == "dict":
                ks = jax.random.split(k, len(payload))
                return {name: _rec(child, ki) for (name, child), ki in zip(payload, ks)}
            if kind == "tuple":
                ks = jax.random.split(k, len(payload))
                return tuple(_rec(child, ki) for child, ki in zip(payload, ks))
            raise ValueError(kind)

        return _rec(self._tree, key)

    def mode(self, dp: DistParams) -> Any:
        def _rec(node):
            kind, payload = node
            if kind == "leaf":
                return payload.mode(dp)
            if kind == "dict":
                return {name: _rec(child) for name, child in payload}
            if kind == "tuple":
                return tuple(_rec(child) for child in payload)
            raise ValueError(kind)

        return _rec(self._tree)

    def log_prob(self, dp: DistParams, action: Any) -> jax.Array:
        lead = dp.head.shape[:-1]

        def _rec(node, act):
            kind, payload = node
            if kind == "leaf":
                return payload.log_prob(dp, act)
            if kind == "dict":
                if not hasattr(act, "keys"):
                    act = act._asdict()
                total = jnp.zeros(lead, jnp.float32)
                for name, child in payload:
                    total = total + _rec(child, act[name])
                return total
            if kind == "tuple":
                total = jnp.zeros(lead, jnp.float32)
                for child, ai in zip(payload, act):
                    total = total + _rec(child, ai)
                return total
            raise ValueError(kind)

        return _rec(self._tree, action)

    def entropy(self, dp: DistParams) -> jax.Array:
        lead = dp.head.shape[:-1]

        def _rec(node):
            kind, payload = node
            if kind == "leaf":
                return payload.entropy(dp)
            if kind == "dict":
                total = jnp.zeros(lead, jnp.float32)
                for _, child in payload:
                    total = total + _rec(child)
                return total
            if kind == "tuple":
                total = jnp.zeros(lead, jnp.float32)
                for child in payload:
                    total = total + _rec(child)
                return total
            raise ValueError(kind)

        return _rec(self._tree)

    # A "latent" has the structure of the action, but holds for every continuous part the Gaussian sample before
    # squashing ([..., size]). Discrete parts are the action itself.
    def _map(self, fn, *trees) -> Any:
        def _rec(node, xs):
            kind, payload = node
            if kind == "leaf":
                return fn(payload, *xs)
            if kind == "dict":
                xs = [x if hasattr(x, "keys") else x._asdict() for x in xs]
                return {name: _rec(child, [x[name] for x in xs]) for name, child in payload}
            return tuple(_rec(child, [x[i] for x in xs]) for i, child in enumerate(payload))

        return _rec(self._tree, trees)

    def _keys(self, key: jax.Array) -> Any:
        """The key of every leaf, split as in ``sample``."""
        def _rec(node, k):
            kind, payload = node
            if kind == "leaf":
                return k
            ks = jax.random.split(k, len(payload))
            if kind == "dict":
                return {name: _rec(child, ki) for (name, child), ki in zip(payload, ks)}
            return tuple(_rec(child, ki) for child, ki in zip(payload, ks))

        return _rec(self._tree, key)

    def sample_latent(self, dp: DistParams, key: jax.Array) -> Any:
        """The same draw as ``sample`` with the same key, before squashing."""
        return self._map(lambda f, k: f.sample_latent(dp, k) if isinstance(f, _BoxLeaf) else f.sample(dp, k), self._keys(key))

    def from_latent(self, latent: Any) -> Any:
        return self._map(lambda f, u: f.from_latent(u) if isinstance(f, _BoxLeaf) else u, latent)

    def latent_log_prob(self, dp: DistParams, latent: Any) -> jax.Array:
        """Log probability of the action ``from_latent(latent)``; exact for policies close to a bound as well."""
        parts: list[jax.Array] = []
        self._map(lambda f, u: parts.append(f.latent_log_prob(dp, u) if isinstance(f, _BoxLeaf) else f.log_prob(dp, u)), latent)
        return sum(parts, jnp.zeros(dp.head.shape[:-1], jnp.float32))

    def sample_and_log_prob(self, dp: DistParams, key: jax.Array) -> tuple[Any, jax.Array]:
        """Sample an action and return its exact log probability."""
        latent = self.sample_latent(dp, key)
        return self.from_latent(latent), self.latent_log_prob(dp, latent)

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
import os
import sys
from pathlib import Path
from typing import NamedTuple

# Without this flag a GPU can give two runs of one program other last digits, and a planner that picks the best of many samples then picks another one.
# Tests that compare runs bit for bit need it, and it must be set before JAX starts. A setting of your own comes later in the line and wins.
os.environ["XLA_FLAGS"] = f"--xla_gpu_deterministic_ops=true {os.environ.get('XLA_FLAGS', '')}".strip()

import jax
import jax.numpy as jnp
import pytest

# Ampere and later NVIDIA cards round float32 matrix products to about three digits unless asked not to.
# Tests that compare two ways of computing the same thing (scan against a step loop) then fail or pass
# depending on which test happened to set the flag first; set it once for every test.
jax.config.update("jax_default_matmul_precision", "highest")

from physical_gym.core import spaces as S  # noqa: E402
from physical_gym.core.batch import compact_apply  # noqa: E402
from physical_gym.core.env import Env  # noqa: E402


@pytest.fixture
def temporary_registrations(monkeypatch):
    """Keep test plugins out of later registry checks. Importing an example also caches it on its parent package."""
    from physical_gym import agents, envs
    from physical_gym.assim import wrapper
    from physical_gym.core import registry
    from physical_gym.mbrl import scenarios, train

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    for module, attrs in ((agents, ("ALGOS",)), (train, ("_ALGOS",)), (registry, ("_REGISTRY",)), (scenarios, ("_PAIRS",)),
                          (envs, ("PLANTS", "_MODULES", "_OPTIONS", "_TWINS", "NETWORKS"))):
        for attr in attrs:
            if hasattr(module, attr):
                monkeypatch.setattr(module, attr, getattr(module, attr).copy())
    monkeypatch.setattr(wrapper, "_VIEWS", {name: views.copy() for name, views in wrapper._VIEWS.items()})
    fresh = [n for n in ("own_algorithm", "own_environment", "estimates_only") if f"examples.{n}" not in sys.modules]
    yield
    for name in fresh:
        if sys.modules.pop(f"examples.{name}", None) is not None:
            delattr(sys.modules["examples"], name)


@pytest.fixture
def gym_registrations():
    registry = pytest.importorskip("gymnasium").registry
    before = set(registry)
    yield
    for name in registry.keys() - before:
        if name.startswith("physical_gym/"):
            del registry[name]


class CounterParams(NamedTuple):
    length: jax.Array
    gain: jax.Array


class CounterState(NamedTuple):
    t: jax.Array
    x: jax.Array


def _newton_sqrt(a, x0, n):
    def body(_, x):
        return 0.5 * (x + a / x)
    return jax.lax.fori_loop(0, n, body, x0)


class Counter(Env):
    """Deterministic toy: reward at step k (1-based) is k, episodes last params.length steps
    (truncation), obs carries a uniform draw from the step key so key handling is testable."""

    name = "counter"
    dt_s = 1.0

    def default_params(self):
        return CounterParams(jnp.int32(3), jnp.float32(1.0))

    def observation_space(self, params):
        return S.Dict({"x": S.Box(-jnp.inf, jnp.inf, ()), "t": S.Box(0, 1000, (), jnp.int32),
                       "u": S.Box(0.0, 1.0, ())})

    def action_space(self, params):
        return S.Box(-1.0, 1.0, ())

    def reset(self, key, params):
        s = CounterState(jnp.int32(0), jax.random.uniform(key))
        return s, self.observe(s, params, key)

    def observe(self, state, params, key):
        return {"x": state.x, "t": state.t, "u": jax.random.uniform(key)}

    def step(self, state, action, key, params):
        t = state.t + 1
        x = state.x + params.gain * action
        ns = CounterState(t, x)
        done = t >= params.length
        a = jnp.abs(x) + 1.0
        info = {"truncated": done, "converged": jnp.bool_(True), "sqrt": _newton_sqrt(a, a, 30),
                "costs": {"none": jnp.float32(0.0)}}
        return ns, self.observe(ns, params, key), t.astype(jnp.float32), done, info

    def frame(self, state, params):
        return {"x": state.x[None], "grid": jnp.full((2, 3), state.x)}

    def render_spec(self, params):
        return {"dt_s": 1.0, "geometry": {"type": "none"},
                "variables": {"x": {"unit": "1"}},
                "events": [{"type": "end", "info_key": "truncated"}]}


class CounterBatch(Counter):
    """Same as Counter but with a batch-level step: 2 Newton iterations for everybody, then the
    unconverged sub-batch continues on compacted chunks (the pattern for iterative solvers)."""

    traced_batch = 0

    def step_batch(self, states, actions, keys, params, batched_params=False):
        CounterBatch.traced_batch += 1
        pa = 0 if batched_params else None
        ns, obs, r, d, info = jax.vmap(super().step, in_axes=(0, 0, 0, pa))(states, actions, keys, params)
        a = jnp.abs(ns.x) + 1.0
        x = _newton_sqrt(a, a, 2)
        bad = jnp.abs(x * x - a) > 1e-6 * a

        def finish(a_, x_):
            return _newton_sqrt(a_, x_, 28)

        x = compact_apply(finish, bad, (a, x), x, chunk=2)
        info = dict(info, sqrt=x)
        return ns, obs, r, d, info


@pytest.fixture
def counter():
    return Counter()


@pytest.fixture
def counter_batch():
    return CounterBatch()

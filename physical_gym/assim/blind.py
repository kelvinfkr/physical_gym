# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Tuning an estimator without the plant's hidden truth.

The noise levels, priors and other settings of an estimator may come from a published source, from the readings
of the plant, or from episodes of the twin, whose truth is known. They may not be chosen by comparing the
estimate with the hidden state of the plant: coverage and error on the plant would then no longer be a test.

    with assim.no_plant_truth():            # every plant made in here shows its readings only
        settings = tune()

    python -m physical_gym.assim.blind script.py arg ...          # the same for a whole script

    assim.assert_blind_choice(tune)         # test: runs, and chooses the same settings, without the truth

Inside the block a plant still resets and steps as usual, so readings and actions can be recorded, but

* its state and sampled parameters are sealed objects: reading any attribute raises ``PlantTruthError``;
* ``belief_truth``, ``truth``, ``privileged``, ``frame`` and observation levels that show the state raise;
* rewards and costs are NaN and ``info`` is empty: both are computed from the hidden state.

Twins are left alone. This guards against mistakes, not against intent: code that takes JAX containers apart
can still reach the numbers.
"""
from __future__ import annotations

import contextlib
import importlib
import sys
from typing import Any, Callable, Iterable

import jax
import jax.numpy as jnp
import numpy as np

from ..core import registry
from ..core.env import Env, Wrapper

TRUTH_METHODS = ("belief_truth", "truth", "privileged", "frame")
OPEN_LEVELS = ("sensors", "belief")


class PlantTruthError(RuntimeError):
    """Hidden truth of a plant was asked for where only its readings are allowed."""


@jax.tree_util.register_pytree_node_class
class SealedState:
    """The state of a blind plant: can be passed on and stacked by JAX, not read."""
    __slots__ = ("_SealedState__s",)

    def __init__(self, s):
        object.__setattr__(self, "_SealedState__s", s)

    def tree_flatten(self):
        return (object.__getattribute__(self, "_SealedState__s"),), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(children[0])

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise PlantTruthError(f"the state of the plant is hidden while an estimator is tuned (asked for {name!r}); "
                              "use the readings, or episodes of the twin")

    def __getitem__(self, i):
        raise PlantTruthError("the state of the plant is hidden while an estimator is tuned")

    def __iter__(self):
        return self[0]

    __repr__ = lambda self: "SealedState(hidden)"


def _open(s):
    return object.__getattribute__(s, "_SealedState__s")


def _params(p):
    return _open(p) if isinstance(p, SealedState) else p


class BlindPlant(Wrapper):
    """A plant that gives its readings and nothing else. ``public_info``: entries of ``info`` that an operator
    knows too, for example that a batch has ended."""

    def __init__(self, env: Env, public_info: Iterable[str] = ()):
        super().__init__(env)
        if getattr(env, "obs_level", "sensors") not in OPEN_LEVELS:
            raise PlantTruthError(f"obs_level={env.obs_level!r} shows the hidden state of the plant")
        self.public_info = tuple(public_info)

    def __getattribute__(self, name):
        if name in TRUTH_METHODS:
            raise PlantTruthError(f"{name} of the plant is hidden while an estimator is tuned")
        return super().__getattribute__(name)

    @property
    def unwrapped(self):
        return self

    def sample_params(self, key):
        return SealedState(self.env.sample_params(key))

    def reset(self, key, params):
        s, obs = self.env.reset(key, _params(params))
        return SealedState(s), obs

    def step(self, state, action, key, params):
        s, obs, r, d, info = self.env.step(_open(state), action, key, _params(params))
        return SealedState(s), obs, jnp.full_like(r, jnp.nan), d, self._public(info)

    def _public(self, info):
        return {k: info[k] for k in self.public_info if k in info}

    def observe(self, state, params, key):
        return self.env.observe(_open(state), _params(params), key)

    @property
    def step_batch(self):
        inner = getattr(self.env, "step_batch", None)
        if inner is None:
            return None

        def step(states, actions, keys, params, batched_params=False):
            s, obs, r, d, info = inner(_open(states), actions, keys, _params(params), batched_params)
            return SealedState(s), obs, jnp.full_like(r, jnp.nan), d, self._public(info)
        return step


class _Sealing:
    """Stands for the entry point of a registered environment (a class or a function); calling it seals the plant."""

    def __init__(self, entry, guard):
        self.__dict__.update(_entry=entry, _made=guard(entry))

    def __call__(self, *a, **k):
        return self._made(*a, **k)

    def __getattr__(self, name):
        return getattr(self._entry, name)


class Sealed:
    """What ``no_plant_truth`` yields: how many plants were made and sealed so far. A check that sealed none has
    shown nothing about the plant, unless the tuner uses the twin only."""

    def __init__(self):
        self.sealed = 0


def is_plant(env) -> bool:
    """Everything that does not call itself a twin counts as a plant."""
    return getattr(env, "role", None) != "twin"


@contextlib.contextmanager
def no_plant_truth(makers: Iterable[str] = (), public_info: Iterable[str] = ()):
    """Every plant that ``make`` returns inside the block is a ``BlindPlant``.

    The registry is sealed below ``make``, so ``make`` works under whatever name and whenever it was imported.
    makers: further functions that build environments, as "module:function" (code that does not go through the
    registry); every module that has imported one of them by name gets the sealed one too. Environments that were
    built before the block, and classes that are called directly, stay open. Yields a ``Sealed`` count."""
    public_info = tuple(public_info)
    undo, count = [], Sealed()

    def guard(fn):
        def made(*a, **k):
            env = fn(*a, **k)
            if not isinstance(env, Env) or isinstance(env, BlindPlant) or not is_plant(env):
                return env
            count.sealed += 1
            return BlindPlant(env, public_info)
        return made

    def patch(owner, name, new):
        undo.append((owner, name, getattr(owner, name)))
        setattr(owner, name, new)
    load = registry._load
    try:
        patch(registry, "_load", lambda spec: _Sealing(load(spec), guard))
        for m in makers:
            mod, _, fn = m.partition(":")
            old = getattr(importlib.import_module(mod), fn)
            new = guard(old)
            for owner in list(sys.modules.values()):
                for name in [k for k, v in list(getattr(owner, "__dict__", {}).items()) if v is old]:
                    patch(owner, name, new)
        yield count
    finally:
        for owner, name, fn in reversed(undo):
            setattr(owner, name, fn)


def _same(a, b, rtol) -> bool:
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    if jax.tree.structure(a) != jax.tree.structure(b):
        return False
    return all(x == y if isinstance(x, str) else np.allclose(np.asarray(x, float), np.asarray(y, float), rtol=rtol, atol=0.0, equal_nan=False)
               for x, y in zip(la, lb))


def assert_blind_choice(tune: Callable[[], Any], *, makers: Iterable[str] = (), public_info: Iterable[str] = (), rtol: float = 0.0) -> Any:
    """``tune()`` builds its environments, records what it needs and returns the chosen settings. It must run
    without the truth of the plant and choose the same settings as with it. Returns the settings."""
    open_ = tune()
    try:
        with no_plant_truth(makers, public_info):
            blind = tune()
    except PlantTruthError as e:
        raise AssertionError(f"the tuning code reads the hidden truth of the plant: {e}") from e
    if not _same(open_, blind, rtol):
        raise AssertionError(f"the choice depends on rewards, costs or info of the plant: {open_} with them, {blind} without")
    return blind


def main(argv=None):
    """python -m physical_gym.assim.blind [--maker module:function ...] [--public-info name ...] script.py args..."""
    import argparse
    import runpy
    ap = argparse.ArgumentParser(description="Run a tuning script with every plant reduced to its readings.")
    ap.add_argument("--maker", action="append", default=[], help="module:function that builds environments without the registry")
    ap.add_argument("--public-info", action="append", default=[], help="entry of info that an operator knows as well")
    ap.add_argument("script")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    old, sys.argv = sys.argv, [a.script, *a.args]
    sys.path.insert(0, str(__import__("pathlib").Path(a.script).resolve().parent))
    try:
        with no_plant_truth(a.maker, a.public_info) as seen:
            runpy.run_path(a.script, run_name="__main__")
        print(f"blind check: {seen.sealed} plants sealed" + ("" if seen.sealed else
              " - the script made none through the registry or --maker; the check covers it only if it uses the twin alone"), file=sys.stderr)
    finally:
        sys.argv = old


if __name__ == "__main__":
    from physical_gym.assim.blind import main as _main      # the module object the errors and wrappers belong to
    _main()

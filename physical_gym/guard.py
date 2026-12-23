# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Applied to every method registered with `register_algo`, in `learn` and in `mbrl.train`: the plant can be used until `train` returns and not after,
and what `train` returns is checked. It catches mistakes. It cannot stop code that sets out to cheat, because everything runs in one process."""
from __future__ import annotations

import copy

import jax
import numpy as np

from .mbrl.plant import PrivilegedAccessError, Sealed


def _until_closed(plant):
    """A copy of the plant whose `reset` and `step` stop working after `close()`; the scorer's own access is left out."""
    lent, is_open = copy.copy(plant), [True]

    def allow(f):
        def call(*args, **kw):
            if not is_open[0]:
                raise PrivilegedAccessError("the plant can only be used during train()")
            return f(*args, **kw)
        return call

    def scored_step(*args, **kw):
        raise PrivilegedAccessError("scored_step is for scoring only")
    lent.reset, lent.step, lent.scored_step = allow(plant.reset), allow(plant.step), scored_step
    return lent, lambda: is_open.__setitem__(0, False)


def _count(used, name, default=None):
    n = np.asarray(used.get(name, default) if default is not None else used[name])
    if n.shape != () or n.dtype.kind not in "iu" or n < 0:
        raise ValueError(f"{name} must be a whole number of steps, not {used.get(name)!r}")
    return int(n)


def check_result(policy, snapshots, curves, used, budget: int) -> None:
    """The rules for what `train` returns, see docs/adding_an_algorithm.md."""
    if not isinstance(curves, dict) or not isinstance(used, dict):
        raise TypeError("train must return (policy, snapshots, dict of curves, dict of what was used)")
    missing = {"real_steps", "num_checkpoints", "checkpoint_real_steps"} - set(used)
    if missing:
        raise ValueError(f"what was used lacks {sorted(missing)}")
    real, n = _count(used, "real_steps"), _count(used, "num_checkpoints")
    for name in ("twin_steps", "model_steps"):
        _count(used, name, 0)
    if real > budget:
        raise RuntimeError(f"the method took {real} plant steps, the budget is {budget}")
    at = np.asarray(used["checkpoint_real_steps"])
    if n < 1 or at.shape != (n,) or (np.diff(at) < 0).any() or at[0] < 0 or at[-1] > real:
        raise ValueError(f"checkpoint_real_steps must hold {n} step counts in rising order, at most real_steps = {real}")
    sealed = lambda x: isinstance(x, Sealed)
    if any(map(sealed, jax.tree.leaves((policy, snapshots), is_leaf=sealed))):
        raise PrivilegedAccessError("the policy contains the state of a plant")
    if jax.tree.structure(policy) != jax.tree.structure(snapshots):
        raise ValueError("snapshots must have the structure of the policy")
    for p, s in zip(jax.tree.leaves(policy), jax.tree.leaves(snapshots)):
        if np.shape(s) != (n, *np.shape(p)):
            raise ValueError(f"snapshots need a leading axis of {n} checkpoints: a part of the policy has shape {np.shape(p)}, its snapshots {np.shape(s)}")


def guarded(train, make_act):
    """The two functions of an own method, with the rules applied."""
    def guarded_train(pair, cfg, key, steps):
        plant, close = _until_closed(pair.plant)
        try:
            out = train(pair._replace(plant=plant), cfg, key, steps)
        finally:
            close()
        if not isinstance(out, tuple) or len(out) != 4:
            raise TypeError("train must return (policy, snapshots, curves, used)")
        check_result(*out, steps)
        return out

    def guarded_make_act(pair, cfg):
        plant, close = _until_closed(pair.plant)
        close()
        return make_act(pair._replace(plant=plant), cfg)
    return guarded_train, guarded_make_act

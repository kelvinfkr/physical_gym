# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Several training runs in one compiled program: seeds and float settings are one batch axis.

    params, snaps, metrics, plant = run_many(make_train, pair, cfg, keys, budget, real, {"lr": [...], "gamma": [...]})

``make_train(pair, cfg, budget, real) -> (run, plan)`` with ``run(key)`` pure, as in ``mbpo.py``, ``pets.py`` and ``tdmpc.py``
(``dreamer.make_program`` returns the pair the other way round; wrap it). ``settings`` holds one value per run for fields of
``cfg``, or ``gamma`` of the pair. Such a field must enter the program only as a number in the arithmetic, never through a shape, a Python
``if`` or the static part of a returned pytree; the modules list the fields that qualify in ``TRACED``.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from physical_gym.leaderboard.precision import full_precision


def override(pair, cfg, h: dict):
    """The pair and the configuration with the settings ``h`` (tracers allowed) put in."""
    h = dict(h)
    if "gamma" in h:
        pair = pair._replace(gamma=h.pop("gamma"))
    return pair, dataclasses.replace(cfg, **h)


def program(make_train, pair, cfg, budget: int, real=None):
    """``f(key, h) -> run(key)`` for one run with settings ``h``."""
    def one(key, h):
        with jax.ensure_compile_time_eval():         # bounds of the spaces and schedules stay concrete
            run = make_train(*override(pair, cfg, h), budget, real)[0]
        return run(key)
    return one


@full_precision
def run_many(make_train, pair, cfg, keys, budget: int, real=None, settings: dict | None = None, devices=None):
    """All outputs of ``run`` with a leading axis over the runs. ``devices``: see ``over_runs``."""
    h = {k: jnp.asarray(v, jnp.float32) for k, v in (settings or {}).items()}
    return over_runs(program(make_train, pair, cfg, budget, real), devices)(jnp.asarray(keys), h)


def over_runs(one, devices=None):
    """``jit(vmap(one))``; with several ``devices`` the runs are dealt out in equal shares and every device works through its own
    without talking to the others. The number of runs must be a multiple of the number of devices."""
    if devices is None or len(devices) < 2:
        return jax.jit(jax.vmap(one))
    share = jax.sharding.PartitionSpec("runs")
    return jax.jit(jax.shard_map(jax.vmap(one), mesh=jax.sharding.Mesh(np.asarray(devices), ("runs",)), in_specs=share, out_specs=share))

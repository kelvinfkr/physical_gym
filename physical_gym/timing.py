# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""How the speed of an environment is measured, for every program that reports one.

Everything a step returns (observation, reward, end flags) goes into one running number per environment: what a program does not return, the
compiler leaves out, and with it the sensors or the state estimator. The numbers are not added over the batch, because a sum over the batch in
every step is a slow operation on a GPU and takes longer than a step of a cheap environment. One call lasts at least a second, five calls are
timed, the median counts. What the adding itself costs is measured with a second program that adds everything once more in another way.
"""
from __future__ import annotations

import os
import statistics
import subprocess
import time

import jax
import jax.numpy as jnp


def other_processes() -> int:
    """Other compute processes on the GPUs of this machine; 0 without nvidia-smi."""
    try:
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()
    except FileNotFoundError:
        return 0
    return max(len(q) - 1, 0) if jax.default_backend() == "gpu" else len([x for x in q if x != str(os.getpid())])


def throughput(step, state, args, batch: int, steps: int, *, restart: bool = False, call_s: float = 1.0, repeats: int = 5, overhead: bool = True) -> dict:
    """``step(state, t, key, args) -> (state, outputs)`` for the whole batch; every array in ``outputs`` has the batch as first axis. A stretch of
    ``steps`` steps is repeated inside the program until a call lasts ``call_s`` seconds, either going on from the state reached (the
    environment restarts its episodes itself) or, with ``restart``, from ``state`` each time. ``args`` (parameters, actions) are inputs of the
    program: as constants they could be folded away. -> rates in environment steps per second, and how they were measured."""
    dtype = jnp.result_type(float)

    def program(again: bool):
        def add(seen, out):
            for x in jax.tree.leaves(out):
                x = x.reshape(batch, -1).astype(dtype)
                seen = (seen[0] + x.sum(1), seen[1] + jnp.abs(x).sum(1) if again else seen[1])
            return seen

        def run(state, args, key, rounds):
            def stretch(i, c):
                keys = jax.random.split(jax.random.fold_in(key, i), steps)

                def one(c, tk):
                    s, out = step(c[0], tk[0], tk[1], args)
                    return (s, add(c[1], out)), None
                return jax.lax.scan(one, (state if restart else c[0], c[1]), (jnp.arange(steps), keys))[0]
            return jax.lax.fori_loop(0, rounds, stretch, (state, (jnp.zeros(batch, dtype), jnp.zeros(batch, dtype))))
        t = time.perf_counter()
        c = jax.jit(run).lower(state, args, jax.random.PRNGKey(1), jnp.int32(1)).compile()          # the number of rounds is an input: one compilation for any length
        return c, time.perf_counter() - t

    def call(c, i, rounds):
        t = time.perf_counter()
        out = jax.block_until_ready(c(state, args, jax.random.PRNGKey(i), jnp.int32(rounds)))
        return time.perf_counter() - t, out

    before = other_processes()
    c, compile_s = program(False)
    call(c, 1, 1)
    rounds, dt = 1, call(c, 1, 1)[0]
    while dt < call_s:
        rounds = max(rounds + 1, int(rounds * min(1.25 * call_s / dt, 100.0)) + 1)
        dt = call(c, 1, rounds)[0]
    twice = program(True)[0] if overhead else None
    if overhead:
        call(twice, 1, rounds)
    took, more = [], []
    for i in range(repeats):                      # in turns, so that a drift of the clocks meets both
        dt, (_, seen) = call(c, 2 + i, rounds)
        took.append(dt)
        if overhead:
            more.append(call(twice, 2 + i, rounds)[0])
    m, n = statistics.median(took), batch * steps * rounds
    mem, cost = c.memory_analysis(), c.cost_analysis() or {}
    return {"batch": batch, "steps_per_s": n / m, "lowest": n / max(took), "highest": n / min(took), "spread": (max(took) - min(took)) / m, "steps_per_call": steps * rounds, "call_s": m,
            "repeats": repeats, "adding_share": (statistics.median(more) - m) / m if overhead else None, "compile_s": compile_s, "finite": bool(jnp.isfinite(seen[0]).all()),
            "memory_mb": 0.0 if mem is None else (mem.temp_size_in_bytes + mem.output_size_in_bytes) / 2**20, "flops": float((cost[0] if isinstance(cost, list) else cost).get("flops", 0.0)),
            "other_processes": max(before, other_processes())}

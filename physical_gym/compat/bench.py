# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Environment throughput (steps per second, no learning), ours and Gymnasium's CPU vector environments.

    python -m physical_gym.compat.bench --out results.json                 # functional interface, device
    python -m physical_gym.compat.bench --gymnasium --out results_cpu.json # Gymnasium on the CPU
Only the pair of the README: --ids CartPole-v1 --sizes 1024 16384 65536 with --scan-only, or with --gymnasium --vector-only.

Same protocol for both: actions come from a pool of 16 pre-sampled batches (sampling is not timed),
finished episodes restart in the same step, and every returned observation is produced. Ours: one
compiled `lax.scan`; observations, final observations, rewards and flags are all added into one running
number per environment so that nothing can be optimised away. (Summing over the batch at every step would
instead time XLA's scalar reduction, which is slow for small batches.) Compilation is timed separately. Every rate of
a scan or of Gymnasium is the median of five timed calls, with the lowest and the highest; one call lasts at least a second on the
device and five seconds on the CPU. `adding_share` is what the adding up costs (physical_gym/timing.py). Gymnasium's NumPy CartPole restarts an episode in the step after its end (that step ignores the
action), ours restarts it in the same step.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np

IDS = ("CartPole-v1", "Pendulum-v1", "Acrobot-v1", "MountainCar-v0", "MountainCarContinuous-v0")
SIZES = (1024, 4096, 16384, 65536)
POOL = 16


def device_info() -> dict:
    """Device and library versions, for the record of a measurement."""
    d = jax.devices()[0]
    out = {"platform": d.platform, "device": d.device_kind, "jax": jax.__version__}
    if d.platform == "gpu":
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                           capture_output=True, text=True).stdout.split()
        out["other_gpu_processes"] = len([p for p in q if p != str(os.getpid())])
    return out


def functional(id: str, n: int, steps: int, double: bool = False, repeats: int = 5, call_s: float = 1.0) -> dict:
    """`n` auto-resetting environments in one compiled scan (timing.throughput)."""
    from ..envs.classic.parity import x64
    from ..timing import throughput
    from . import make_vec

    with x64(double):
        env, params = make_vec(id, n, dtype=jnp.float64 if double else jnp.float32)
        pool = jax.vmap(lambda k: env.sample_action(k, params))(jax.random.split(jax.random.PRNGKey(1), POOL))
        _, state = env.reset(jax.random.PRNGKey(0), params)

        def step(s, t, key, args):
            pool, params = args
            obs, s, r, term, trunc, info = env.step(key, s, pool[t % POOL], params)
            return s, (obs, info["final_obs"], r, term, trunc)
        r = throughput(step, state, (pool, params), n, steps, call_s=call_s, repeats=repeats)
    return {"id": id, "kind": "jax_scan", "num_envs": n, "dtype": "float64" if double else "float32", "steps": r["steps_per_call"], "steps_per_s": r["steps_per_s"], "min": r["lowest"], "max": r["highest"],
            "call_s": r["call_s"], "repeats": repeats, "adding_share": r["adding_share"], "compile_s": r["compile_s"], "autoreset": "same step", "finite": r["finite"], "program_memory_mb": r["memory_mb"]}


def _loop(envs, seconds: float, block=lambda x: None) -> tuple[float, int]:
    pool = [envs.action_space.sample() for _ in range(POOL)]
    envs.reset(seed=0)
    for t in range(3):
        block(envs.step(pool[t]))
    t0, k = time.perf_counter(), 0
    while k < 5 or time.perf_counter() - t0 < seconds:
        block(envs.step(pool[k % POOL]))
        k += 1
    return envs.num_envs * k / (time.perf_counter() - t0), k


def adapter(id: str, n: int, seconds: float = 3.0, output: str = "numpy") -> dict:
    """Our Gymnasium adapter called from a Python loop."""
    from . import GymnasiumVectorEnv

    envs = GymnasiumVectorEnv(id, n, autoreset_mode="same_step", output=output)
    rate, k = _loop(envs, seconds, jax.block_until_ready if output == "jax" else (lambda x: None))
    return {"id": id, "kind": f"adapter_{output}", "num_envs": n, "dtype": "float32", "steps": k, "steps_per_s": rate}


def gymnasium_cpu(id: str, n: int, mode: str, seconds: float = 5.0, repeats: int = 5) -> dict:
    """Gymnasium's own vector environments: mode "sync", "async" or "vector_entry_point"."""
    import gymnasium
    from gymnasium.vector import AutoresetMode

    kw = {} if mode == "vector_entry_point" else {"vector_kwargs": {"autoreset_mode": AutoresetMode.SAME_STEP}}
    envs = gymnasium.make_vec(id, num_envs=n, vectorization_mode=mode, **kw)
    runs = [_loop(envs, seconds) for _ in range(repeats)]
    rates, k = [x[0] for x in runs], runs[0][1]
    ar = str(envs.metadata.get("autoreset_mode"))
    envs.close()
    return {"id": id, "kind": f"gymnasium_{mode}", "num_envs": n, "dtype": "float64", "steps": k, "steps_per_s": statistics.median(rates),
            "min": min(rates), "max": max(rates), "call_s": seconds, "autoreset": ar}


def main():
    """Command line: measure the chosen environments and write the results as JSON."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out")
    ap.add_argument("--gymnasium", action="store_true")
    ap.add_argument("--steps", type=int, default=1000, help="steps of one stretch; it is repeated until a timed call lasts a second")
    ap.add_argument("--scan-only", action="store_true", help="skip the Gymnasium adapter")
    ap.add_argument("--vector-only", action="store_true", help="of Gymnasium only the NumPy vector environment of CartPole")
    ap.add_argument("--ids", nargs="*", default=IDS)
    ap.add_argument("--sizes", nargs="*", type=int, default=SIZES)
    a = ap.parse_args()
    rows, meta = [], {}

    def save():
        if a.out:
            with open(a.out, "w") as f:
                json.dump({**meta, "rows": rows}, f, indent=1)

    def add(r):
        rows.append(r)
        print(f"{r['id']:26s} {r['kind']:28s} {r['num_envs']:6d} {r['dtype']}  {r['steps_per_s']:.3e}", flush=True)
        save()

    if a.gymnasium:
        import gymnasium
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        cpu = [x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")][:1]
        quota = open("/sys/fs/cgroup/cpu.max").read().split() if os.path.exists("/sys/fs/cgroup/cpu.max") else ["max"]
        if quota[0] != "max":
            cores = min(cores, int(quota[0]) // int(quota[1]))
        meta.update(gymnasium=gymnasium.__version__, numpy=np.__version__, cpu=cpu, cores=cores, load_average_before=os.getloadavg()[0])
        for id in a.ids:
            for n in a.sizes:
                if not a.vector_only:
                    add(gymnasium_cpu(id, n, "sync"))
                if id == "CartPole-v1":
                    add(gymnasium_cpu(id, n, "vector_entry_point"))
            if not a.vector_only:
                add(gymnasium_cpu(id, max(cores - 1, 1), "async"))
        meta["load_average_after"] = os.getloadavg()[0]
        save()
        return
    meta.update(device_info())
    for id in a.ids:
        for n in a.sizes:
            for double in (False, True):
                add(functional(id, n, a.steps, double))
            if not a.scan_only:
                add(adapter(id, n))
                add(adapter(id, n, output="jax"))
    meta["other_gpu_processes_after"] = device_info().get("other_gpu_processes")
    save()


if __name__ == "__main__":
    main()

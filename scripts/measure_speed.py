# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Speed of any environment: random actions, episodes restart by themselves, no policy, no learning.

    python scripts/measure_speed.py --env adaptive-optics-v1 [--obs belief] [--num-envs 256 1024]

Every observation, reward and end flag is used, so the compiler cannot leave out the sensors or the state reconstruction. Compilation is not
counted; the median of five calls of at least a second is reported. Do this on a machine that does nothing else: `other_processes` tells."""
from __future__ import annotations

import argparse
import json

import jax

import physical_gym as pg
from physical_gym.timing import throughput

POOL = 16           # batches of actions, drawn before the clock starts


def measure(env: str, n: int, obs: str | None = None, steps: int = 1000, call_s: float = 1.0, repeats: int = 5) -> dict:
    """Speed of `n` parallel environments with random actions, from `repeats` timed calls."""
    envs, params = pg.make_vec(env, num_envs=n, **({} if obs is None else {"obs": obs}))
    pool = jax.vmap(lambda k: envs.sample_action(k, params))(jax.random.split(jax.random.PRNGKey(1), POOL))
    _, state = envs.reset(jax.random.PRNGKey(0), params)

    def step(s, t, key, args):
        pool, params = args
        o, s, reward, terminated, truncated, _ = envs.step(key, s, jax.tree.map(lambda a: a[t % POOL], pool), params)
        return s, (o, reward, terminated, truncated)
    r = throughput(step, state, (pool, params), n, steps, call_s=call_s, repeats=repeats)
    return {"env": env, "obs": obs or "default", "num_envs": n, **{k: r[k] for k in ("steps_per_s", "lowest", "highest", "adding_share", "compile_s", "finite", "other_processes")}}


def main(argv=None) -> list[dict]:
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True)
    ap.add_argument("--obs", help="sensors, belief or full")
    ap.add_argument("--num-envs", type=int, nargs="+", default=[256, 1024, 4096])
    a = ap.parse_args(argv)
    d = jax.devices()[0]
    print(f"{d.device_kind}, jax {jax.__version__}", flush=True)
    rows = []
    for n in a.num_envs:
        rows.append(measure(a.env, n, a.obs))
        print(json.dumps(rows[-1]), flush=True)
    return rows


if __name__ == "__main__":
    main()

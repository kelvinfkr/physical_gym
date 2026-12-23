# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Step-by-step comparison of the classic tasks with their Gymnasium originals (needs `gymnasium`).

    python -m physical_gym.envs.classic.parity --out parity.json

one_step    both simulators start from the same random state and take the same action
trajectory  both start from the same state and run freely under the same action sequence
Differences are absolute, in the units of the state / reward.

Two things to know when reading the numbers:
* Gymnasium's MountainCarContinuous stores its state as a 32-bit array after every step, and NumPy then
  carries out part of the next step in 32 bits. Here both sides round the state to 32 bits after each step
  (`ROUNDED`) and the reference receives it back as 64-bit numbers, so that the equations are compared.
* One Acrobot step (0.2 s, link speeds up to 28 rad/s) amplifies rounding strongly. `ulp_sensitivity` is
  how far Gymnasium's own result moves when its input changes by one unit in the last place.
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ...core import make

# id -> (low, high) of the random start states; wide enough to reach clipping, wrapping and termination
START = {
    "CartPole-v1": ([-2.5, -3.0, -0.22, -3.0], [2.5, 3.0, 0.22, 3.0]),
    "Pendulum-v1": ([-10.0, -8.0], [10.0, 8.0]),
    "Acrobot-v1": ([-3.14, -3.14, -12.0, -28.0], [3.14, 3.14, 12.0, 28.0]),
    "MountainCar-v0": ([-1.2, -0.07], [0.6, 0.07]),
    "MountainCarContinuous-v0": ([-1.2, -0.07], [0.6, 0.07]),
}
ROUNDED = ("MountainCarContinuous-v0",)


def x64(on: bool):
    """Context manager that switches 64-bit types on or off."""
    fn = getattr(jax, "enable_x64", None)
    if fn is None:
        from jax.experimental import enable_x64 as fn
    return fn(on) if on is not None else contextlib.nullcontext()


def random_actions(gym_env, shape, rng):
    """Discrete: uniform. Box: uniform over 1.5 times the range, so that clipping is exercised."""
    sp = gym_env.action_space
    if hasattr(sp, "n"):
        return rng.integers(0, sp.n, shape)
    return (rng.uniform(-1.5, 1.5, shape + sp.shape) * sp.high).astype(np.float64)


def gym_step(env, action):
    """One step of the raw Gymnasium environment: (state, reward, terminated)."""
    u = env.unwrapped
    a = action if np.ndim(action) else int(action)
    _, r, term, _, _ = u.step(a)
    x = np.array(u.state, np.float64)
    if u.spec.id in ROUNDED:
        u.state = x.copy()
    return x, float(r), bool(term)


def gym_set_state(env, x):
    """Put a Gymnasium environment into the state `x`."""
    u = env.unwrapped
    if hasattr(u, "steps_beyond_terminated"):
        u.steps_beyond_terminated = None
    u.state = np.array(x, np.float64)


def _ours(name, dtype):
    """(state vector, action) -> (state vector, reward, terminated) of our environment."""
    env = make(name, dtype=dtype)
    p = env.default_params()
    State = type(env.reset(jax.random.PRNGKey(0), p)[0])

    def step(x, a):
        s = State(*[x[i] for i in range(x.shape[0])], jnp.int32(0))
        s, obs, r, done, info = env.step(s, a, jax.random.PRNGKey(0), p)
        y = jnp.stack(s[:-1])
        if name in ROUNDED:
            y = y.astype(jnp.float32).astype(dtype)
        return y, r, info["terminated"]

    return step


def one_step(name, n=4000, seed=0, double=True):
    """Max absolute differences over `n` random states."""
    import gymnasium

    genv = gymnasium.make(name)
    genv.reset(seed=seed)
    rng = np.random.default_rng(seed)
    lo, hi = map(np.asarray, START[name])
    xs, acts = rng.uniform(lo, hi, (n, len(lo))), random_actions(genv, (n,), rng)
    ref = []
    for x, a in zip(xs, acts):
        gym_set_state(genv, x)
        ref.append(gym_step(genv, a))
    rx, rr, rt = (np.asarray(v) for v in zip(*ref))
    ulp = np.finfo(np.float64 if double else np.float32).eps
    moved = []
    for x, a in zip(xs, acts):
        gym_set_state(genv, x * (1 + ulp * rng.choice([-1.0, 1.0], len(x))))
        moved.append(gym_step(genv, a)[0])
    with x64(double):
        dtype = jnp.float64 if double else jnp.float32
        x, r, t = jax.jit(jax.vmap(_ours(name, dtype)))(jnp.asarray(xs, dtype), jnp.asarray(acts))
        x, r, t = np.asarray(x, np.float64), np.asarray(r, np.float64), np.asarray(t)
    return {"n": n, "state": float(np.max(np.abs(x - rx))), "reward": float(np.max(np.abs(r - rr))),
            "terminated_mismatches": int(np.sum(t != rt)), "terminated_fraction": float(np.mean(rt)),
            "ulp_sensitivity": float(np.max(np.abs(np.asarray(moved) - rx)))}


def trajectory(name, n=32, seed=0, double=True):
    """Free runs from Gymnasium's own reset states; compared while Gymnasium's episode lasts."""
    import gymnasium

    genv = gymnasium.make(name)
    limit = genv.spec.max_episode_steps
    rng = np.random.default_rng(seed)
    acts = random_actions(genv, (n, limit), rng)
    x0, ref, length, end = [], np.zeros((n, limit, len(START[name][0]))), np.zeros(n, int), np.zeros(n, bool)
    rew = np.zeros((n, limit))
    for i in range(n):
        genv.reset(seed=seed + i)
        x0.append(np.asarray(genv.unwrapped.state, np.float64))
        for t in range(limit):
            ref[i, t], rew[i, t], term = gym_step(genv, acts[i, t])
            length[i] = t + 1
            if term:
                end[i] = True
                break
    with x64(double):
        dtype = jnp.float64 if double else jnp.float32
        step = _ours(name, dtype)

        def run(x, a):
            def body(x, u):
                x, r, t = step(x, u)
                return x, (x, r, t)
            return jax.lax.scan(body, x, a)[1]

        x, r, t = jax.jit(jax.vmap(run))(jnp.asarray(np.stack(x0), dtype), jnp.asarray(acts))
        x, r, t = np.asarray(x, np.float64), np.asarray(r, np.float64), np.asarray(t)
    live = np.arange(limit)[None] < length[:, None]
    first = np.where(t.any(1), t.argmax(1) + 1, limit)
    worst = np.max(np.abs(x - ref) * live[..., None], axis=(1, 2))  # per episode
    return {"episodes": n, "steps": int(length.sum()), "state": float(worst.max()),
            "state_median_episode": float(np.median(worst)),
            "reward": float(np.max(np.abs(r - rew) * live)),
            "return": float(np.max(np.abs(np.sum((r - rew) * live, 1)))),
            "length_mismatches": int(np.sum((first != length) | (t.any(1) != end)))}


def rounding_sensitivity(name, n=32, seed=0, repeats=8):
    """How far Gymnasium's own episodes move when its state is changed by one unit in the last place after every step:
    the episodes of `trajectory` with the same seed, the largest change of state and reward over ``repeats`` draws of the
    signs. No other 64-bit program can be expected to follow it more closely than this over a whole episode."""
    import gymnasium

    genv = gymnasium.make(name)
    limit = genv.spec.max_episode_steps
    acts = random_actions(genv, (n, limit), np.random.default_rng(seed))

    def episode(i, rng):
        genv.reset(seed=seed + i)
        x, out = np.asarray(genv.unwrapped.state, np.float64), []
        for t in range(limit):
            x, r, term = gym_step(genv, acts[i, t])
            if rng is not None:
                x = np.nextafter(x, np.where(rng.random(x.shape) < 0.5, -np.inf, np.inf))
                gym_set_state(genv, x)
            out.append(np.append(x, r))
            if term:
                break
        return np.array(out)

    state = reward = 0.0
    for i in range(n):
        ref = episode(i, None)
        for k in range(repeats):
            d = episode(i, np.random.default_rng((seed, i, k)))
            m = min(len(d), len(ref))
            d = np.abs(d[:m] - ref[:m])
            state, reward = max(state, float(d[:, :-1].max())), max(reward, float(d[:, -1].max()))
    return {"state": state, "reward": reward}


def report(names=None, seed=0):
    """Largest differences from Gymnasium for every task."""
    import gymnasium

    out = {"gymnasium": gymnasium.__version__, "jax": jax.__version__, "device": jax.devices()[0].device_kind,
           "tasks": {}}
    for name in names or START:
        out["tasks"][name] = {
            f"{kind}_{prec}": fn(name, seed=seed, double=prec == "float64")
            for kind, fn in (("one_step", one_step), ("trajectory", trajectory))
            for prec in ("float64", "float32")}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    res = json.dumps(report(seed=a.seed), indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(res + "\n")
    print(res)

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Trajectory export: one replay directory per rollout.

    export_rollout(env, params, policy, key, steps, every, out_dir)

writes one replay directory:
  meta.json    scenario, render spec (geometry, layers, variables), dt, policy, seed, commit, and
               the binary layout of frames.bin
  frames.bin   float32 little-endian; element (frame f, variable v) starts at byte
               v.offset + f * v.stride and holds prod(v.shape) values in C order
               (layout "frame_major": stride = frame_bytes; "variable_major": stride = v.bytes)
  series.json  per-step scalars: reward, every scalar info entry, small actions, done
  events.json  discrete events from the env's render_spec["events"] (+ episode end)

The env must implement render_spec(params) and frame(state, params); observed_frame(obs, params)
is optional and is exported as extra variables prefixed "obs/".
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import operator
import os
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .env import Env, implements, tree_where
from .rollout import as_policy
from .wrappers import VecEnv

FORMAT = "physical_gym.rollout"
VERSION = 1
SCHEMA_VERSION = 1


def _flat_items(tree, prefix=""):
    """Flatten nested dicts / NamedTuples into {"a/b": leaf}."""
    out = {}
    if isinstance(tree, dict):
        items = tree.items()
    elif hasattr(tree, "_asdict"):
        items = tree._asdict().items()
    elif isinstance(tree, (tuple, list)):
        items = ((str(i), v) for i, v in enumerate(tree))
    else:
        return {prefix: tree}
    for k, v in items:
        out.update(_flat_items(v, f"{prefix}/{k}" if prefix else str(k)))
    return out


def _clean(x):
    """numpy -> JSON (non-finite -> None)."""
    a = np.asarray(x)
    if a.dtype == bool:
        return a.tolist()
    if np.issubdtype(a.dtype, np.integer):
        return a.tolist()
    a = a.astype(np.float64)
    if a.ndim == 0:
        v = float(a)
        return v if math.isfinite(v) else None
    return [_clean(v) for v in a]


def git_commit(path=None) -> str | None:
    """Short commit of the checkout at `path`, or None outside a repository."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=path or os.getcwd(),
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def export_rollout(env: Env, params, policy, key, steps: int, every: int, out_dir, *,
                   policy_params=None, policy_name: str | None = None, seed: int | None = None,
                   layout: str = "frame_major", stop_at_done: bool = True,
                   max_frames: int = 2000, extra_meta: dict | None = None,
                   estimator=None, estimator_params=None, obs_fn=None) -> dict:
    """Run ONE env (batch of 1, no auto-reset) for `steps` steps and write the replay directory.
    Frames are stored at reset, every `every` steps, and at the last exported step.
    Series and events are recorded every step.
    With stop_at_done, everything after the first done is dropped. Returns the meta dict.

    Digital twin (optional): with `estimator` (core.twin.Estimator), each step the TRUE state
    produces sensor records via obs_fn(state, params, key) (default env.synthetic_observations),
    the estimator predicts with the applied action under `estimator_params` (believed params,
    default = params) and updates with the records visible at that time (records arriving later
    are not buffered here). Exported: raw records in series ("twin/obs/*"), update statistics and
    validity flags ("twin/stats/*"), and frames "est/mean", "est/std" (estimated variables, in
    estimator.names order) so the viewer can show truth vs observed vs estimated."""
    if layout not in ("frame_major", "variable_major"):
        raise ValueError(layout)
    if not implements(env, "render_spec") or not implements(env, "frame"):
        raise TypeError(f"{env!r} does not implement render_spec/frame")
    steps = operator.index(steps)
    if steps < 0:
        raise ValueError("steps must be non-negative")
    every = max(1, int(every))
    chunk_size = min(every, max(1, steps))
    n_chunks, tail_steps = divmod(steps, chunk_size)
    full_steps = n_chunks * chunk_size
    planned_frames = n_chunks + bool(tail_steps) + 1
    if planned_frames > max_frames:
        raise ValueError(f"{planned_frames} frames > max_frames={max_frames}; increase `every`")
    policy = as_policy(policy)
    venv = VecEnv(env, 1)
    has_obs_frame = implements(env, "observed_frame")
    one = lambda t: jax.tree.map(lambda x: x[0], t)  # noqa: E731

    def frames(s, o):
        fr = {k: jnp.asarray(v, jnp.float32) for k, v in env.frame(one(s), params).items()}
        if has_obs_frame:
            fr.update({f"obs/{k}": jnp.asarray(v, jnp.float32)
                       for k, v in env.observed_frame(one(o), params).items()})
        return fr

    twin = estimator is not None
    if twin:
        from .env import unwrap_state
        from .twin import visible
        obs_fn = obs_fn or env.unwrapped.synthetic_observations
        est_p = params if estimator_params is None else estimator_params

    def est_frames(belief):
        if not twin:
            return {}
        sm = estimator.summary(belief)
        return {"est/mean": jnp.asarray(sm["mean"], jnp.float32), "est/std": jnp.asarray(sm["std"], jnp.float32)}

    def run(params_, pp, key):
        k_reset, k_loop, k_est = jax.random.split(key, 3)
        s, obs = venv.reset(k_reset, params_)
        carry = policy.init_carry(1)
        first = jnp.ones(1, bool)
        ended = jnp.zeros(1, bool)
        belief = estimator.init(k_est, est_p) if twin else ()

        def step(c, k):
            s, obs, carry, first, ended, belief, step_i = c
            k_pol, k_env, k_obs, k_pred, k_upd = jax.random.split(k, 5)
            carry = tree_where(first, policy.init_carry(1), carry)
            a, carry = policy.apply(pp, carry, obs, first, k_pol)
            s2, o2, r, d, info = venv.step(s, a, k_env, params_)
            s2, o2 = tree_where(ended, s, s2), tree_where(ended, obs, o2)
            r_out = jnp.where(ended[0], jnp.zeros_like(r[0]), r[0])
            d_out = ended[0] | d[0]
            step_next = jnp.where(ended[0], step_i, step_i + 1)
            rec = dict(reward=r_out, done=d_out, info=one(info), action=one(a))
            if twin:
                truth = unwrap_state(one(s2))
                recs = obs_fn(truth, params_, k_obs)
                dt_val = getattr(env, "dt_s", None)
                dt_f = jnp.float32(1.0 if dt_val is None else dt_val)
                t_s = step_next.astype(jnp.float32) * dt_f
                b_pred = estimator.predict(belief, one(a), t_s, k_pred, est_p)
                b_upd, stats = estimator.update(b_pred, recs, k_upd, est_p)
                belief = tree_where(ended[0], belief, b_upd)
                vis, _ = visible(recs, t_s)
                rec["twin"] = {"obs": {"sensor_id": recs.sensor_id, "value": recs.value,
                                       "observed_at": recs.observed_at, "arrived_at": recs.arrived_at,
                                       "visible": vis & ~ended[0]},
                               "stats": stats}
            return (s2, o2, carry, jnp.zeros(1, bool), ended | d, belief, step_next), rec

        def chunk(c, ks):
            c, recs = jax.lax.scan(step, c, ks)
            return c, (recs, {**frames(c[0], c[1]), **est_frames(c[5])})

        # Preserve the key sequence of the padded scan used by existing replays.
        ks = jax.random.split(k_loop, (planned_frames - 1) * every)[:steps]
        chunk_keys = ks[:full_steps].reshape((n_chunks, chunk_size) + ks.shape[1:])
        f0 = {**frames(s, obs), **est_frames(belief)}
        initial = (s, obs, carry, first, ended, belief, jnp.int32(0))
        c, (recs, fr) = jax.lax.scan(chunk, initial, chunk_keys)
        recs = jax.tree.map(lambda x: x.reshape((full_steps,) + x.shape[2:]), recs)
        if tail_steps:
            _, (tail_recs, final_frame) = chunk(c, ks[full_steps:])
            recs = jax.tree.map(lambda x, y: jnp.concatenate((x, y)), recs, tail_recs)
            fr = jax.tree.map(lambda x, y: jnp.concatenate((x, y[None])), fr, final_frame)
        return f0, recs, fr

    f0, recs, fr = jax.device_get(jax.jit(run)(params, policy_params, key))

    done = np.asarray(recs["done"])
    end = int(np.argmax(done)) + 1 if done.any() else steps
    n_valid = end if stop_at_done else steps
    recs = jax.tree.map(lambda x: x[:n_valid], recs)
    if end < n_valid:
        for name in ("info", "action", "twin"):
            if name in recs:
                recs[name] = jax.tree.map(lambda x: np.concatenate((x[:end], np.zeros_like(x[end:]))), recs[name])

    spec = env.render_spec(params)
    dt = spec.get("dt_s", getattr(env, "dt_s", None))
    # ---- frames
    names = sorted(f0)
    frame_steps = list(range(0, n_valid + 1, every))
    if frame_steps[-1] < n_valid:
        # After an early stop, the next captured frame holds the frozen terminal state.
        frame_steps.append(n_valid)
    n_frames = len(frame_steps)
    stacks = {k: np.concatenate([f0[k][None], fr[k][:n_frames - 1]]) for k in names}
    sizes = {k: int(np.prod(stacks[k].shape[1:], dtype=np.int64)) for k in names}
    frame_bytes = 4 * sum(sizes.values())
    var_meta, off = [], 0
    for k in names:
        if layout == "frame_major":
            v = dict(name=k, shape=list(stacks[k].shape[1:]), size=sizes[k], offset=off,
                     stride=frame_bytes)
            off += 4 * sizes[k]
        else:
            v = dict(name=k, shape=list(stacks[k].shape[1:]), size=sizes[k], offset=off,
                     stride=4 * sizes[k])
            off += 4 * sizes[k] * n_frames
        data = stacks[k]
        fin = data[np.isfinite(data)]
        v["data_range"] = [float(fin.min()), float(fin.max())] if fin.size else None
        var_meta.append(v)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if layout == "frame_major":
        buf = np.concatenate([stacks[k].reshape(n_frames, -1) for k in names], axis=1)
    else:
        buf = np.concatenate([stacks[k].reshape(-1) for k in names])
    np.ascontiguousarray(buf, dtype="<f4").tofile(out / "frames.bin")

    # ---- series
    series = {"step": list(range(1, n_valid + 1))}
    if dt is not None:
        series["time_s"] = [float(dt) * t for t in range(1, n_valid + 1)]
    series["reward"] = _clean(recs["reward"])
    series["done"] = _clean(recs["done"])
    skip = {"terminal_obs", "privileged"}
    for k, v in _flat_items(recs["info"], "info").items():
        if k.split("/")[1] in skip:
            continue
        v = np.asarray(v)
        if v.ndim == 1:
            series[k] = _clean(v)
    if twin:
        for k, v in _flat_items(recs["twin"], "twin").items():
            series[k] = _clean(np.asarray(v))
    for k, v in _flat_items(recs["action"], "action").items():
        v = np.asarray(v)
        if len(v) and v[0].size <= 64:
            series[k] = _clean(v.reshape(len(v), -1) if v.ndim > 1 else v)
    # ---- events
    events = []
    flat_info = _flat_items(recs["info"])
    for ev in spec.get("events", []):
        arr = flat_info.get(ev["info_key"])
        if arr is None:
            continue
        arr = np.asarray(arr)
        for t in range(end):
            x = arr[t]
            if x.ndim == 0:
                if x:
                    events.append(_event(ev, t + 1, dt, value=x))
            else:
                for idx in zip(*np.nonzero(x)):
                    events.append(_event(ev, t + 1, dt, value=x[idx], where=[int(i) for i in idx]))
    if end and done[end - 1]:
        trunc = np.asarray(flat_info.get("truncated", np.zeros(n_valid, bool)))[end - 1]
        events.append(dict(step=end, time_s=None if dt is None else float(dt) * end,
                           type="truncated" if trunc else "terminated",
                           label="episode end (time limit)" if trunc else "episode end"))
    events.sort(key=lambda e: e["step"])

    meta = {
        "format": FORMAT, "version": VERSION, "schema_version": SCHEMA_VERSION, "scenario": env.name,
        "obs_level": getattr(env, "obs_level", None),
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "commit": git_commit(Path(__file__).resolve().parent),
        "policy": policy_name, "seed": seed, "dt_s": dt, "steps": n_valid, "every": every,
        "render": _jsonify(spec),
        "frames": {"file": "frames.bin", "dtype": "float32", "byte_order": "little",
                   "layout": layout, "count": n_frames, "frame_bytes": frame_bytes,
                   "step_index": frame_steps, "variables": var_meta},
        "series_file": "series.json", "events_file": "events.json",
        "twin": None if not twin else {
            "estimated_variables": list(getattr(estimator, "names", ())),
            "sensors": (env.unwrapped.sensor_registry().to_dict()
                        if hasattr(env.unwrapped, "sensor_registry") else None)},
        **(extra_meta or {}),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "series.json").write_text(json.dumps(series))
    (out / "events.json").write_text(json.dumps(events, indent=1))
    return meta


def _event(ev, step, dt, value, where=None):
    e = {"step": step, "time_s": None if dt is None else float(dt) * step, "type": ev["type"],
         "label": ev.get("label", ev["type"]), "value": _clean(value)}
    if where is not None:
        e["where"] = {"set": ev.get("location"), "index": where}
    return e


def _jsonify(x):
    if isinstance(x, dict):
        return {str(k): _jsonify(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonify(v) for v in x]
    if isinstance(x, (np.ndarray, jax.Array, np.generic)):
        return _clean(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def load_rollout(out_dir):
    """Read a replay directory back: (meta, {variable: array[count, *shape]}, series, events)."""
    out = Path(out_dir)
    meta = json.loads((out / "meta.json").read_text())
    fm = meta["frames"]
    raw = np.fromfile(out / fm["file"], dtype="<f4").tobytes()
    frames = {}
    for v in fm["variables"]:
        arr = np.empty((fm["count"], v["size"]), np.float32)
        for f in range(fm["count"]):
            start = v["offset"] + f * v["stride"]
            arr[f] = np.frombuffer(raw, "<f4", v["size"], start)
        frames[v["name"]] = arr.reshape([fm["count"]] + v["shape"])
    series = json.loads((out / meta["series_file"]).read_text())
    events = json.loads((out / meta["events_file"]).read_text())
    return meta, frames, series, events

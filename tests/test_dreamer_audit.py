# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Overlapping windows, schedule and random keys."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.mbrl import dreamer as D
from physical_gym.mbrl import make_pair

from dreamer_tiny import KEY, TINY


def test_overlapping_windows_leave_the_state_of_the_last_one():
    """Both parts of a stored state come from the same window, on every device: the last window that holds the row."""
    b, length, cap, cfg = 32, 31, 100, D.Config(deter=512)
    buf = D.replay_init(2, cap, 3, 1, cfg)
    e = jnp.arange(b) % 2
    write = jax.jit(D.replay_write_latents)
    for seed in range(5):
        start = np.random.default_rng(seed).integers(0, cap, b)          # the ring closes inside some windows
        rows = (start[:, None] + np.arange(length)) % cap
        mark = np.broadcast_to(np.arange(1, b + 1)[:, None, None], (b, length, 1))
        out = write(buf, e, jnp.asarray(rows), jnp.broadcast_to(mark, (b, length, 512)).astype(jnp.float32),
                    jnp.broadcast_to(mark, (b, length, 32)), True)
        want = np.zeros((2, cap), int)
        for w in range(b):
            want[w % 2, rows[w]] = w + 1
        assert np.array_equal(np.asarray(out.deter), np.broadcast_to(want[..., None], out.deter.shape))
        assert np.array_equal(np.asarray(out.stoch), np.broadcast_to(want[..., None], out.stoch.shape))
    kept = write(buf, e, jnp.asarray(rows), jnp.ones((b, length, 512)), jnp.ones((b, length, 32), int), False)
    assert not kept.deter.any() and not kept.stoch.any()


@pytest.mark.parametrize("repeat", [1, 3])
def test_number_of_checkpoints_does_not_change_the_training(repeat):
    plans = [D.plan(dataclasses.replace(TINY, num_checkpoints=c, action_repeat=repeat), 1001, 40) for c in (1, 2, 7, 10)]
    for k in ("real_steps", "gradient_steps", "cycles", "warmup_iters", "replay_rows"):
        assert len({p[k] for p in plans}) == 1, (k, [p[k] for p in plans])
    assert [p["num_checkpoints"] for p in plans] == [1, 2, 7, 10]


def test_checkpoints_that_do_not_divide_the_cycles():
    cfg = dataclasses.replace(TINY, num_checkpoints=3)
    budget = next(b for b in range(300, 330) if D.plan(dataclasses.replace(TINY, num_checkpoints=1), b, 40)["cycles"] % 3 == 2)
    policy, snaps, metrics, usage = D.train(make_pair("toy-tank-v1", obs_level="sensors"), cfg, KEY, budget)
    assert len(metrics["skipped"]) == usage["plan"]["cycles"] and len(snaps.obs_mean) == 3
    assert usage["checkpoint_real_steps"][-1] == usage["real_steps"]
    assert all(np.array_equal(a[-1], b) for a, b in zip(jax.tree.leaves(snaps), jax.tree.leaves(policy)))


def test_warm_up_is_counted_in_plant_steps():
    for repeat in (1, 2, 4):
        p = D.plan(D.Config(num_envs=8, warmup_steps=800, action_repeat=repeat, batch_length=16), 100_000)
        assert p["warmup_iters"] * p["num_envs"] * repeat == 800

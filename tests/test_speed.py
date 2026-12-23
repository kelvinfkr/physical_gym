# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The timing program runs on every kind of environment and gives a rate; nothing is said about how fast this machine is."""
from pathlib import Path

import pytest


@pytest.mark.parametrize("env, obs", [("toy-tank-v1", None), ("toy-tank-v1", "belief"), ("CartPole-v1", None)])
def test_speed_is_measured(env, obs, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.measure_speed import measure
    r = measure(env, 4, obs, steps=10, call_s=0.01, repeats=2)
    assert r["finite"] and 0 < r["lowest"] <= r["steps_per_s"] <= r["highest"]

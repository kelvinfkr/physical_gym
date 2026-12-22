# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Different numerical hyperparameters for runs that are trained in one ``vmap``.

A learner lists in its module-level ``TRACED`` the config fields that may differ between runs;
``overrides[i]`` is a dict of such fields for run ``i``."""
from __future__ import annotations

from typing import Sequence

import jax.numpy as jnp


def stack_overrides(cfg, traced: Sequence[str], overrides: Sequence[dict] | None, runs: int) -> dict:
    """-> ``{field: [runs] array}`` for the fields that occur in ``overrides`` (the others stay constants)."""
    ov = [{}] * runs if overrides is None else list(overrides)
    if len(ov) != runs:
        raise ValueError(f"need one override dict per run: got {len(ov)} for {runs} runs")
    unknown = {k for o in ov for k in o} - set(traced)
    if unknown:
        raise ValueError(f"{sorted(unknown)} cannot differ between runs; allowed: {sorted(traced)}")
    kind = lambda k: jnp.bool_ if isinstance(getattr(cfg, k), bool) else jnp.float32
    return {k: jnp.asarray([o.get(k, getattr(cfg, k)) for o in ov], kind(k)) for k in sorted({k for o in ov for k in o})}

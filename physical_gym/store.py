# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Keep a training state or a policy's weights in a file, to go on in another process."""
from __future__ import annotations

import copyreg
import pickle
from pathlib import Path

import jax

from .mbrl.plant import Sealed, _open

copyreg.pickle(Sealed, lambda s: (Sealed, (_open(s),)))         # the state of a plant is stored as it is and stays sealed after loading


def save(path, tree) -> None:
    """Write any pytree of arrays, e.g. `log["state"]`, with the state of the plant inside."""
    Path(path).write_bytes(pickle.dumps(jax.device_get(tree)))


def load(path):
    """Read what `save` wrote. The format is pickle, which can run code: open your own files only."""
    return pickle.loads(Path(path).read_bytes())

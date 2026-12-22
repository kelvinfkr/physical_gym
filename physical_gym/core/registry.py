# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Name -> environment registry.

    register("my-env-v0", "mypkg.module:MyEnv", default_kwarg=1)
    env = make("my-env-v0", **overrides)

Entry points are imported lazily. `path` optionally names a directory added to sys.path before
the import (for environments that live outside an installed package).
"""
from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class EnvSpec:
    """Entry of the registry."""
    name: str
    entry_point: str | Callable
    kwargs: dict = field(default_factory=dict)
    path: str | None = None
    description: str = ""
    requires: tuple = ()


_REGISTRY: dict[str, EnvSpec] = {}


def register(name: str, entry_point: str | Callable, *, path: str | Path | None = None,
             description: str = "", requires: tuple = (), **kwargs) -> None:
    """Add an environment under `name`; `entry_point` is a constructor or "module:attribute", `kwargs` its default options."""
    if name in _REGISTRY:
        raise ValueError(f"environment {name!r} is already registered")
    _REGISTRY[name] = EnvSpec(name, entry_point, kwargs, None if path is None else str(path),
                              description, tuple(requires))


def _load(spec: EnvSpec):
    if callable(spec.entry_point):
        return spec.entry_point
    if spec.path is not None:
        if not Path(spec.path).is_dir():
            raise ImportError(f"{spec.name}: directory {spec.path} not found")
        if spec.path not in sys.path:
            sys.path.insert(0, spec.path)
    mod, _, attr = spec.entry_point.partition(":")
    return getattr(importlib.import_module(mod), attr)


def make(name: str, **kwargs) -> Any:
    """Instantiate a registered environment; kwargs override the registered defaults."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown environment {name!r}; registered: {sorted(_REGISTRY)}")
    spec = _REGISTRY[name]
    return _load(spec)(**{**spec.kwargs, **kwargs})


def registered() -> dict[str, EnvSpec]:
    """All registered environments by name."""
    return dict(_REGISTRY)

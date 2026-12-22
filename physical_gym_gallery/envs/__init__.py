"""Built-in environments. Each one is registered twice: `<name>-v0` is the plant (what a policy is
scored on) and `<name>-twin-v0` is a mechanistic model of it with registered errors."""
import importlib

from ..core.registry import register, registered

_MODULES = {}
PLANTS = []        # names of the plants, in order of registration


def _register_pair(name: str, module: str, description: str) -> None:
    path = f"{__name__}.{module}"
    register(f"{name}-v0", f"{path}:make_env", description=description, role="plant")
    register(f"{name}-twin-v0", f"{path}:make_env", description=f"twin of {name}-v0", role="twin")
    _MODULES[name] = path
    PLANTS.append(f"{name}-v0")


def _module(name: str):
    base = name.removesuffix("-v0").removesuffix("-twin")
    if base not in _MODULES:
        raise KeyError(f"unknown environment {name!r}; registered: {sorted(registered())}")
    return importlib.import_module(_MODULES[base])


def baselines(name: str) -> dict:
    """{"random": Policy, "rule": Policy, "twin_mpc": Policy} for the plant `name`."""
    return _module(name).baselines()


def mismatch(name: str) -> dict:
    """The registered differences between plant and twin."""
    return dict(_module(name).MISMATCH)


_register_pair("toy-tank", "toy_tank", "one-tank level control with a delayed, sampled gauge (tutorial)")

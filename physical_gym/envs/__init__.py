# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The environments and their registration. Each one is registered twice: `<name>-v<k>` is the plant (what a policy is
scored on) and `<name>-twin-v<k>` is a mechanistic model of it with registered errors. The two versions are the same unless the registration says otherwise."""
import importlib
import re
import sys
from typing import Callable, NamedTuple

from ..core.registry import register, registered

_MODULES = {}       # plant -> module that defines it
_OPTIONS = {}       # plant -> constructor arguments of that name (several names can share a module)
_TWINS = {}         # plant -> name of its twin, where the version of the twin differs from that of the plant
PLANTS = []        # physics environments: names of the plants, in order of registration
NETWORKS = {}      # environment whose physics is a trained network -> the plant it is a model of
RENAMED = {}       # earlier name of a plant -> its name now; the environment is the same
# practice tasks, same constants as in Gymnasium; the first two have a twin
CLASSIC = ("CartPole-v1", "Pendulum-v1", "Acrobot-v1", "MountainCar-v0", "MountainCarContinuous-v0")
FULLY_OBSERVED = ("Pendulum-v1",)            # practice tasks that `learn` accepts (continuous action and a twin)


def twin_name(name: str) -> str:
    """'toy-tank-v1' -> 'toy-tank-twin-v1'."""
    return _TWINS.get(name) or re.sub(r"-v(\d+)$", r"-twin-v\1", name)


def plant_name(name: str) -> str:
    """'toy-tank-twin-v1' -> 'toy-tank-v1'; the name of a plant stays."""
    return next((p for p, t in _TWINS.items() if t == name), None) or re.sub(r"-twin(-v\d+)$", r"\1", name)


def episode_steps(env) -> int:
    """Time limit of one episode, in steps: `horizon` or `max_steps` of the parameters, else `max_steps` of the environment."""
    p = env.default_params()
    return int(next(getattr(x, k) for x, k in ((p, "horizon"), (p, "max_steps"), (env, "max_steps")) if hasattr(x, k)))


def register_env(name: str, module, description: str = "", twin: str = "", **options) -> None:
    """Make your own environment available under `name` ("...-v<k>") to every function of this package, without a change to the package.

    `module` is an imported module, or its import path. It defines `make_env(role=, obs_level=, ...)`, `MISMATCH` and `baselines()`, see
    docs/adding_an_environment.md. `options` go to `make_env` and `baselines`. The twin gets the name "...-twin-v<k>", or `twin`
    if its version differs. Then run `check_env(name)`."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+-v\d+", name) or re.search(r"-twin-v\d+$", name):
        raise ValueError(f"{name!r}: the name must end in a version, like my-env-v0; the twin is registered with it")
    twin, same = twin or twin_name(name), re.sub(r"-v(\d+)$", r"-twin-v\1", name)
    if re.sub(r"\d+$", "", twin) != re.sub(r"\d+$", "", same):
        raise ValueError(f"{twin!r}: the twin of {name} may differ from {same} in the version only")
    taken = [n for n in (name, twin) if n in registered()]
    if taken:
        raise ValueError(f"already registered: {taken}. Choose a new ID or restart the kernel and import the module once under one name.")
    if "role" in options:
        raise ValueError("role is set by the package: leave it out of the options")
    if twin != same:
        _TWINS[name] = twin
    path = module if isinstance(module, str) else module.__name__
    register(name, f"{path}:make_env", description=description, role="plant", **options)
    register(twin, f"{path}:make_env", description=f"twin of {name}", role="twin", **options)
    _MODULES[name], _OPTIONS[name] = path, options
    PLANTS.append(name)


def _register_pair(name: str, module: str, description: str, **options) -> None:
    register_env(name, f"{__name__}.{module}", description, **options)


def load_plugins() -> list[str]:
    """Import every installed package that names a module in the entry point group "physical_gym"; importing it registers its
    environments and methods. The command lines do this at the start. In your own program `import` the package, or call this."""
    from importlib.metadata import entry_points
    found = list(entry_points(group="physical_gym"))
    for plugin in found:
        plugin.load()
    return [plugin.name for plugin in found]


def import_modules(names) -> None:
    """What the command lines do first: load the installed plugins and the modules named with --import, from the working directory too."""
    load_plugins()
    if names and "" not in sys.path:
        sys.path.insert(0, "")
    for name in names:
        importlib.import_module(name)


def _module(name: str):
    base = plant_name(NETWORKS.get(name, name))
    if base not in _MODULES:
        raise KeyError(f"unknown environment {name!r}; registered: {sorted(registered())}")
    return importlib.import_module(_MODULES[base])


def baselines(name: str) -> dict:
    """{"random": Policy, "rule": Policy, "twin_mpc": Policy} for the plant `name`; practice tasks have
    only "random"."""
    name = NETWORKS.get(name, name)
    if name in CLASSIC or (name not in _MODULES and name in registered()):
        from ..core import make, random_policy
        env = make(name)
        if hasattr(env, "baselines"):
            return env.baselines()
        return {"random": random_policy(env, env.default_params())}
    return _module(name).baselines(**_OPTIONS[name])


def mismatch(name: str) -> dict:
    """The registered differences between plant and twin."""
    if name in NETWORKS:
        from .pinn import NETWORK_MISMATCH
        return {**mismatch(NETWORKS[name]), **NETWORK_MISMATCH[name]}
    if name in CLASSIC or (plant_name(name) not in _MODULES and name in registered()):
        from ..core import make
        return dict(getattr(make(name), "MISMATCH", {}))
    return dict(_module(name).MISMATCH)


def learner_defaults(name: str, algo: str, on: str | None = None) -> dict:
    """Settings an environment recommends for `learn`, on top of the general ones. For a correction of controller `on` an entry
    "<algo>_on_<controller>", such as "cem_on_rule", takes the place of the one for `algo`."""
    given = {} if name in CLASSIC else getattr(_module(name), "LEARNER_DEFAULTS", {})
    return dict(given.get(f"{algo}_on_{on}", given.get(algo, {})))


class LearnerHooks(NamedTuple):
    """How a neural network meets an environment whose raw readings or actions suit it badly. The environment itself, its rules and its
    planners are not affected. Each one is an optional function of the environment's module.

      learner_view(obs) -> vector                 what the network sees instead of the flattened observation
      learner_action(u, obs) -> u                 what its output in [-1, 1]^d means; not used for a correction on top of a controller.
                                                  With an argument `smooth`, True is passed for a twin with smoothed costs
      controller_executed(memory, action) -> memory    tells a controller that runs a filter which action was really taken"""
    view: Callable | None = None
    action: Callable | None = None
    executed: Callable | None = None


def learner_hooks(name: str) -> LearnerHooks:
    name = NETWORKS.get(name, name)
    if plant_name(name) not in _MODULES:          # practice tasks, and an environment object that was never registered
        return LearnerHooks()
    return LearnerHooks(*(getattr(_module(name), k, None) for k in ("learner_view", "learner_action", "controller_executed")))


_register_pair("battery-fastcharge-v1", "battery_fastcharge", "fast charge of a lithium-ion cell without lithium plating")
# every constructor argument is written out: a later change of a default must not change a released version
_AO = dict(obs_level="sensors", reward="wavefront", mismatch="default", episode_frames=1000, screen_seed=0, estimator_settings="v1")
_register_pair("adaptive-optics-v1", "adaptive_optics", "500 Hz control of the 60-electrode deformable mirror of an 8 m telescope",
               n_modes=None, **_AO)
_register_pair("adaptive-optics-modal14-v1", "adaptive_optics", "the same telescope, 14 mirror modes: the small version", n_modes=14, **_AO)
_register_pair("rocket-landing-v1", "rocket_landing", "landing of a returning rocket booster on a moving deck", twin="rocket-landing-twin-v2", action_mode="guidance", max_ignitions=1)
_TOKAMAK = dict(obs_level="sensors", grid="33x65", episode="full")
_register_pair("tokamak-v2", "tokamak", "position, shape and current of a tokamak plasma at 10 kHz, free-boundary equilibrium with a vertical instability",
               config="limited", **_TOKAMAK)
_register_pair("tokamak-lsn-v2", "tokamak", "the same tokamak with a diverted plasma (lower single null): four times more unstable, one coil near its limit",
               config="lsn", **_TOKAMAK)
_register_pair("loon-balloon-v2", "loon_balloon", "station keeping of a stratospheric balloon that can only choose its altitude",
               obs_level="sensors", wind="synthetic", members=32, smooth_edge_km=0.0)
_register_pair("toy-tank-v1", "toy_tank", "one-tank level control with a delayed, sampled gauge (tutorial)")
for _name, _of, _fn, _text in (("battery-fastcharge-pinn-v1", "battery-fastcharge-v1", "make_battery", "one time step of the cell by a network trained on its equations"),
                               ("adaptive-optics-pinn-v1", "adaptive-optics-v1", "make_optics", "motion of the turbulence by a network trained on the transport equation"),
                               ("rocket-landing-pinn-v1", "rocket-landing-v1", "make_rocket", "one step of the flight by a network trained on the equations of motion"),
                               ("tokamak-pinn-v2", "tokamak-v2", "make_tokamak", "force balance by a network trained on the Grad-Shafranov residual"),
                               ("loon-balloon-pinn-v2", "loon-balloon-v2", "make_loon", "half an hour of the vehicle by a network trained on its equations")):
    register(_name, f"{__name__}.pinn:{_fn}", description=f"model of {_of}: {_text} (experimental, docs/envs/pinn.md)")
    NETWORKS[_name] = _of
RENAMED["toy-tank-v0"] = "toy-tank-v1"
for _old, _new in RENAMED.items():
    for _name, _as, _role in ((_old, _new, "plant"), (twin_name(_old), twin_name(_new), "twin")):
        register(_name, f"{_MODULES[_new]}:make_env", role=_role, description=f"earlier name of {_as}", **_OPTIONS[_new])
    _MODULES[_old], _OPTIONS[_old] = _MODULES[_new], _OPTIONS[_new]

for _name, _cls, _text in (("CartPole-v1", "CartPoleEnv", "cart-pole balancing"),
                           ("Pendulum-v1", "PendulumEnv", "torque-limited pendulum swing-up")):
    register(_name, f"{__name__}.classic:{_cls}", role="plant", description=f"{_text}, practice task")
    register(twin_name(_name), f"{__name__}.classic:{_cls}", role="twin", description=f"twin of {_name}")

for _name, _cls, _text in (("Acrobot-v1", "AcrobotEnv", "two-link swing-up"),
                           ("MountainCar-v0", "MountainCarEnv", "under-powered car on a hill"),
                           ("MountainCarContinuous-v0", "MountainCarContinuousEnv", "the same car with a continuous throttle")):
    register(_name, f"{__name__}.classic:{_cls}", role="plant", description=f"{_text}, practice task")

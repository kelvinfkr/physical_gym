# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Built-in environments. Each one is registered twice: `<name>-v<k>` is the plant (what a policy is
scored on) and `<name>-twin-v<k>` is a mechanistic model of it with registered errors."""
import importlib
import re

from ..core.registry import register, registered

_MODULES = {}       # plant -> module that defines it
_OPTIONS = {}       # plant -> constructor arguments of that name (several names can share a module)
PLANTS = []        # physics environments: names of the plants, in order of registration
RENAMED = {}       # earlier name of a plant -> its name now; the environment is the same
# practice tasks, same constants as in Gymnasium; the first two have a twin
CLASSIC = ("CartPole-v1", "Pendulum-v1", "Acrobot-v1", "MountainCar-v0", "MountainCarContinuous-v0")
FULLY_OBSERVED = ("Pendulum-v1",)            # practice tasks that `learn` accepts (continuous action and a twin)


def twin_name(name: str) -> str:
    """'toy-tank-v1' -> 'toy-tank-twin-v1'."""
    return re.sub(r"-v(\d+)$", r"-twin-v\1", name)


def episode_steps(params) -> int:
    """Time limit of one episode, in steps."""
    return int(params.horizon if hasattr(params, "horizon") else params.max_steps)


def _register_pair(name: str, module: str, description: str, **options) -> None:
    path = f"{__name__}.{module}"
    register(name, f"{path}:make_env", description=description, role="plant", **options)
    register(twin_name(name), f"{path}:make_env", description=f"twin of {name}", role="twin", **options)
    _MODULES[name], _OPTIONS[name] = path, options
    PLANTS.append(name)


def _module(name: str):
    base = re.sub(r"-twin(-v\d+)$", r"\1", name)
    if base not in _MODULES:
        raise KeyError(f"unknown environment {name!r}; registered: {sorted(registered())}")
    return importlib.import_module(_MODULES[base])


def baselines(name: str) -> dict:
    """{"random": Policy, "rule": Policy, "twin_mpc": Policy} for the plant `name`; practice tasks have
    only "random"."""
    if name in CLASSIC:
        from ..core import make, random_policy
        env = make(name)
        return {"random": random_policy(env, env.default_params())}
    return _module(name).baselines(**_OPTIONS[name])


def mismatch(name: str) -> dict:
    """The registered differences between plant and twin."""
    if name in CLASSIC:
        from ..core import make
        return dict(getattr(make(name), "MISMATCH", {}))
    return dict(_module(name).MISMATCH)


def training_twin(name: str) -> dict:
    """Constructor arguments of the twin used for learning, where they differ from the default."""
    return {} if name in CLASSIC else dict(getattr(_module(name), "TRAINING_TWIN", {}))


def learner_defaults(name: str, algo: str) -> dict:
    """Settings an environment recommends for `learn`, on top of the general ones."""
    return {} if name in CLASSIC else dict(getattr(_module(name), "LEARNER_DEFAULTS", {}).get(algo, {}))


# every constructor argument is written out: a later change of a default must not change a released version
_AO = dict(obs_level="sensors", reward="wavefront", mismatch="default", episode_frames=1000, screen_seed=0, estimator_settings="v1")
_register_pair("adaptive-optics-v1", "adaptive_optics", "500 Hz control of the 60-electrode deformable mirror of an 8 m telescope",
               n_modes=None, **_AO)
_register_pair("adaptive-optics-modal14-v1", "adaptive_optics", "the same telescope, 14 mirror modes: the small version", n_modes=14, **_AO)
_register_pair("toy-tank-v1", "toy_tank", "one-tank level control with a delayed, sampled gauge (tutorial)")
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

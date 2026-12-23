# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The environments, their weight files, and the way `learn` uses them. One more network: a module `<kind>.py` with `Sizes` (the form), a line in `FILES`,
`PINN`, `NETWORK_MISMATCH` and `TRAIN`, functions `make_<kind>` and `train_<kind>`, and a line in the list of `physical_gym/envs/__init__.py`."""
from __future__ import annotations

import importlib
import json
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

DATA = Path(__file__).with_name("data")
FILES = {"tokamak": DATA / "tokamak_limited.npz", "battery": DATA / "battery_fastcharge.npz", "optics": DATA / "optics.npz",
         "rocket": DATA / "rocket.npz", "loon": DATA / "loon.npz"}
PINN = {"battery-fastcharge-pinn-v1": "battery-fastcharge-v1", "tokamak-pinn-v2": "tokamak-v2",        # network environment -> plant that it is a model of
        "adaptive-optics-pinn-v1": "adaptive-optics-v1", "rocket-landing-pinn-v1": "rocket-landing-v1",
        "loon-balloon-pinn-v2": "loon-balloon-v2"}
NETWORK_MISMATCH = {
    "battery-fastcharge-pinn-v1": {"time step": {"plant": "implicit solution of the cell equations", "twin": "neural network trained on the equations of the twin",
                                                 "kind": "numerical error of the network, docs/envs/pinn.md"}},
    "tokamak-pinn-v2": {"force balance": {"plant": "converged iteration", "twin": "neural network trained on the Grad-Shafranov residual",
                                          "kind": "numerical error of the network, docs/envs/pinn.md"}},
    "adaptive-optics-pinn-v1": {"motion of the turbulence": {"plant": "drifting phase screens", "twin": "neural network trained on the transport equation of the twin",
                                                             "kind": "numerical error of the network, docs/envs/pinn.md"}},
    "rocket-landing-pinn-v1": {"flight": {"plant": "Runge-Kutta steps of 0.02 s", "twin": "neural network trained on the equations of motion, one evaluation per 0.1 s",
                                          "kind": "numerical error of the network, docs/envs/pinn.md"}},
    "loon-balloon-pinn-v2": {"vertical motion": {"plant": "steps of 180 s", "twin": "neural network trained on the differential equations of the twin, 30 min at once",
                                                 "kind": "numerical error of the network, docs/envs/pinn.md"}}}


# ---- files ------------------------------------------------------------------------------------------------------
def _sizes(kind: str, d: dict):
    cls = importlib.import_module(f".{kind}", __package__).Sizes
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def save(path, kind: str, net, sizes, about: dict) -> None:
    """One network with its form and `about`, a dict of how it was trained (kept in the file)."""
    leaves = [np.asarray(x, np.float32) for x in jax.tree.leaves(net)]
    np.savez(path, meta=json.dumps({"kind": kind, "sizes": sizes._asdict(), **about}), **{f"w{i:03d}": x for i, x in enumerate(leaves)})


def load(kind: str, path=None):
    """(weights in the order of `jax.tree.leaves`, sizes, how the network was trained)"""
    path = path or FILES[kind]
    if not Path(path).is_file():
        raise FileNotFoundError(f"no weights for the {kind} network at {path}: train them with `python -m physical_gym.envs.pinn {kind} --out mine.npz` and pass weights=\"mine.npz\"")
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        leaves = [f[k] for k in sorted(f.files) if k != "meta"]
    if meta["kind"] != kind:
        raise ValueError(f"{path} holds a {meta['kind']} network, not a {kind} network")
    return leaves, _sizes(kind, meta["sizes"]), meta


def _filled(like, leaves):
    shapes, tree = jax.tree.flatten(like)
    if [tuple(x.shape) for x in shapes] != [x.shape for x in leaves]:
        raise ValueError("the weights do not fit the form given in the file")
    return jax.tree.unflatten(tree, [jnp.asarray(x) for x in leaves])


# ---- battery ----------------------------------------------------------------------------------------------------
@lru_cache(None)
def _battery_net(path):
    from . import battery as B
    leaves, sizes, meta = load("battery", path)
    return _filled(jax.eval_shape(lambda k: B.init(k, sizes), jax.random.PRNGKey(0)), leaves), sizes, meta


def make_battery(obs_level: str = "sensors", smooth: bool = False, weights=None):
    """`battery-fastcharge-twin-v1` with a network in place of its time step. State, spaces and parameters are those of the twin."""
    from . import battery as B
    with jax.ensure_compile_time_eval():
        A = B.adapter()
        net, sizes, meta = _battery_net(None if weights is None else str(weights))

    class BatteryPinnEnv(A.BatteryFastChargeEnv):
        is_surrogate = True

        def transition(self, state, action, w_amb, params):
            # the twin's transition line by line with the solver call replaced; a test compares the two
            a = jnp.clip(jnp.reshape(A._f(action), ()), -1.0, 1.0)
            s, i_cmd = state.s, 0.5 * A.I_MAX * (a + 1.0)
            pr = B.apply(net, s, i_cmd, B.cell_theta(state.cell), sizes)
            s2, t, m = pr.s, state.t + 1, A.DT / 60.0
            q = state.q + pr.i * A.DT / 3600.0
            reached = q >= A.Q_TARGET
            late = (t >= params.horizon) & ~reached
            plating, hot = pr.phi < 0.0, s["Ts"] - 273.15 > params.T_lim_C
            lost = (s2["q_sei"] - s["q_sei"] + s2["q_pl"] - s["q_pl"]) * 1e6
            if self.smooth:
                g = jax.nn.sigmoid((A.Q_TARGET - state.q) / 0.004)
                c_time, c_pl = m * g, m * g * jax.nn.sigmoid(-pr.phi / 0.004)
                c_hot = m * jax.nn.sigmoid((s["Ts"] - 273.15 - params.T_lim_C) / 0.3)
                missed = late * jnp.clip((A.Q_TARGET - q) / A.Q_TARGET, 0.0, 1.0)
            else:
                c_time, c_pl, c_hot, missed = A._f(m), m * plating, m * hot, late
            costs = {"time": c_time, "lithium_loss": params.c_age * lost, "plating_margin": params.c_viol * c_pl,
                     "overtemperature": params.c_viol * c_hot, "not_charged": params.fail_cost * missed}
            costs = {k: v.astype(jnp.float32) for k, v in costs.items()}
            info = {"costs": costs, "violations": {"plating_margin": plating, "overtemperature": hot, "not_charged": late},
                    "truncated": jnp.bool_(False), "converged": B.sane(s2), "success": reached,
                    "diagnostics": {"plating_margin_V": pr.phi.astype(jnp.float32), "lost_lithium_uAh": lost.astype(jnp.float32),
                                    "core_temp_C": (s2["Tc"] - 273.15).astype(jnp.float32)}}
            return A.FastChargeState(t, state.cell, s2, q, state.amb, pr.i, pr.V), -sum(costs.values()), reached | late, info
    BatteryPinnEnv.__module__ = A.__name__                     # planners and filters find the model of the cell through the module of the environment
    env = BatteryPinnEnv(obs_level=obs_level, role="twin", smooth=smooth)
    env.name, env.network, env.mismatch = "battery-fastcharge-pinn-v1", meta, {**env.mismatch, **NETWORK_MISMATCH["battery-fastcharge-pinn-v1"]}
    return env


def train_battery(iterations: int = 200_000, seed: int = 0, hidden=(256, 256)):
    """Random charges that the network runs itself, each step inserted into the equations of the twin; no step of the twin. -> (net, sizes, about)"""
    from .battery import Sizes
    from .battery_fit import FitConfig, fit
    sizes = Sizes(tuple(hidden))
    net, curve = jax.jit(lambda k: fit(FitConfig(sizes=sizes, iterations=iterations), k))(jax.random.PRNGKey(seed))
    return net, sizes, {"twin": "battery-fastcharge-twin-v1", "loss": "equation", "iterations": iterations, "seed": seed, "twin_steps": 0, "last_loss": float(curve[-1])}


# ---- tokamak ----------------------------------------------------------------------------------------------------
@lru_cache(None)
def _tokamak_net(path):
    from ..tokamak import make_env
    from .tokamak import Balance
    leaves, sizes, meta = load("tokamak", path)
    bal = Balance(make_env("twin", episode="short"), sizes)
    return bal, _filled(jax.eval_shape(bal.init, jax.random.PRNGKey(0)), leaves), meta


def make_tokamak(obs_level: str = "sensors", weights=None, config: str = "limited", exact_sweeps: int = 0, **options):
    """`tokamak-twin-v2` with a network in place of its force-balance solver. `exact_sweeps`: accelerated sweeps of the solver after the
    prediction (0: the network alone). `info["picard_residual"]` is how far the prediction is from force balance, and the environment
    acts on it as in the twin: above 0.05 the plasma counts as lost."""
    if config != "limited":
        raise ValueError("there is no network for the diverted plasma (config='lsn'): trained on the equation it takes the vertically unstable "
                         "plasma for a stable one, and a controller tuned in it would be too weak")
    from ..tokamak import make_env
    from ..tokamak.env import belief_env
    from .tokamak import make_step, with_solver
    if options.pop("role", "twin") != "twin":
        raise ValueError("a network can take the place of the twin, never of the plant")
    with jax.ensure_compile_time_eval():
        bal, net, meta = _tokamak_net(None if weights is None else str(weights))
        env = make_env("twin", "sensors" if obs_level == "belief" else obs_level, **options)
        if env.grid != bal.env.grid:
            raise ValueError(f"the network was trained on the grid {bal.env.grid}, not {env.grid}")
        env = with_solver(env, make_step(bal, net, exact_sweeps))
    env.name, env.network, env.is_surrogate = "tokamak-pinn-v2", meta, True
    env.mismatch = {**getattr(env, "mismatch", {}), **NETWORK_MISMATCH["tokamak-pinn-v2"]}
    return belief_env(env) if obs_level == "belief" else env


def train_tokamak(iterations: int = 60_000, seed: int = 0, episodes: int = 256, steps: int = 400, hidden=(512, 512, 512), rank: int = 128,
                  noise: float = 0.15, kick: float = 400.0):
    """The Grad-Shafranov residual alone, at drives taken from disturbed discharges of the twin (exploration `noise` on the rule controller, initial
    kicks up to `kick` times the nominal one) and at variations of them that nobody solved. -> (net, sizes, about)"""
    from ..tokamak import make_env
    from .tokamak import Balance, Sizes
    from .tokamak_fit import FitConfig, fit, make_pool
    env, sizes = make_env("twin", episode="short"), Sizes(tuple(hidden), rank, (128, 128))
    bal, rule = Balance(env, sizes), env.baselines()["rule"]
    k0, k1 = jax.random.split(jax.random.PRNGKey(seed))
    pool = jax.jit(lambda k: make_pool(bal, env, rule, k, episodes, steps, noise=noise, kick=kick))(k0)
    net, curve = jax.jit(lambda p, k: fit(bal, FitConfig(iterations=iterations), p, k))(pool, k1)
    return net, sizes, {"twin": "tokamak-twin-v2", "loss": "equation", "iterations": iterations, "seed": seed, "data": {"noise": noise, "kick": kick},
                        "twin_steps": episodes * steps, "last_loss": float(curve[-1])}


# ---- rocket -----------------------------------------------------------------------------------------------------
@lru_cache(None)
def _rocket_net(path):
    from . import rocket as R
    leaves, sizes, meta = load("rocket", path)
    return _filled(jax.eval_shape(lambda k: R.init(k, sizes), jax.random.PRNGKey(0)), leaves), sizes, meta


def make_rocket(obs_level: str = "sensors", smooth: bool = False, weights=None, **options):
    """`rocket-landing-twin-v2` with a network in place of its flight integrator. `env.equation_residual(state, action, key, params)`: what the network leaves over in the equations at the end
    of a whole step (largest of 16 entries, each in units of the natural size of the force); `info["converged"]`: whether that is below 0.5."""
    from . import rocket as R
    if options.pop("role", "twin") != "twin":
        raise ValueError("a network can take the place of the twin, never of the plant")
    if "physics" in options:
        raise ValueError("the network was trained for the released parameters of the vehicle")
    with jax.ensure_compile_time_eval():
        net, sizes, meta = _rocket_net(None if weights is None else str(weights))
        env = R.surrogate_env(net, sizes, obs_level=obs_level, smooth=smooth, **options)
    env.name, env.network, env.mismatch = "rocket-landing-pinn-v1", meta, {**R.A.MISMATCH, **NETWORK_MISMATCH["rocket-landing-pinn-v1"]}
    return env


def train_rocket(iterations: int = 1_500_000, seed: int = 0, hidden=(256, 256)):
    """The equations of motion alone, at states written down without a simulation; no step of the twin. -> (net, sizes, about)"""
    from .rocket import Sizes
    from .rocket_fit import FitConfig, fit
    sizes = Sizes(tuple(hidden))
    net, curve = jax.jit(lambda k: fit(FitConfig(sizes=sizes, iterations=iterations), k))(jax.random.PRNGKey(seed))
    return net, sizes, {"twin": "rocket-landing-twin-v2", "loss": "equation", "iterations": iterations, "seed": seed, "twin_steps": 0, "last_loss": float(curve[-1])}


# ---- adaptive optics --------------------------------------------------------------------------------------------
@lru_cache(None)
def _optics_net(path):
    from . import optics as O
    leaves, sizes, meta = load("optics", path)
    return _filled(jax.eval_shape(lambda k: O.init(k, sizes), jax.random.PRNGKey(0)), leaves), meta


def make_optics(obs_level: str = "sensors", weights=None, **options):
    """`adaptive-optics-twin-v1` with a network in place of the closed-form motion of its turbulence. State, spaces and parameters are those of the twin.
    `n_modes=14` gives the small version, a model of `adaptive-optics-modal14-v1`. `info["converged"]` is False when the draw of the episode has waves
    for which the network was not trained; such an episode can diverge. `env.network_error(state.instance)` gives the details."""
    from ..adaptive_optics import MISMATCH
    from .optics import AdaptiveOpticsPinnEnv
    if options.pop("role", "twin") != "twin":
        raise ValueError("a network can take the place of the twin, never of the plant")
    with jax.ensure_compile_time_eval():
        net, meta = _optics_net(None if weights is None else str(weights))
        env = AdaptiveOpticsPinnEnv(role="twin", obs_level=obs_level, **options)
    env.net, env.name, env.network = net, "adaptive-optics-pinn-v1", meta
    env.mismatch = {**MISMATCH, **NETWORK_MISMATCH["adaptive-optics-pinn-v1"]}           # as an option it concerns the plant only
    return env


def train_optics(iterations: int = 200_000, seed: int = 0, hidden=(32, 32)):
    """The residual of the transport equation for one wave, over a range of drifts and losses of memory; no step of the twin. -> (net, sizes, about)"""
    from .optics import Sizes, fit
    return fit(iterations, seed, Sizes(tuple(hidden)))


# ---- balloon ----------------------------------------------------------------------------------------------------
@lru_cache(None)
def _loon_net(path):
    from . import loon as L
    leaves, sizes, meta = load("loon", path)
    return _filled(jax.eval_shape(lambda k: L.init(k, sizes), jax.random.PRNGKey(0)), leaves), meta


def make_loon(obs_level: str = "sensors", weights=None, **options):
    """`loon-balloon-twin-v2` with a network in place of the three time steps of its vehicle. State, spaces and parameters are those of the twin.
    `env.equation_residual(state, action)`: what is left over when the prediction of this step is put into the equations; above 0.1 `info["converged"]` is false."""
    if options.pop("role", "twin") != "twin":
        raise ValueError("a network can take the place of the twin, never of the plant")
    from . import loon as L
    with jax.ensure_compile_time_eval():
        net, meta = _loon_net(None if weights is None else str(weights))

    def solution(iv):
        ctx = L.context(iv)
        return jax.vmap(lambda s: L.apply(net, iv, s, ctx))(jnp.array(L.THIRDS))
    env = L.environment(solution, lambda iv: L.doubt(net, iv))(role="twin", obs_level=obs_level, **options)
    env.name, env.network, env.mismatch = "loon-balloon-pinn-v2", meta, {**L.A.MISMATCH, **NETWORK_MISMATCH["loon-balloon-pinn-v2"]}
    return env


def train_loon(iterations: int = 60_000, seed: int = 0, hidden=(256, 256, 256), **options):
    """The residual of the differential equations at starts that are written down, not simulated; no step of the twin. -> (net, sizes, about)"""
    from .loon import Sizes, train
    return train(iterations, seed, Sizes(tuple(hidden)), **options)


TRAIN = {"battery": train_battery, "tokamak": train_tokamak, "optics": train_optics, "rocket": train_rocket,
         "loon": train_loon}          # kind -> function(seed=, iterations=) -> (net, sizes, about)


# ---- for `learn` ------------------------------------------------------------------------------------------------
class Model:
    """What `learn(plant, algo, model="...-pinn-v<k>")` trains or plans in: the pair of the plant with the network environment in place of the twin
    and, for learners that need no model, in place of the plant."""
    members = 1

    def __init__(self, name: str, obs: str | None = None, **options):
        if name not in PINN:
            raise ValueError(f"model must be a fitted surrogate or one of {sorted(PINN)}")
        self.name, self.env, self.obs, self.options = name, PINN[name], obs, options

    def attach(self, pair, algo: str):
        from ...mbrl.plant import ContinuousAction, Plant
        from ...surrogate import OWN_MODEL
        if algo == "ppo_twin":
            raise ValueError("ppo_twin trains in the twin; to train PPO in a network environment use algo='ppo' with model=")
        if algo in OWN_MODEL:
            raise ValueError(f"{algo} learns its own model: leave model out")
        if self.obs in (None, "sensors", "sensors_ideal", "full"):
            from ...core.registry import make
            env = make(self.name, **self.options, **({} if self.obs is None else {"obs_level": self.obs}))
        else:
            from ...assim.wrapper import build as make
            env = make(self.name, obs=self.obs, **self.options)
        self.about = env.network if hasattr(env, "network") else env.env.network
        twin = ContinuousAction(env)
        return pair._replace(twin=twin, twin_sample=env.sample_params, plant=Plant(twin, env.sample_params, allow_oracle=True))

    def ledger(self, used: dict, policy, pair, algo: str) -> dict:
        """The entries of a `learn` log that differ with a network environment."""
        out = {k: v for k, v in used.items() if k not in ("plant_steps", "twin_steps", "model_steps", "twin_steps_per_decision")}
        if "twin_steps_per_decision" in used:
            out["surrogate_steps_per_decision"] = used["twin_steps_per_decision"]
        return {**out, "model": self.name, "plant_steps": 0, "twin_steps": self.about["twin_steps"], "surrogate_steps": used["plant_steps"] + used["twin_steps"]}


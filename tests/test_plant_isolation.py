# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Learning code cannot read the plant: sealed state, public info whitelist, source scan, and a
replay test that proves a learner used the public stream only."""
import ast
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym.mbrl as mbrl
from physical_gym.core.env import unwrap_state
from physical_gym.mbrl import (PUBLIC_INFO_KEYS, PrivilegedAccessError, ReplayVecPlant, TapedVecPlant,
                               VecPlant, make_pair)
from physical_gym.mbrl.plant import ContinuousAction, Plant, _open

PKG = pathlib.Path(mbrl.__file__).parent
LEARNER_FILES = ("shac.py", "mbpo.py", "common.py", "buffer.py")
FORBIDDEN = {"_open", "scored_step", "_scored", "_payload_do_not_touch", "unwrap_state", "privileged",
             "unwrapped", "_env", "_sample", "_venv"}


def test_state_is_sealed():
    pair = make_pair("toy-tank-v1")
    s, obs = pair.plant.reset(jax.random.PRNGKey(0))
    for name in ("level", "leak", "z", "env_state", "inst", "params"):
        with pytest.raises(PrivilegedAccessError):
            getattr(s, name)
    with pytest.raises(PrivilegedAccessError):
        s.level = 1.0
    assert unwrap_state(s) is s                      # core helpers cannot walk into it
    with pytest.raises(PrivilegedAccessError):
        pair.plant.privileged(s, ())
    with pytest.raises(PrivilegedAccessError):
        pair.plant.observe(s, (), jax.random.PRNGKey(0))
    with pytest.raises(PrivilegedAccessError):
        pair.plant.unwrapped
    assert "sealed" in repr(s)
    assert set(obs) == {"level", "level_age", "level_valid", "valve_last", "time"}   # instruments only


@pytest.mark.parametrize("name", ["toy-tank-v1", "lq-v0"])
def test_info_is_public_only(name):
    pair = make_pair(name)
    s, _ = pair.plant.reset(jax.random.PRNGKey(0))
    u = jnp.zeros((pair.plant.act_dim,))
    _, _, _, _, info = pair.plant.step(s, u, jax.random.PRNGKey(1))
    assert set(info) <= set(PUBLIC_INFO_KEYS)
    _, _, _, _, full = pair.plant.scored_step(s, u, jax.random.PRNGKey(1))
    assert set(full) >= set(info)
    vp = VecPlant(pair.plant, 3)
    vs, _ = vp.reset(jax.random.PRNGKey(0))
    _, _, _, _, vinfo = vp.step(vs, jnp.zeros((3, pair.plant.act_dim)), jax.random.PRNGKey(1))
    assert set(vinfo) <= set(PUBLIC_INFO_KEYS) | {"terminal_obs", "episode_return", "episode_length"}


def test_oracle_observation_is_refused():
    from physical_gym.envs.toy_tank.plant import TankEnv
    with pytest.raises(ValueError):
        Plant(ContinuousAction(TankEnv("full")))
    Plant(ContinuousAction(TankEnv("full")), allow_oracle=True)   # reference tier, explicit


def test_plant_ignores_caller_params_and_draws_instances():
    pair = make_pair("toy-tank-v1")
    s1, _ = pair.plant.reset(jax.random.PRNGKey(0), params="anything")
    s2, _ = pair.plant.reset(jax.random.PRNGKey(1))
    i1, i2 = _open(s1)[1], _open(s2)[1]              # referee-side look
    assert float(i1.inflow_mean) != float(i2.inflow_mean)
    twin_p = pair.twin_sample(jax.random.PRNGKey(0))
    assert float(twin_p.leak_max) != float(i1.leak_max)           # twin never holds the plant's numbers
    assert float(twin_p.noise_std) != float(i1.noise_std)


def test_learner_sources_do_not_touch_privileged_names():
    for fname in LEARNER_FILES:
        tree = ast.parse((PKG / fname).read_text())
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        used |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        used |= {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        assert not (used & FORBIDDEN), (fname, used & FORBIDDEN)
        mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        assert "evaluate" not in mods and "scenarios" not in mods, fname


def test_mbpo_uses_only_the_public_stream():
    """Train once on the true plant with a tape, then on a plant that only replays the tape (it has
    no physical state at all). Identical learned parameters = nothing but the public stream was used."""
    from physical_gym.mbrl.mbpo import MBPOConfig, plan, train_mbpo
    pair = make_pair("toy-tank-v1")
    cfg = MBPOConfig(num_envs=2, epoch_steps=64, rollouts_per_step=8, updates_per_step=2, ensemble=2,
                     model_hidden=(16,), hidden=(16,), model_train_steps=5, batch=16, model_batch=16,
                     num_checkpoints=2)
    budget = 256
    key = jax.random.PRNGKey(3)
    vp = VecPlant(pair.plant, cfg.num_envs)
    taped = TapedVecPlant(vp, plan(cfg, budget)["iters"])
    a1, _, _, used = train_mbpo(pair, cfg, key, budget, real=taped)
    rec = TapedVecPlant.recording(used["final_plant_state"])
    a2, _, _, used2 = train_mbpo(pair, cfg, key, budget, real=ReplayVecPlant(rec, cfg.num_envs, vp))
    assert used["real_steps"] == used2["real_steps"] == plan(cfg, budget)["real_steps"]
    for x, y in zip(jax.tree.leaves(a1), jax.tree.leaves(a2)):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    assert any(float(jnp.abs(x).sum()) > 0 for x in jax.tree.leaves(a1.net))


def test_shac_takes_no_plant_handle():
    import inspect
    from physical_gym.mbrl import shac
    src = inspect.getsource(shac)
    assert "pair.plant" not in src and "VecPlant" not in src


@pytest.mark.parametrize("kw", [{"obs_level": "sensors"}, {"obs_level": "belief"}])
def test_tank_options_keep_plant_and_twin_interfaces_equal(kw):
    pair = make_pair("toy-tank-v1", **kw)
    sp, st = pair.plant.observation_space(), pair.twin.observation_space(pair.twin.default_params())
    assert sorted(sp.spaces) == sorted(st.spaces)
    s, o = pair.plant.reset(jax.random.PRNGKey(0))
    _, o2, r, d, info = pair.plant.step(s, jnp.zeros((1,)), jax.random.PRNGKey(1))
    assert set(info) <= set(PUBLIC_INFO_KEYS)
    tp = pair.twin_sample(jax.random.PRNGKey(0))
    ts, to = pair.twin.reset(jax.random.PRNGKey(0), tp)
    g = jax.grad(lambda u: pair.twin.step(ts, u, jax.random.PRNGKey(1), tp)[2])(jnp.zeros((1,)))
    assert bool(jnp.all(jnp.isfinite(g)))
    assert jax.tree.structure(o) == jax.tree.structure(to)

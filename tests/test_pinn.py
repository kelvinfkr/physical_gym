# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Environments whose physics is a trained network: the interface of the twin, finite gradients, usable by every learner that takes a model, never scored in."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym as pg
from physical_gym.core import make
from physical_gym.envs import NETWORKS, baselines, mismatch, twin_name
from physical_gym.envs import pinn as P

NAMES = sorted(NETWORKS)
BATTERY, CELL = "battery-fastcharge-pinn-v1", "battery-fastcharge-v1"
OPTICS, TELESCOPE = "adaptive-optics-pinn-v1", "adaptive-optics-v1"
TOKAMAK = "tokamak-pinn-v2"
KEY = jax.random.PRNGKey(0)
shapes = lambda t: jax.tree.map(lambda x: (x.shape, jnp.result_type(x)), t)


@pytest.mark.parametrize("name", NAMES)
def test_same_interface_as_the_twin(name):
    env, twin = make(name), make(twin_name(NETWORKS[name]))
    p = env.default_params()
    assert env.name == name and env.role == "twin" and env.network["loss"] == "equation"
    assert env.action_space(p).to_dict() == twin.action_space(p).to_dict() and env.observation_space(p).to_dict() == twin.observation_space(p).to_dict()
    (s, o), (s2, o2) = env.reset(KEY, p), twin.reset(KEY, p)                 # the start is the twin's own, bit for bit; after that the network drives
    jax.tree.map(np.testing.assert_array_equal, (s, o), (s2, o2))
    a = jnp.zeros(env.action_space(p).shape)
    x, y = (jax.eval_shape(e.step, s, a, KEY, p) for e in (env, twin))
    assert shapes(x[:4]) == shapes(y[:4]) and all(shapes(x[4][k]) == shapes(y[4][k]) for k in ("costs", "violations"))
    assert set(mismatch(name)) > set(mismatch(NETWORKS[name])) and set(baselines(name)) == set(baselines(NETWORKS[name]))


@pytest.mark.parametrize("name", NAMES)
def test_the_check_of_the_package_passes(name):
    pg.check_env(name)


@pytest.mark.parametrize("name", NAMES)
def test_no_score_is_taken_in_a_network(name):
    policy = baselines(name)["rule"]
    with pytest.raises(ValueError, match="trained network"):
        pg.evaluate(name, policy, episodes=2)
    with pytest.raises(ValueError, match="trained network"):
        pg.evaluate(name, policy, episodes=2, obs="belief")
    with pytest.raises(ValueError, match="is a model"):
        pg.learn(name, "ppo", steps=8)


def test_the_battery_network_follows_the_twin():
    """One charge under the rule: voltage within 10 mV and charge within 1 % of the twin's, whole episode."""
    env, twin = make(BATTERY), make(twin_name(CELL))
    p, rule = env.default_params(), baselines(CELL)["rule"]

    def run(e):
        s, o = e.reset(KEY, p)

        def f(c, k):
            s, o, m, on = c
            a, m = rule.apply(None, m, jax.tree.map(lambda x: x[None], o), jnp.zeros(1, bool), k)
            s2, o2, r, d, _ = e.step(s, a[0], k, p)
            return (s2, o2, m, on & ~d), (s2.v, s2.q, on)
        return jax.jit(lambda c, k: jax.lax.scan(f, c, k)[1])((s, o, rule.init_carry(1), jnp.bool_(True)), jax.random.split(KEY, 330))
    (v, q, on), (v2, q2, on2) = run(env), run(twin)
    both = np.asarray(on & on2)
    assert both.sum() > 50 and abs(int(on.sum()) - int(on2.sum())) <= 2
    assert np.abs(np.asarray(v - v2))[both].max() < 0.010 and np.abs(np.asarray(q - q2))[both].max() < 0.01 * 0.88


def test_the_rocket_network_follows_the_twin():
    """One descent, the twin's actions and random numbers replayed: after 40 s without an ignition within 1 m/s, 10 m and 0.5 degrees."""
    name = "rocket-landing-pinn-v1"
    env, twin = make(name), make(twin_name(NETWORKS[name]))
    p, rule = env.default_params(), baselines(name)["rule"]

    def run(e, actions=None):
        s, o = e.reset(KEY, p)

        def f(c, x):
            (s, o, m), (k, u) = c, x
            a, m = rule.apply(None, m, jax.tree.map(lambda x: x[None], o), jnp.zeros(1, bool), k)
            a = a[0] if actions is None else u
            s, o, _, _, info = e.step(s, a, k, p)
            return (s, o, m), (s.y, a, info["converged"])
        return jax.jit(lambda c, x: jax.lax.scan(f, c, x)[1])((s, o, rule.init_carry(1)), (jax.random.split(KEY, 400), actions))
    y, u, _ = run(twin)
    y2, _, fine = run(env, u)
    d = np.abs(np.asarray(y2 - y))
    assert float(y[-1, 2]) > 500.0 and np.asarray(fine).mean() > 0.95
    assert d[:, 3:6].max() < 1.0 and d[:, :3].max() < 10.0 and d[:, 6:10].max() < 0.005


def test_the_optics_network_follows_the_twin():
    """300 frames under the rule: the turbulence stays within 1 % of the twin's, the reward too; the forcing is the twin's own."""
    env, twin = make(OPTICS), make(twin_name(TELESCOPE))
    p, rule = twin.sample_params(KEY), baselines(TELESCOPE)["rule"]

    def run(e):
        s, o = e.reset(KEY, p)

        def f(c, k):
            s, o = c
            a, _ = rule.apply(None, (), o[None], jnp.zeros(1, bool), k)
            s, o, r, _, info = e.step(s, a[0], k, p)
            return (s, o), (r, info["converged"])
        (s, _), (r, ok) = jax.jit(lambda c, k: jax.lax.scan(f, c, k))((s, o), jax.random.split(KEY, 300))
        return s.turb[0][:, 0] * e._twin_layers(p.instance)[2], r.sum(), ok.all()
    (x, r, ok), (x2, r2, _) = run(env), run(twin)
    assert ok and float(jnp.linalg.norm(x - x2) / jnp.linalg.norm(x2)) < 0.01 and abs(float(r - r2)) < 0.01 * abs(float(r2))
    s = twin.reset(KEY, p)[0]
    still = s._replace(turb=(0 * s.turb[0], s.turb[1]))
    jax.tree.map(np.testing.assert_array_equal, *(e.step(still, jnp.zeros(60), KEY, p)[0].turb for e in (env, twin)))


def test_the_optics_network_solves_the_transport_equation():
    """d phi / dt + v . grad phi = 0 by automatic differentiation in x, y and t, for a layer that forgets nothing."""
    from physical_gym.envs.pinn import optics as O
    env = make(OPTICS)
    kv, v = jnp.asarray(np.stack([env.modes.kx, env.modes.ky]), jnp.float32), jnp.array([12.0, -9.0])
    c = jax.random.normal(KEY, (2, env.modes.n)) * env._twin_layers(env.nominal_instance())[2][0]

    def phi(q, t):
        th = 2 * jnp.pi * (v @ kv) * t
        z = O.apply_propagator(O.propagator(env.net, th, 0 * th), jnp.stack([c, 0 * c], 1))[:, 0]
        a = 2 * jnp.pi * (q @ kv)
        return (z[0] * jnp.cos(a) + z[1] * jnp.sin(a)).sum()
    q, t = jax.random.uniform(KEY, (200, 2), minval=-4.0, maxval=4.0), jax.random.uniform(KEY, (200,), maxval=env.dt_s)
    dq, dt = jax.vmap(jax.grad(phi, (0, 1)))(q, t)
    assert float(jnp.sqrt(((dt + dq @ v) ** 2).mean() / (dt ** 2).mean())) < 1e-2


def test_the_optics_network_says_when_it_is_outside_its_range():
    env, twin = make(OPTICS), make(twin_name(TELESCOPE))
    p = twin.nominal_params()
    fast = p._replace(instance=p.instance._replace(vx=20 * p.instance.vx, vy=20 * p.instance.vy))
    here, far = (env.step(env.reset(KEY, q)[0], jnp.zeros(60), KEY, q)[4] for q in (p, fast))
    good, bad = (env.network_error(q.instance) for q in (p, fast))
    assert here["converged"] and not good["outside_training"] and 0 < good["residual_max"] < 1e-2
    assert not far["converged"] and bad["outside_training"]
    small = make(OPTICS, n_modes=14)
    assert small.observation_space(p).shape == make("adaptive-optics-modal14-v1").observation_space(p).shape
    net, _, about = P.train_optics(iterations=2000, hidden=(16, 16))
    assert about["twin_steps"] == 0 and about["last_loss"] < 0.05 * about["curve"][0]


def test_learning_in_the_optics_network():
    _, log = pg.learn(TELESCOPE, "ppo", model=OPTICS, **SMALL["ppo"])
    assert log["plant_steps"] == 0 and 0 < log["surrogate_steps"] <= 64


def test_the_tokamak_network_reports_its_own_residual(tmp_path):
    """Not zero, small in the range of the training, and large for a broken network: then the plasma counts as lost, as in the twin."""
    env = make(TOKAMAK, episode="short")
    p, rule = env.default_params(), baselines(NETWORKS[TOKAMAK])["rule"]
    s, o = env.reset(KEY, p)
    a = rule.apply(None, rule.init_carry(1), jax.tree.map(lambda x: x[None], o), jnp.zeros(1, bool), KEY)[0][0]
    info = env.step(s, a, KEY, p)[4]
    assert 0 < float(info["picard_residual"]) < 0.01 and bool(info["converged"])
    leaves, sizes, about = P.load("tokamak")
    P.save(tmp_path / "bad.npz", "tokamak", [3 * x for x in leaves], sizes, about)
    bad = make(TOKAMAK, episode="short", weights=tmp_path / "bad.npz")
    _, _, _, done, info = bad.step(bad.reset(KEY, p)[0], a, KEY, p)
    assert float(info["picard_residual"]) > 0.05 and bool(done) and not bool(info["converged"])


def test_the_tokamak_network_takes_its_inputs_in_the_directions_of_its_training():
    """Signs of singular vectors differ between builds of LAPACK; the ones of the training are kept in a file."""
    from physical_gym.envs.pinn import tokamak as T
    from physical_gym.envs.pinn.env import _tokamak_net
    kept = np.load(T.BASIS)["basis"]
    turned = np.linalg.qr(np.random.default_rng(0).normal(size=kept.shape))[0] @ kept
    np.testing.assert_array_equal(T.directions(turned), kept)
    other = T.directions(2.0 * kept)
    assert np.allclose(other.T @ other, 4.0 * kept.T @ kept)
    np.testing.assert_array_equal(np.asarray(_tokamak_net(None)[0].enc), np.float32(20.0 * kept[:24]))


def test_no_tokamak_network_for_the_diverted_plasma_or_as_the_plant():
    with pytest.raises(ValueError, match="unstable"):
        make(TOKAMAK, config="lsn")
    with pytest.raises(ValueError, match="never of the plant"):
        make(TOKAMAK, role="plant")


def test_learning_in_the_tokamak_network():
    _, log = pg.learn(NETWORKS[TOKAMAK], "ppo", model=TOKAMAK, **SMALL["ppo"])
    assert log["plant_steps"] == 0 and 0 < log["surrogate_steps"] <= 64
    _, _, about = P.train_tokamak(iterations=300, episodes=4, steps=20, hidden=(32,), rank=16)
    assert about["twin_steps"] == 80 and np.isfinite(about["last_loss"])


def test_the_balloon_network_follows_the_twin():
    """Six hours of random targets from 32 starts: pressure within 3 hPa and position within 30 km of the twin's for nine flights in ten."""
    env, twin = make("loon-balloon-pinn-v2"), make("loon-balloon-twin-v2")
    p, keys = env.default_params(), jax.random.split(KEY, 32)

    def run(e, k):
        s, _ = e.reset(k, p)
        u = jnp.repeat(jax.random.uniform(k, (3, 1), minval=-1.0, maxval=1.0), 4, 0)
        s, (d, fine) = jax.lax.scan(lambda s, x: (lambda y: (y[0], (y[3], y[4]["converged"])))(e.step(s, x[0], x[1], p)), s, (u, jax.random.split(k, 12)))
        return jnp.exp(s.b.lnp), jnp.stack([s.b.x, s.b.y]), d.any(), fine
    (z, x, d, fine), (z2, x2, d2, _) = (jax.tree.map(np.asarray, jax.jit(jax.vmap(lambda k: run(e, k)))(keys)) for e in (env, twin))
    np.testing.assert_array_equal(d, d2)
    assert np.quantile(np.abs(z - z2), 0.9) < 300 and np.quantile(np.linalg.norm(x - x2, axis=1), 0.9) < 30
    assert fine.mean() > 0.9 and float(env.equation_residual(env.reset(KEY, p)[0], jnp.zeros(1))) > 0


SMALL = {"ppo": dict(steps=64, num_envs=4, num_steps=16, num_minibatches=1, num_epochs=1), "shac": dict(steps=64, num_envs=4, horizon=8),
         "sac": dict(steps=128, hidden=16, batch_size=32, num_envs=4, start_steps=64),
         "mppi": dict(horizon=2, samples=16, iterations=1, particles=2), "cem": dict(horizon=2, samples=16, iterations=1, particles=2, elites=4)}


@pytest.mark.parametrize("algo", sorted(SMALL))
def test_train_or_plan_in_the_network_and_score_on_the_plant(algo):
    policy, log = pg.learn(CELL, algo, model=BATTERY, **SMALL[algo])
    assert log["plant_steps"] == 0 and log["model"] == BATTERY
    if algo in ("mppi", "cem"):
        assert log["surrogate_steps_per_decision"] > 0
    else:
        assert 0 < log["surrogate_steps"] <= SMALL[algo]["steps"]
    score = pg.evaluate(CELL, policy, episodes=2, max_steps=5)
    assert np.isfinite(score["return_mean"]) and score["scored_on"] == "plant"


def test_what_does_not_go_together_is_refused():
    with pytest.raises(ValueError, match="learns its own model"):
        pg.learn(CELL, "mbpo", model=BATTERY, steps=64)
    with pytest.raises(ValueError, match="stands for"):
        pg.learn("toy-tank-v1", "ppo", model=BATTERY, steps=64)
    with pytest.raises(ValueError, match="model must be"):
        pg.learn(CELL, "ppo", model="no-such-pinn-v1", steps=64)


def test_a_network_of_your_own_from_the_equations(tmp_path):
    net, sizes, about = P.train_battery(iterations=300, hidden=(16,))
    assert about["twin_steps"] == 0 and np.isfinite(about["last_loss"])
    longer = P.train_battery(iterations=3000, hidden=(16,))[2]
    assert longer["last_loss"] < 0.5 * about["last_loss"]
    f = tmp_path / "mine.npz"
    P.save(f, "battery", net, sizes, about)
    a, b = make(BATTERY), make(BATTERY, weights=f)
    p = a.default_params()
    s, _ = a.reset(KEY, p)
    assert b.network["iterations"] == 300 and float(a.step(s, jnp.ones(1), KEY, p)[0].v) != float(b.step(s, jnp.ones(1), KEY, p)[0].v)
    with pytest.raises(ValueError, match="battery network"):
        P.load("tokamak", f)

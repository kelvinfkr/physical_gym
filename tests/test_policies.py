"""PPO, the twin planner and the evaluation helper."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym_gallery as pgg
from physical_gym_gallery.mbrl import PrivilegedAccessError, make_pair
from physical_gym_gallery.mbrl.common import policy_act
from physical_gym_gallery.mbrl.lq import riccati
from physical_gym_gallery.mbrl.shac import SHACConfig, train_shac
from physical_gym_gallery.train import compute_gae

ENV = "toy-tank-v0"


def test_gae_bootstraps_at_truncation_only():
    r = jnp.array([[1.0], [1.0], [1.0]])
    v = jnp.zeros((3, 1))
    last, term = jnp.array([5.0]), jnp.full((3, 1), 7.0)
    done = jnp.array([[False], [True], [False]])
    for truncated, tail in ((True, 7.0), (False, 0.0)):
        adv, _ = compute_gae(r, v, done, jnp.full((3, 1), truncated) & done, last, term, 0.9, 1.0)
        np.testing.assert_allclose(adv[:, 0], [1 + 0.9 * (1 + 0.9 * tail), 1 + 0.9 * tail, 1 + 0.9 * 5.0], rtol=1e-6)


def test_ppo_improves_on_random():
    policy, log = pgg.learn(ENV, "ppo", steps=100_000, num_envs=32, num_steps=64)
    rand = pgg.evaluate(ENV, pgg.baselines(ENV)["random"], seed=1, episodes=32)
    assert pgg.evaluate(ENV, policy, seed=1, episodes=32)["return_mean"] > rand["return_mean"]
    assert 0 < log["plant_steps"] <= 100_000 and log["twin_steps"] == 0


def test_shac_learns_in_the_twin_without_plant_steps():
    policy, log = pgg.learn(ENV, "shac", steps=100_000)
    assert np.all(log["curves"]["grad_finite"])
    rand = pgg.evaluate(ENV, pgg.baselines(ENV)["random"], seed=1, episodes=32)
    assert pgg.evaluate(ENV, policy, seed=1, episodes=32)["return_mean"] > rand["return_mean"]
    assert log["plant_steps"] == 0 and 0 < log["twin_steps"] <= 100_000


def test_the_plant_is_sealed_for_learning_code():
    pair = make_pair(ENV)
    state, _ = pair.plant.reset(jax.random.PRNGKey(0))
    with pytest.raises(PrivilegedAccessError):
        state.level
    with pytest.raises(PrivilegedAccessError):
        pair.plant.privileged(state, None)
    info = pair.plant.step(state, jnp.zeros(pair.plant.act_dim), jax.random.PRNGKey(1))[4]
    assert set(info) <= {"truncated", "costs", "violations"}


def test_shac_approaches_the_riccati_solution():
    """Linear dynamics, quadratic cost: the optimal controller is known."""
    pair = make_pair("lq-v0")
    cfg = SHACConfig(iterations=200, num_checkpoints=1)
    theta, _, _, _ = train_shac(pair, cfg, jax.random.PRNGKey(0))
    env, p = pair.twin, pair.twin_sample(None)
    _, gain = riccati(p.A, p.B, p.Q, p.R, pair.gamma)

    def cost(control, key):
        s, _ = env.reset(key, p)
        def body(s, _):
            s, _, r, _, _ = env.step(s, control(s.x), key, p)
            return s, -r
        return jax.lax.scan(body, s, None, 64)[1].sum()

    keys = jax.random.split(jax.random.PRNGKey(5), 256)
    best = jax.vmap(lambda k: cost(lambda x: -(jnp.asarray(gain, jnp.float32) @ x) / 20.0, k))(keys).mean()
    got = jax.vmap(lambda k: cost(lambda x: policy_act(theta, x, k, True), k))(keys).mean()
    assert best <= got < 1.1 * best


def test_twin_mpc_beats_random():
    plant, twin = pgg.make(ENV), pgg.make("toy-tank-twin-v0")
    policy = pgg.twin_mpc(twin, horizon=8, particles=64, candidates=32, scenarios=4)
    mpc = pgg.evaluate(plant, policy, seed=1, episodes=8, max_steps=60)
    rand = pgg.evaluate(plant, pgg.baselines(ENV)["random"], seed=1, episodes=8, max_steps=60)
    assert mpc["return_mean"] > rand["return_mean"]


def test_evaluate_is_paired_and_reproducible():
    env = pgg.make(ENV)
    rule = pgg.baselines(ENV)["rule"]
    a, b = (pgg.evaluate(env, rule, seed=3, episodes=8) for _ in range(2))
    np.testing.assert_array_equal(a["returns"], b["returns"])
    assert a["worst_5pct"] <= a["return_mean"]

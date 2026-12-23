# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""PPO, the twin planner and the evaluation helper."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym as pg
from physical_gym.core.env import Wrapper
from physical_gym.envs import PLANTS
from physical_gym.mbrl import PrivilegedAccessError, make_pair
from physical_gym.mbrl.common import NonFiniteGradientError, policy_act
from physical_gym.mbrl.lq import riccati
from physical_gym.mbrl.plant import ContinuousAction
from physical_gym.mbrl.planners import CEMConfig, ICEMConfig, MPPIConfig
from physical_gym.mbrl.shac import SHACConfig, train_shac
from physical_gym.train import PPOConfig, compute_gae
from physical_gym.train.ppo import _ret_norm_init, _ret_norm_update

ENV = "toy-tank-v1"


def test_the_earlier_name_of_the_tank_still_works():
    old, new = pg.make("toy-tank-v0")[0], pg.make(ENV)[0]
    assert type(old.core) is type(new.core) and old.id == ENV
    rule = pg.baselines("toy-tank-v0")["rule"]
    assert pg.evaluate("toy-tank-v0", rule, seed=1, episodes=4)["return_mean"] == pg.evaluate(ENV, rule, seed=1, episodes=4)["return_mean"]
    assert make_pair("toy-tank-v0").name == ENV and pg.make("toy-tank-v0", role="twin")[0].core.role == "twin"


def test_gae_bootstraps_at_truncation_only():
    r = jnp.array([[1.0], [1.0], [1.0]])
    v = jnp.zeros((3, 1))
    last, term = jnp.array([5.0]), jnp.full((3, 1), 7.0)
    done = jnp.array([[False], [True], [False]])
    for truncated, tail in ((True, 7.0), (False, 0.0)):
        adv, _ = compute_gae(r, v, done, jnp.full((3, 1), truncated) & done, last, term, 0.9, 1.0)
        np.testing.assert_allclose(adv[:, 0], [1 + 0.9 * (1 + 0.9 * tail), 1 + 0.9 * tail, 1 + 0.9 * 5.0], rtol=1e-6)


def test_ppo_trains_on_the_objective_of_the_task():
    """Training rewards are the task's rewards times one positive number, for ordinary steps and terminal costs alike."""
    r = jnp.full((64, 4), -0.1).at[40, 0].set(-500.0)               # a cost per step and one rare large terminal cost
    done = jnp.zeros((64, 4), bool).at[40, 0].set(True)
    cfg = PPOConfig()
    assert cfg.norm_reward and not cfg.center_neg_reward and cfg.reward_clip == 0
    _, scaled = _ret_norm_update(_ret_norm_init(4), r, done, 0.99, center_neg_reward=cfg.center_neg_reward, reward_clip=cfg.reward_clip)
    ratio = np.asarray(scaled / r)
    assert ratio.min() > 0
    np.testing.assert_allclose(ratio, ratio[0, 0], rtol=1e-5)
    _, bonus = _ret_norm_update(_ret_norm_init(4), r, done, 0.99, center_neg_reward=True)
    assert np.asarray(bonus)[0, 0] > 0                              # the old default: a reward for surviving


def test_ppo_improves_on_random():
    policy, log = pg.learn(ENV, "ppo", steps=100_000, num_envs=32, num_steps=64)
    rand = pg.evaluate(ENV, pg.baselines(ENV)["random"], seed=1, episodes=32)
    assert pg.evaluate(ENV, policy, seed=1, episodes=32)["return_mean"] > rand["return_mean"]
    assert 0 < log["plant_steps"] <= 100_000 and log["twin_steps"] == 0


def test_shac_learns_in_the_twin_without_plant_steps():
    policy, log = pg.learn(ENV, "shac", steps=100_000)
    assert log["nonfinite_updates"]["skipped"] == 0 < log["nonfinite_updates"]["total"]
    rand = pg.evaluate(ENV, pg.baselines(ENV)["random"], seed=1, episodes=32)
    assert pg.evaluate(ENV, policy, seed=1, episodes=32)["return_mean"] > rand["return_mean"]
    assert log["plant_steps"] == 0 and 0 < log["twin_steps"] <= 100_000


@pytest.mark.parametrize("algo, config", [("ppo", dict(steps=2048, num_envs=8, num_steps=32, num_minibatches=1, num_epochs=1)), ("shac", dict(steps=10_000))])
def test_learned_policies_act_without_exploration_noise(algo, config):
    """Learners are compared by the mean action: the key given to the policy must not matter."""
    policy, _ = pg.learn(ENV, algo, **config)
    env = pg.core.make(ENV)
    _, obs = jax.vmap(env.reset, (0, None))(jax.random.split(jax.random.PRNGKey(0), 4), env.default_params())
    a, b = (policy.apply(None, policy.init_carry(4), obs, jnp.zeros(4, bool), jax.random.PRNGKey(k))[0] for k in (1, 2))
    jax.tree.map(np.testing.assert_array_equal, a, b)


def test_ppo_trainer_returns_the_mean_action_unless_told_otherwise():
    from physical_gym.train import train_ppo
    env = pg.core.make("Pendulum-v1")
    _, obs = jax.vmap(env.reset, (0, None))(jax.random.split(jax.random.PRNGKey(0), 4), env.default_params())
    cfg = PPOConfig(num_envs=4, num_steps=16, total_timesteps=128, num_minibatches=1, num_epochs=1, hidden_dim=16)
    actions, weights = {}, {}
    for mean in (True, False):
        weights[mean], policy, _ = train_ppo(env, None, cfg, **({} if mean else dict(deterministic=False)))
        actions[mean] = [np.asarray(policy.apply(None, policy.init_carry(4), obs, jnp.zeros(4, bool), jax.random.PRNGKey(k))[0]) for k in (1, 2)]
    np.testing.assert_array_equal(*actions[True])
    assert np.abs(actions[False][0] - actions[False][1]).max() > 1e-3
    jax.tree.map(np.testing.assert_array_equal, weights[True], weights[False])      # training itself is the same


class TwinShaping(Wrapper):
    """Adds `term(state, next_state)` to the reward of a twin."""

    def __init__(self, env, term):
        super().__init__(env)
        self.term = term

    def step(self, state, action, key, params):
        ns, obs, r, done, info = self.env.step(state, action, key, params)
        return ns, obs, r + self.term(state, ns), done, info


def test_non_finite_gradients_are_counted_and_stop_the_run():
    """A twin whose derivative is NaN (sqrt at zero) must not train silently."""
    pair = make_pair("lq-v0")
    bad = TwinShaping(pair.twin.env, lambda s, ns: jnp.sqrt(jnp.sum(ns.x) * 0.0))   # value 0, derivative NaN
    broken = pair._replace(twin=ContinuousAction(bad))
    cfg = SHACConfig(iterations=10, num_checkpoints=1)
    with pytest.raises(NonFiniteGradientError, match="10 of 10"):
        train_shac(broken, cfg, jax.random.PRNGKey(0))
    *_, usage = train_shac(broken, SHACConfig(iterations=10, num_checkpoints=1, max_nonfinite_fraction=1.0),
                           jax.random.PRNGKey(0))
    assert usage["nonfinite_updates"] == {"skipped": 10, "total": 10}
    *_, usage = train_shac(pair, cfg, jax.random.PRNGKey(0))
    assert usage["nonfinite_updates"]["skipped"] == 0


def test_learn_reports_and_refuses_non_finite_gradients(monkeypatch):
    """The same through `pg.learn`: the count is in the log, a broken twin raises."""
    import physical_gym.mbrl as mbrl
    pair = make_pair(ENV)
    broken = pair._replace(twin=ContinuousAction(TwinShaping(pair.twin.env, lambda s, ns: jnp.sqrt(ns.level * 0.0))))
    monkeypatch.setattr(mbrl, "make_pair", lambda name: broken)
    with pytest.raises(NonFiniteGradientError):
        pg.learn(ENV, "shac", steps=10_000)
    _, log = pg.learn(ENV, "shac", steps=10_000, max_nonfinite_fraction=1.0)
    assert log["nonfinite_updates"]["skipped"] == log["nonfinite_updates"]["total"] > 0


@pytest.mark.parametrize("env", PLANTS)
def test_command_line_ppo(env, tmp_path):
    from physical_gym.train.ppo import main
    main(["--env", env, "--num-envs", "8", "--num-steps", "16", "--total-timesteps", "256", "--num-minibatches", "2", "--hidden-dim", "16",
          "--out-dir", str(tmp_path)])
    assert (tmp_path / "metrics.json").exists()


@pytest.mark.parametrize("config", [dict(algo="shac", num_envs=4, horizon=8), dict(algo="ppo", num_envs=4, num_steps=8, num_minibatches=1)])
def test_learn_refuses_less_than_one_update(config):
    with pytest.raises(ValueError, match="budget"):
        pg.learn(ENV, steps=31, **config)


@pytest.mark.parametrize("algo, budget", [("shac", 0), ("ppo", 2000), ("mpc", 0)])
def test_command_line_mbrl(algo, budget, tmp_path):
    from physical_gym.mbrl.train import main
    out = main(["--env", ENV, "--algo", algo, "--budget", str(budget), "--seed", "0", "--out-dir", str(tmp_path)]
               + (["--twin-steps", "20000"] if algo == "shac" else []))
    assert out["ledger"]["real_steps"] <= budget
    if algo == "shac":
        assert out["ledger"]["nonfinite_updates"]["skipped"] == 0 < out["ledger"]["nonfinite_updates"]["total"]
    assert (tmp_path / "metrics.json").exists()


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
    plant, twin = pg.make(ENV)[0], pg.make(ENV, role="twin")[0]
    policy = pg.twin_mpc(twin, horizon=8, particles=64, candidates=32, scenarios=4)
    mpc = pg.evaluate(plant, policy, seed=1, episodes=8, max_steps=60)
    rand = pg.evaluate(plant, pg.baselines(ENV)["random"], seed=1, episodes=8, max_steps=60)
    assert mpc["return_mean"] > rand["return_mean"]


def test_evaluate_is_paired_and_reproducible():
    env, _ = pg.make(ENV)
    rule = pg.baselines(ENV)["rule"]
    a, b = (pg.evaluate(env, rule, seed=3, episodes=8) for _ in range(2))
    np.testing.assert_array_equal(a["returns"], b["returns"])
    assert a["worst_5pct"] <= a["return_mean"]
    assert a["scored_on"] == "plant" and a["complete"]


def test_evaluate_says_what_it_scored():
    rule = pg.baselines(ENV)["rule"]
    with pytest.warns(UserWarning, match="is a twin"):
        s = pg.evaluate("toy-tank-twin-v1", rule, episodes=2)
    assert s["scored_on"] == "twin"
    short = pg.evaluate(ENV, rule, episodes=2, max_steps=5)
    assert not short["complete"] and short["length_mean"] == 5
    env, _ = pg.make(ENV, randomize=True)
    np.testing.assert_array_equal(pg.evaluate(env, rule, episodes=2)["returns"], pg.evaluate(ENV, rule, episodes=2)["returns"])
    with pytest.raises(ValueError, match="ClipAction"):
        pg.evaluate(pg.ClipAction(env), rule, episodes=2)


@pytest.mark.parametrize("config", [CEMConfig(horizon=15, samples=64, elites=8, iterations=3),
                                    ICEMConfig(horizon=15, samples=64, elites=8, iterations=3),
                                    MPPIConfig(horizon=15, samples=128, temperature=5.0)],
                         ids=["cem", "icem", "mppi"])
def test_planning_through_the_wrong_twin_beats_random_on_the_pendulum(config):
    twin, _ = pg.make("Pendulum-v1", role="twin")
    mpc = pg.evaluate("Pendulum-v1", pg.shooting_mpc(twin, config), seed=1, episodes=8)
    rand = pg.evaluate("Pendulum-v1", pg.baselines("Pendulum-v1")["random"], seed=1, episodes=8)
    assert mpc["return_mean"] > rand["return_mean"] + 200


@pytest.mark.parametrize("n", [1, 8, 19])
def test_mapping_in_blocks_allows_empty_results(n):
    """``lax.map`` of JAX 0.5.0 divides by zero there; planners that keep no elites came to that point."""
    from physical_gym.core.fast import map_batched
    x = jnp.arange(n, dtype=jnp.float32)
    y, empty = jax.jit(lambda v: map_batched(lambda a: (a * a, jnp.zeros((0, 3, 2))), v, 8))(x)
    np.testing.assert_array_equal(y, np.arange(n) ** 2)
    assert empty.shape == (n, 0, 3, 2)


@pytest.mark.parametrize("episodes", [2, 5])
def test_a_planner_without_kept_elites_searches_in_blocks(episodes):
    whole, blocks = (pg.evaluate("toy-tank-v1", pg.learn("toy-tank-v1", "mppi", search_batch=b, horizon=5, samples=8, iterations=1)[0], episodes=episodes, max_steps=4)["returns"]
                     for b in (0, 4))
    np.testing.assert_allclose(whole, blocks, rtol=1e-4)


def test_scoring_uses_full_matrix_precision_as_training_does():
    """GPUs shorten matrix products by default; a precision chosen by the user stays."""
    from physical_gym.core.registry import make
    from physical_gym.core.rollout import random_policy
    from physical_gym.train.ppo import evaluate_policy
    env = make("Pendulum-v1")
    params = env.default_params()
    seen = []

    def watched(policy):
        def apply(*args):
            seen.append(jax.config.jax_default_matmul_precision)
            return policy.apply(*args)
        return pg.core.Policy(apply, policy.init_carry)
    ways = (lambda: pg.evaluate(ENV, watched(pg.baselines(ENV)["random"]), episodes=2, max_steps=2),
            lambda: evaluate_policy(env, params, watched(random_policy(env, params)), None, jax.random.PRNGKey(0), 2, 2))
    for chosen, used in ((None, "float32"), ("tensorfloat32", "tensorfloat32")):
        for score in ways:
            seen.clear()
            with jax.default_matmul_precision(chosen):
                score()
            assert seen and set(seen) == {used}

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Every learning method through `pg.learn` and through the command line, at a very small size: does it run, stay within its
budget of plant steps, and return a policy that `evaluate` accepts? Whether it learns is a question for the tables, not for a test."""
import dataclasses
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import physical_gym as pg
from physical_gym.agents import ALGOS
from physical_gym.core.rollout import Policy
from physical_gym.correction import plain, wrap
from physical_gym.envs import LearnerHooks
from physical_gym.mbrl import PrivilegedAccessError, make_pair, ppo_recurrent
from physical_gym.mbrl.planners import encode_action
from physical_gym.mbrl.train import algorithms, load_algo, main
from physical_gym.train.networks import DenseParams
from physical_gym.train.td3 import Nets, td3_target

ENV = "toy-tank-v1"
KEY = jax.random.PRNGKey(0)
OFF = dict(hidden=16, batch_size=32, num_envs=4, start_steps=64)
SMALL = {
    "ppo_recurrent": dict(num_envs=8, num_steps=32, num_minibatches=2, num_epochs=1, hidden_dim=16),
    "sac": OFF, "td3": OFF,
    "mbpo": dict(num_envs=2, epoch_steps=64, rollouts_per_step=8, updates_per_step=2, ensemble=2, model_hidden=(16,), hidden=(16,),
                 model_train_steps=5, batch=16, model_batch=16),
    "tdmpc2": dict(samples=32, pi_samples=4, elites=8, iterations=2, enc_dim=16, mlp_dim=16, latent_dim=16, num_q=3, batch=16, seed_steps=20),
    "dreamer": dict(deter=16, blocks=4, hidden=8, stoch=4, classes=4, units=8, enc_layers=1, dec_layers=1, ac_layers=1, bins=41,
                    num_envs=2, batch_size=4, batch_length=8, train_ratio=8.0, imag_length=4),
    "pets": dict(num_envs=2, trial_steps=16, hidden=(16, 16), weight_decay=(0.0, 0.0, 0.0), ensemble=2, particles=4, horizon=4, samples=20,
                 elites=5, iterations=2, epochs=1)}
STEPS = {"ppo_recurrent": 512, "sac": 256, "td3": 256, "dreamer": 300, "mbpo": 256}


@pytest.mark.parametrize("algo", sorted(SMALL))
def test_learn_returns_a_policy_within_the_budget(algo):
    steps = STEPS.get(algo, 96)
    policy, log = pg.learn(ENV, algo, steps=steps, **SMALL[algo])
    assert 0 < log["plant_steps"] <= steps and log["twin_steps"] == 0
    score = pg.evaluate(ENV, policy, seed=1, episodes=4, max_steps=20)
    assert np.isfinite(score["return_mean"])


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_learn_on_the_reconstructed_state(algo):
    size = dict(num_envs=8, num_steps=32, num_minibatches=1, num_epochs=1) if algo == "ppo" else SMALL[algo]
    policy, log = pg.learn(ENV, algo, steps=256, obs="belief", **size)
    assert 0 < log["plant_steps"] <= 256
    assert np.isfinite(pg.evaluate(ENV, policy, seed=1, episodes=4, max_steps=20, obs="belief")["return_mean"])
    with pytest.raises(ValueError):
        pg.learn(ENV, algo, steps=256, obs="full", **size)                 # learners never see the true state


@pytest.mark.parametrize("algo", ["sac", "tdmpc2"])
def test_command_line(algo, tmp_path):
    main(["--env", "lq-v0", "--algo", algo, "--budget", str(STEPS.get(algo, 96)), "--seed", "0", "--eval-episodes", "4", "--num-checkpoints", "1",
          "--override", json.dumps(SMALL[algo]), "--out-dir", str(tmp_path)])
    ledger = json.loads((tmp_path / "metrics.json").read_text())["ledger"]
    assert 0 < ledger["real_steps"] <= ledger["budget"]


def test_every_registered_method_is_installed_and_documented():
    for name in algorithms():
        _, Config, train, make_act = load_algo(name)
        assert dataclasses.is_dataclass(Config) and callable(train) and callable(make_act)
    assert set(ALGOS) - {"ppo_twin", "cem", "mppi"} <= set(algorithms())
    with pytest.raises(ValueError, match="algo must be one of"):
        pg.learn(ENV, "no-such-method", steps=10)


def test_recurrent_policy_remembers_and_forgets():
    pair, cfg = make_pair(ENV), ppo_recurrent.Config(**SMALL["ppo_recurrent"])
    theta, *_ = ppo_recurrent.train(pair, cfg, KEY, 512)
    act, h0 = ppo_recurrent.make_act(pair, cfg)
    _, o1 = pair.plant.reset(jax.random.PRNGKey(1))
    o2 = jax.tree.map(lambda x: x + 0.3, o1)
    _, h1 = act(theta, h0, o1, True, KEY)
    _, after_o1 = act(theta, h1, o2, False, KEY)
    _, fresh = act(theta, h1, o2, True, KEY)
    _, start = act(theta, h0, o2, True, KEY)
    assert not np.allclose(after_o1, fresh)                 # the memory carries o1 ...
    np.testing.assert_array_equal(fresh, start)             # ... and is cleared at the start of an episode


def test_td3_target_by_hand():
    """One linear layer per network, so that the target can be computed on paper."""
    actor = [DenseParams(jnp.array([[0.0]]), jnp.array([jnp.arctanh(0.9)]))]           # pi(s) = 0.9
    q = [DenseParams(jnp.array([[[1.0], [2.0]], [[1.0], [3.0]]]), jnp.array([[0.0], [-1.0]]))]  # s + 2a, s + 3a - 1
    nets = Nets(None, None, actor, q)
    o2, r = jnp.array([[1.0], [1.0]]), jnp.array([0.5, 0.5])
    y = td3_target(nets, 0.9, r, o2, jnp.array([0.0, 1.0]), jnp.array([[0.3], [0.3]]))
    np.testing.assert_allclose(y, [3.2, 0.5], rtol=1e-6)    # 0.9 + 0.3 is cut to 1: Q = (3, 3); a terminal step gets no bootstrap
    y = td3_target(nets, 0.9, r, o2, jnp.zeros(2), jnp.array([[-0.3], [-0.3]]))
    np.testing.assert_allclose(y, [0.5 + 0.9 * 1.8] * 2, rtol=1e-6)                     # min(2.2, 1.8)


@pytest.mark.parametrize("env", ["toy-tank-v1", "adaptive-optics-modal14-v1"])
def test_a_correction_of_zero_is_the_controller_itself(env):
    """Learning on a controller starts from it: with no correction the wrapped plant and the policy that comes back out act like the
    controller alone, reading for reading, on the same episodes."""
    rule = pg.baselines(env)["rule"]
    pair = make_pair(env)
    inside = wrap(pair, rule, scale=0.3, stack=3)
    zero = Policy(lambda theta, c, o, first, key: (jnp.zeros((len(first), pair.plant.act_dim)), c), lambda n: ())
    back = plain(inside.plant, zero)
    alone = pg.evaluate(env, rule, seed=3, episodes=4, max_steps=40)["returns"]
    flat = Policy(lambda theta, c, o, d, k: (lambda u, m: (jax.vmap(pair.twin.decode)(u), m))(*back.apply(theta, c, o, d, k)), back.init_carry)
    np.testing.assert_allclose(pg.evaluate(env, flat, seed=3, episodes=4, max_steps=40)["returns"], alone, rtol=1e-4)


def _play(env, policy, theta, steps=30):
    """(rewards, actions) of one episode, drawn with the same keys for every policy."""
    def body(c, t):
        state, o, mem, first = c
        a, mem = policy.apply(theta, mem, jax.tree.map(lambda x: x[None], o), first[None], jax.random.fold_in(KEY, t))
        state, o, r, _, _ = env.step(state, a[0], jax.random.fold_in(KEY, 100 + t))
        return (state, o, mem, jnp.bool_(False)), (r, a[0])
    state, o = env.reset(KEY)
    return jax.lax.scan(body, (state, o, policy.init_carry(1), jnp.bool_(True)), jnp.arange(steps))[1]


def _numbers(o):
    return jnp.concatenate([jnp.ravel(x).astype(jnp.float32) for x in jax.tree.leaves(o)])


HOOKS = {"none": LearnerHooks(),
         "view": LearnerHooks(view=lambda o: jnp.tanh(_numbers(o))[:2]),
         "action": LearnerHooks(action=lambda u, o: jnp.where(jnp.sum(jnp.tanh(_numbers(o))) > 0.5, -u, 0.5 * u))}


@pytest.mark.parametrize("hooks, on", [("none", True), ("view", True), ("view", False), ("action", False)])
@pytest.mark.parametrize("obs", [None, "belief"])
def test_the_policy_comes_back_out_of_the_wrapper_unchanged(obs, hooks, on):
    """A policy on the wrapped plant and its translation for the bare plant play the same episode."""
    pair = make_pair(ENV) if obs is None else make_pair(ENV, obs_level=obs)
    inside = wrap(pair, pg.baselines(ENV)["rule"] if on else None, scale=0.3, stack=3, reward_shift=0.5, hooks=HOOKS[hooks]).plant
    w = 0.01 * jax.random.normal(KEY, (inside.observation_space().shape[0], pair.plant.act_dim))
    policy = Policy(lambda theta, c, o, first, key: (jnp.tanh(o @ theta), c), lambda n: ())
    np.testing.assert_allclose(_play(inside, policy, w)[0] + 0.5, _play(pair.plant, plain(inside, policy), w)[0], rtol=1e-4, atol=1e-4)


def test_a_learner_sees_the_view_and_acts_through_the_map():
    pair, u = make_pair(ENV), jnp.array([0.4])
    _, o = pair.plant.reset(KEY)
    assert wrap(pair, None, hooks=HOOKS["none"]) is pair
    np.testing.assert_allclose(wrap(pair, None, hooks=HOOKS["view"]).plant.reset(KEY)[1], HOOKS["view"].view(o))
    mapped = wrap(pair, None, hooks=HOOKS["action"]).plant
    r = mapped.step(mapped.reset(KEY)[0], u, KEY)[2]
    s, _ = pair.plant.reset(KEY)
    np.testing.assert_allclose(r, pair.plant.step(s, HOOKS["action"].action(u, o), KEY)[2], rtol=1e-6)


def test_a_controller_with_a_filter_hears_which_action_was_taken():
    """The memory of this controller is the last action it was told of. Its own proposal is always 0.2 in the units of the learner."""
    pair = make_pair(ENV)
    own = pair.twin.decode(jnp.array([0.2]))
    controller = Policy(lambda theta, c, o, first, key: (jax.tree.map(lambda x: x[None], own), c), lambda n: jnp.zeros((n, 1)))
    hooks = LearnerHooks(executed=lambda memory, action: jnp.ravel(encode_action(pair.twin, action)))
    inside = wrap(pair, controller, scale=0.3, hooks=hooks).plant
    state, _ = inside.reset(KEY)
    state = inside.step(state, jnp.array([1.0]), KEY)[0]
    memory = [x for x in jax.tree.leaves(state[3])]
    np.testing.assert_allclose(memory[0], [[0.5]], rtol=1e-5)
    constant = Policy(lambda theta, c, o, first, key: (jnp.ones((len(first), 1)), c), lambda n: ())
    back = plain(inside, constant)
    a, carry = back.apply(None, back.init_carry(2), jax.tree.map(lambda x: jnp.stack([x, x]), pair.plant.reset(KEY)[1]), jnp.ones(2, bool), KEY)
    np.testing.assert_allclose(a, [[0.5], [0.5]], rtol=1e-5)
    np.testing.assert_allclose(jnp.ravel(carry[1]), [0.5, 0.5], rtol=1e-5)


@pytest.mark.parametrize("algo", ["sac", "shac"])
def test_learn_on_the_rule(algo):
    size = SMALL["sac"] if algo == "sac" else dict(num_envs=4, horizon=8)
    policy, log = pg.learn(ENV, algo, steps=256, on="rule", scale=0.2, stack=2, reward_shift=-0.1, **size)
    assert log["on"] == "rule"
    assert np.isfinite(pg.evaluate(ENV, policy, seed=1, episodes=4, max_steps=20)["return_mean"])
    with pytest.raises(ValueError, match="has no controller"):
        pg.learn(ENV, algo, steps=256, on="no-such-controller", **size)


def test_learn_on_the_lqg_controller():
    """Another controller of the environment as the base. SHAC goes through it: the gradient must stay finite."""
    env = "adaptive-optics-modal14-v1"
    policy, log = pg.learn(env, "shac", steps=64, on="lqg", scale=0.1, num_envs=4, horizon=8)
    assert log["on"] == "lqg" and log["plant_steps"] == 0 and log["nonfinite_updates"]["skipped"] == 0
    assert np.isfinite(pg.evaluate(env, policy, seed=1, episodes=4, max_steps=20)["return_mean"])


@pytest.mark.parametrize("env, on", [("toy-tank-v1", None), ("adaptive-optics-modal14-v1", "rule")])
@pytest.mark.parametrize("algo", ["cem", "mppi"])
def test_planners_need_no_training(env, on, algo):
    kw = {} if on is None else {"on": on, "scale": 0.1}
    policy, log = pg.learn(env, algo, horizon=2, samples=16, iterations=1, particles=2, **({"elites": 4} if algo == "cem" else {}), **kw)
    scored = 16 if algo == "mppi" else 16 + 1 + 1 + (on is not None)        # iCEM also scores a kept elite, the mean, and the controller itself
    assert log["plant_steps"] == log["twin_steps"] == 0 and log["twin_steps_per_decision"] == scored * 2 * 2
    assert np.isfinite(pg.evaluate(env, policy, seed=1, episodes=2, max_steps=10)["return_mean"])
    with pytest.raises(ValueError, match="learns nothing"):
        pg.learn(env, algo, steps=100)


def test_the_wrapper_opens_no_way_to_the_state_of_the_plant():
    """The critic of an asymmetric PPO asks for `privileged`: frames and a controller around the plant must not make it answer."""
    pair = make_pair(ENV)
    inside = wrap(pair, pg.baselines(ENV)["rule"], stack=2)
    state, _ = inside.plant.reset(KEY)
    with pytest.raises(PrivilegedAccessError):
        inside.plant.privileged(state, ())
    params = pair.twin.default_params()
    assert set(inside.twin.privileged(inside.twin.reset(KEY, params)[0], params)) == {"level", "inflow", "z", "leak"}
    with pytest.raises(PrivilegedAccessError):
        pg.learn(ENV, "ppo", steps=256, stack=2, asymmetric=True, num_envs=8, num_steps=32, num_minibatches=1, num_epochs=1)


def test_episode_curves_of_the_off_policy_learners_are_returned():
    _, log = pg.learn(ENV, "sac", steps=600, **OFF)
    assert "train_episode_return" in log["curves"]


def test_ppo_in_the_twin_spends_no_plant_step():
    policy, log = pg.learn(ENV, "ppo_twin", steps=256, num_envs=8, num_steps=32, num_minibatches=1, num_epochs=1)
    assert log["plant_steps"] == 0 and log["twin_steps"] == 256
    assert np.isfinite(pg.evaluate(ENV, policy, seed=1, episodes=4, max_steps=20)["return_mean"])


@pytest.mark.parametrize("algo", ["ppo", "sac", "td3", "shac", "mbpo", "ppo_recurrent"])
def test_the_discount_reaches_the_learner(algo, monkeypatch):
    """A learner that is told a discount trains with it: with 0 it does not look ahead, so it must end with other networks than with 0.99."""
    size = {"ppo": dict(num_envs=8, num_steps=32, num_minibatches=1, num_epochs=2), "shac": dict(num_envs=4, horizon=8)}.get(algo) or SMALL[algo]
    obs = jax.tree.map(lambda x: x[None], make_pair(ENV).plant.reset(KEY)[1])

    def action(gamma):
        policy, log = pg.learn(ENV, algo, steps=256, gamma=gamma, **size)
        assert log["gamma"] == gamma
        return jnp.concatenate([jnp.ravel(x) for x in jax.tree.leaves(policy.apply(None, policy.init_carry(1), obs, jnp.ones(1, bool), KEY)[0])])
    assert not np.allclose(action(0.0), action(0.99), atol=1e-7)


def test_stacked_plant_stays_sealed():
    from physical_gym.core.wrappers import WithPrivileged
    env = WithPrivileged(wrap(make_pair(ENV), None, stack=2).plant)
    with pytest.raises(PrivilegedAccessError):
        env.privileged_of(env.reset(KEY, ())[0], ())


@pytest.mark.parametrize("algo", ["sac", "td3", "mbpo", "shac"])
def test_no_forced_first_update(algo):
    with pytest.raises(ValueError, match="steps|budget"):
        pg.learn(ENV, algo, steps=1, num_envs=2)


def test_ppo_stays_within_a_small_budget():
    size = dict(num_envs=4, num_minibatches=1, num_epochs=1)
    assert pg.learn(ENV, "ppo", steps=30, num_steps=4, **size)[1]["plant_steps"] == 16
    with pytest.raises(ValueError, match="less than one rollout"):
        pg.learn(ENV, "ppo", steps=16, num_steps=8, **size)


@pytest.fixture(scope="module")
def neural_model():
    from examples import physics_pendulum as demo
    return demo.fit(iterations=4, batch=8)[0]


@pytest.fixture
def neural_task(neural_model, temporary_registrations):
    name = "LearnerSmokePendulum-v1"
    neural_model.register(name)
    return name


@pytest.mark.parametrize("algo", sorted(SMALL))
def test_other_learners_accept_a_network_by_name(neural_task, algo):
    steps = STEPS.get(algo, 96)
    policy, log = pg.learn(neural_task, algo, seed=405, steps=steps, **SMALL[algo])
    assert log["plant_steps"] == log["twin_steps"] == 0
    assert 0 < log["surrogate_steps"] <= steps
    if algo in ("sac", "td3"):
        assert "train_episode_end_steps" in log["curves"]
    if algo == "mbpo":
        assert log["model_steps"] > 0
    score = pg.evaluate("Pendulum-v1", policy, seed=9003, episodes=2, max_steps=5)
    assert np.isfinite(score["return_mean"])

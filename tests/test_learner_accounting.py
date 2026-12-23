# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""What the learners count, when they start, and what they leave alone: each test failed before the fix it belongs to."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from physical_gym.mbrl import make_pair, mbpo, pets, planners, shac


def _mbpo(num_envs, budget, **kw):
    cfg = mbpo.MBPOConfig(**{**dict(num_envs=num_envs, epoch_steps=100, init_random_steps=40, rollouts_per_step=8, updates_per_step=3, ensemble=2,
                                    model_hidden=(8, 8), model_train_steps=2, hidden=(8, 8), batch=16, num_checkpoints=1), **kw})
    _, _, metrics, usage = mbpo.train_mbpo(make_pair("lq-v0"), cfg, jax.random.PRNGKey(0), budget)
    return cfg, metrics, usage


@pytest.mark.parametrize("n", [1, 4])
def test_mbpo_counts_per_plant_step_and_waits_for_the_first_fit(n):
    cfg, metrics, usage = _mbpo(n, 800)
    pl = usage["plan"]
    real = pl["real_steps"]
    assert real == 800 and pl["epochs"] == 8
    first = real // pl["epochs"]                                                # plant steps before the first fit
    assert usage["model_steps"] == cfg.rollouts_per_step * (real - first)
    updates = np.asarray(metrics["policy_updates"])
    assert updates[0] == 0 and updates.sum() == cfg.updates_per_step * (real - first)


def test_mbpo_model_free_control_does_one_update_per_plant_step():
    _, metrics, usage = _mbpo(4, 800, model_free=True)
    assert np.asarray(metrics["policy_updates"]).sum() == usage["real_steps"] - 40



def test_entropy_keeps_its_gradient_where_tanh_saturates():
    from physical_gym.mbrl.common import mlp_init, rms_init
    net = mlp_init(jax.random.PRNGKey(0), (1, 4, 2), out_scale=0.0)

    def logp(mean):
        last = net[-1]._replace(b=jnp.stack([mean, jnp.float32(0.0)]))
        return mbpo.actor_sample(mbpo.ActorParams((*net[:-1], last), rms_init(1)), jnp.zeros((1, 1)), jax.random.PRNGKey(3))[1][0]
    e = float(jax.random.normal(jax.random.PRNGKey(3), (1, 1))[0, 0])
    v, g = jax.value_and_grad(logp)(jnp.float32(12.0))
    exact = -0.5 * e ** 2 - 0.5 * np.log(2 * np.pi) - 2 * (np.log(2) - (12.0 + e))
    assert abs(float(v) - exact) < 1e-3 and abs(float(g) - 2.0) < 1e-3


@pytest.mark.parametrize("why", ["warm-up of the critic", "gradient not finite"])
def test_shac_skipped_update_leaves_actor_and_adam(why):
    pair = make_pair("toy-tank-v1")
    cfg = shac.SHACConfig(num_envs=4, horizon=4, iterations=4, critic_iters=1, critic_minibatches=1, hidden=(8, 8), critic_warmup=2)
    init, update, *_ = shac.make_shac(pair, cfg)
    st = init(jax.random.PRNGKey(0))
    st = st._replace(opt_actor=jax.tree.map(lambda x: x + jnp.ones_like(x), st.opt_actor))
    if why != "warm-up of the critic":
        st = st._replace(obs=st.obs * jnp.nan)
    new = update(st, jnp.int32(0 if why == "warm-up of the critic" else 3))[0]
    same = jax.tree.map(lambda a, b: bool(jnp.array_equal(a, b)), (st.policy.net, st.policy.log_std, st.opt_actor), (new.policy.net, new.policy.log_std, new.opt_actor))
    assert all(jax.tree.leaves(same))


def test_plan_of_an_observed_task_ends_with_the_episode():
    """Two steps of planning from x = (0, 10). An action a costs 40 a^2 at once and moves the next state to 10.2 + 2 a, whose square is
    the cost of the next step: the best first action is -40.8 / 88. In the last step of the episode nothing follows and the best action is 0.
    The state has to be this large: from a state of the reset both actions are smaller than the error of the search, and a planner that
    forgets the clock would pass."""
    pair = make_pair("lq-v0")
    cfg = planners.Config(planner="cem", horizon=2, samples=256, elites=16, iterations=8, particles=1, init_std=0.5, stop_at_limit=True)
    policy = planners.mpc_policy(pair, cfg)
    pp, c0 = planners.train(pair, cfg, jax.random.PRNGKey(0), 0)[0], policy.init_carry(1)

    def act(k):
        a, _ = policy.apply(pp, c0._replace(k=jnp.full((1,), k, jnp.int32)), jnp.array([[0.0, 10.0]]), jnp.zeros(1, bool), jax.random.PRNGKey(3))
        return float(jnp.squeeze(jax.tree.leaves(a)[0]))
    steps = pair.episode_steps
    np.testing.assert_allclose([act(0), act(steps - 2), act(steps - 1)], [-40.8 / 88, -40.8 / 88, 0.0], atol=0.02)


def test_pets_fits_before_the_plan_and_gives_up_no_trial():
    s = pets.plan_schedule(pets.PETSConfig(), 1000, 2000)
    assert s["trials"] == 2 and pets.fit_before(pets.PETSConfig(), s["trials"]).any()
    one, ten = (pets.plan_schedule(pets.PETSConfig(num_checkpoints=c), 1300, 100) for c in (1, 10))
    assert one["trials"] == ten["trials"] == 13 and ten["trials"] % ten["num_checkpoints"] == 0


@pytest.mark.parametrize("size", [32, 27])
def test_pets_pass_visits_every_bootstrap_row_once(size, monkeypatch):
    from physical_gym.mbrl.buffer import buffer_add, buffer_init
    from physical_gym.mbrl.common import adam_init
    cfg = pets.PETSConfig(hidden=(4,), weight_decay=(0.0, 0.0), ensemble=3, batch=8, epochs=2, learn_termination=False)
    x = jnp.arange(32.0)[:, None]
    rows = pets.Row(x, jnp.zeros((32, 1)), jnp.zeros(32), x, jnp.zeros(32))
    data = buffer_add(buffer_init(jax.tree.map(lambda v: v[0], rows), 32), rows)
    m = pets.ensemble_init(jax.random.PRNGKey(0), 1, 1, cfg)
    seen, forward = [], pets.ensemble_forward
    monkeypatch.setattr(pets, "ensemble_forward", lambda mm, o, a, dtype=None: (seen.append(np.asarray(o[..., 0])), forward(mm, o, a, dtype))[1])
    with jax.disable_jit():
        pets.ensemble_fit(m, adam_init((m.w, m.b, m.max_logvar, m.min_logvar)), data, size, jax.random.PRNGKey(1), cfg)
    assert len(seen) == 8
    passes = [np.sort(np.concatenate(seen[4 * p:4 * p + 4], 1)[:, :size], 1) for p in range(2)]
    np.testing.assert_array_equal(passes[0], passes[1])         # the same bootstrap sample, in another order
    assert not np.array_equal(np.concatenate(seen[:4], 1), np.concatenate(seen[4:], 1))



def test_mbpo_reports_failed_model_fits(monkeypatch):
    """500 failed updates in 99 fits of 500 are above the limit of 1 %; the discarded first fit neither fails nor dilutes."""
    from physical_gym.mbrl.common import NonFiniteGradientError
    cfg, pl = mbpo.MBPOConfig(model_train_steps=500), {"epochs": 100}
    assert mbpo.check_model_fit(cfg, pl, [0] + [5] * 99) == {"skipped": 495, "total": 49_500}
    with pytest.raises(NonFiniteGradientError):
        mbpo.check_model_fit(cfg, pl, [0, 500] + [0] * 98)
    fit = mbpo.model_fit
    monkeypatch.setattr(mbpo, "model_fit", lambda *a: (lambda m, o, x: (m, o, (x[0], jnp.int32(2))))(*fit(*a)))
    _, metrics, usage = _mbpo(1, 400, max_nonfinite_fraction=1.0)
    bad = np.asarray(metrics["model_updates_skipped"])
    assert bad[0] == 0 and (bad[1:] == 2).all() and usage["nonfinite_model_updates"] == {"skipped": 2 * (len(bad) - 1), "total": 2 * (len(bad) - 1)}


def test_shac_refuses_a_warm_up_that_takes_every_iteration():
    cfg = shac.SHACConfig(num_envs=256, horizon=128, twin_steps=1_000_000, num_checkpoints=1, critic_warmup=30)
    with pytest.raises(ValueError, match="30 iterations.*never be updated"):
        shac.train_shac(make_pair("toy-tank-v1"), cfg, jax.random.PRNGKey(0))
    assert shac.resolve(shac.replace(cfg, critic_warmup=29)).iterations == 30


def test_shac_checkpoints_do_not_lengthen_the_run():
    cfg = shac.SHACConfig(num_envs=64, horizon=32, twin_steps=2048, num_checkpoints=10)
    assert (shac.resolve(cfg).iterations, shac.resolve(cfg).num_checkpoints) == (1, 1)
    with pytest.raises(ValueError, match="do not pay"):
        shac.resolve(shac.replace(cfg, twin_steps=2047))

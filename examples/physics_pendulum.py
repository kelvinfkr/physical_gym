# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Run from the package root with python -m examples.physics_pendulum.

Use --load to reuse the saved network. Both roles of the new name run that network.
"""
import argparse

import jax
import jax.numpy as jnp

import physical_gym as pg
from physical_gym.envs.classic import PendulumState
from physical_gym.envs.classic.pendulum import wrap_angle
from physical_gym.mbrl.common import TwinState, mlp_apply, mlp_init

SOURCE = "Pendulum-v1"
NAME = "NeuralPendulum-v1"
TWIN = pg.core.make("Pendulum-twin-v1")


def points(key):
    """Sample the twin prior, the full speed range and a torque in N m."""
    kp, kx = jax.random.split(key)
    p = TWIN.sample_params(kp)
    angle, speed, torque = jax.random.uniform(kx, (3,), minval=-1.0, maxval=1.0)
    s = PendulumState(jnp.pi * angle, p.max_speed * speed, jnp.int32(0))
    return TwinState(s, p), jnp.array([p.max_torque * torque])


def residual(state, action, new):
    """Speed error in rad/s after a 50 ms step with the speed limit applied."""
    s, p = state
    acc = 1.5 * p.gravity * jnp.sin(s.theta) / p.length + 3 * action[0] / (p.mass * p.length**2)
    expected = jnp.clip(s.theta_dot + p.dt * acc, -p.max_speed, p.max_speed)
    return new.env_state.theta_dot - expected


def step(weights, state, action, key):
    """The MLP supplies acceleration. Integrate speed first and price the old state."""
    s, p = state
    torque = jnp.clip(action[0], -p.max_torque, p.max_torque)
    x = jnp.stack([jnp.sin(s.theta), torque / p.max_torque, (p.length - 0.9) / 0.09, (p.mass - 1.2) / 0.12])
    acc = 20.0 * mlp_apply(weights, x)[0]
    speed = jnp.clip(s.theta_dot + p.dt * acc, -p.max_speed, p.max_speed)
    new = PendulumState(s.theta + p.dt * speed, speed, s.t + 1)
    reward = -(wrap_angle(s.theta)**2 + 0.1 * s.theta_dot**2 + 0.001 * torque**2)
    # A constant negative logit gives zero termination probability. The environment handles time limits.
    return TwinState(new, p), TWIN.observe(new, p), reward, jnp.float32(-1e6)


def network():
    return pg.Surrogate(SOURCE, step, lambda key: mlp_init(key, (4, 32, 32, 1)), physics_loss=residual)


def fit(iterations=4000, batch=256):
    return pg.fit_surrogate(SOURCE, kind=network(), data=None, collocation=points, members=1,
                            iterations=iterations, batch=batch, lr=0.003, seed=11)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="neural_pendulum.npz")
    parser.add_argument("--load", action="store_true")
    args = parser.parse_args()
    if not args.load:
        fitted, log = fit()
        fitted.save(args.weights)
        print("Final mean squared speed residual", log["loss"][-1])

    fitted = pg.Surrogate.load(args.weights, like=network())
    fitted.register(NAME)
    env, params = pg.make(NAME)
    reset_key, step_key = jax.random.split(jax.random.PRNGKey(101))
    obs, state = env.reset(reset_key, params)
    print("After zero torque", env.step(step_key, state, jnp.zeros(1), params)[0])
    print(pg.check_surrogate(SOURCE, fitted, against="twin", episodes=8, seed=102))
    policy, log = pg.learn(NAME, "sac", steps=30_000, seed=23)
    print("Network steps", log["surrogate_steps"], "plant training steps", log["plant_steps"])
    score = pg.evaluate(SOURCE, policy, seed=9001, episodes=32)
    print("Mean return on", SOURCE, score["return_mean"])


if __name__ == "__main__":
    main()

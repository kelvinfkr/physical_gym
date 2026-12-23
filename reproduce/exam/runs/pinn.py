# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The network environment that takes the place of the twin in the rows ``*_in_pinn``."""
import jax
import jax.numpy as jnp

from physical_gym.envs.pinn import battery as B, make_loon, make_optics, make_rocket, make_tokamak
from physical_gym.envs.pinn.env import _battery_net


PUBLIC = {"adaptive-optics-v1": make_optics, "rocket-landing-v1": make_rocket, "loon-balloon-v2": make_loon}
HAVE = ("battery-fastcharge-v1", "tokamak-v2", *PUBLIC)


def network_env(name, env):
    if name in PUBLIC:
        return PUBLIC[name](obs_level=env.obs_level, **({"smooth": env.smooth} if "smooth" in env.__dict__ else {}))
    if name == "tokamak-v2":
        return make_tokamak(obs_level=env.obs_level)
    if name == "battery-fastcharge-v1":
        return battery(env.obs_level, env.smooth)
    raise ValueError(f"No network row for {name}.")


def battery(obs_level, smooth):
    """The battery runs used a single network member with early stopping disabled.
    Keep the member selection and the stop flag in the cost, state and convergence test.
    """
    A = B.adapter()
    with jax.ensure_compile_time_eval():
        net, sizes, meta = _battery_net(None)
        nets = jax.tree.map(lambda x: x[None], net)

    class BatteryPinnEnv(A.BatteryFastChargeEnv):
        def transition(self, st, action, w_amb, params):
            member = jnp.int32(0)
            a = jnp.clip(jnp.reshape(A._f(action), ()), -1.0, 1.0)
            th = B.cell_theta(st.cell)
            s, i_cmd = st.s, 0.5 * A.I_MAX * (a + 1.0)
            pr = B.apply(jax.tree.map(lambda x: x[member], nets), s, i_cmd, th, sizes)
            s2, t, m = pr.s, st.t + 1, A.DT / 60.0
            q = st.q + pr.i * A.DT / 3600.0
            reached = q >= A.Q_TARGET
            late = (t >= params.horizon) & ~reached
            plating, hot = pr.phi < 0.0, s["Ts"] - 273.15 > params.T_lim_C
            lost = (s2["q_sei"] - s["q_sei"] + s2["q_pl"] - s["q_pl"]) * 1e6
            if self.smooth:
                g = jax.nn.sigmoid((A.Q_TARGET - st.q) / 0.004)
                c_time, c_pl = m * g, m * g * jax.nn.sigmoid(-pr.phi / 0.004)
                c_hot = m * jax.nn.sigmoid((s["Ts"] - 273.15 - params.T_lim_C) / 0.3)
                missed = late * jnp.clip((A.Q_TARGET - q) / A.Q_TARGET, 0.0, 1.0)
            else:
                c_time, c_pl, c_hot, missed = A._f(m), m * plating, m * hot, late
            stop = jnp.bool_(False)
            costs = {"time": c_time, "lithium_loss": params.c_age * lost, "plating_margin": params.c_viol * c_pl,
                     "overtemperature": params.c_viol * c_hot, "not_charged": params.fail_cost * jnp.where(stop, 1.0, missed)
                     + stop * m * (params.horizon - t)}
            costs = {k: v.astype(jnp.float32) for k, v in costs.items()}
            info = {"costs": costs, "violations": {"plating_margin": plating, "overtemperature": hot, "not_charged": late | stop},
                    "truncated": jnp.bool_(False), "converged": ~stop, "success": reached,
                    "diagnostics": {"plating_margin_V": pr.phi.astype(jnp.float32), "lost_lithium_uAh": lost.astype(jnp.float32),
                                    "core_temp_C": (s2["Tc"] - 273.15).astype(jnp.float32)}}
            s2 = jax.tree.map(lambda a, b: jnp.where(stop, a, b), s, s2)
            ns = A.FastChargeState(t, st.cell, s2, q, st.amb, pr.i, pr.V)
            return ns, -sum(costs.values()), reached | late | stop, info

    BatteryPinnEnv.__module__ = A.__name__
    env = BatteryPinnEnv(obs_level=obs_level, role="twin", smooth=smooth)
    env.name, env.network = "battery-fastcharge-pinn-v1", meta
    return env

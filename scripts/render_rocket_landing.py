# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""One flight of rocket-landing-v1 as a GIF, next to what the policy cannot see.

    python scripts/render_rocket_landing.py --out docs/media/rocket_landing.gif      # needs matplotlib and pillow

Position, attitude, chamber pressure, legs, deck motion and all curves come from the simulation.  The outline of the vehicle and of the flame is drawn.
"""
import argparse

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from physical_gym import assim  # noqa: E402
from physical_gym.envs.rocket_landing import jax_core as jc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="rocket_landing.gif")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--policy", default="rule_over_cap")
ap.add_argument("--still", default="", help="also save the frame at the middle of the burn as a PNG")
a = ap.parse_args()

env = assim.make("rocket-landing-v1", obs="belief")
base, params = env.env, env.default_params()
policy, veh, plat = base.baselines()[a.policy], base.p.veh, base.p.plat


def record(s, o):
    """Everything a frame needs."""
    s = s.env_state
    y = s.y
    m = jc.barge_motion(s.sea, s.t)
    s_r = jc.mass_properties(veh, y[13], y[14])[2]
    xs = jnp.linspace(-200.0, 200.0, 81)
    sea = jax.vmap(lambda q: jc.surface(plat, s.sea, m, 1e4, q, s.t)[0])(xs)
    deck = jax.vmap(lambda q: jc.surface(plat, s.sea, m, q, 0.0, s.t)[0])(jnp.array([-0.499, 0.499]) * plat.length)
    foot = y[:3] - jc.quat_to_mat(y[6:10])[:, 2] * s_r
    return dict(foot=foot, axis=jc.quat_to_mat(y[6:10])[:, 2], pos=y[:3], vel=y[3:6], thrust=o["chamber_pressure"], legs=o["legs"], sea=sea, deck=deck, t=s.t, height=o["height"],
                truth=base.belief_truth(s), mean=o["belief_mean"], std=o["belief_std"], book=o["propellant_book"], sounding=base_wind(o, y[2]))


def base_wind(o, h):
    """Wind of the balloon sounding at the present height."""
    from physical_gym.envs.rocket_landing.estimator import sounding_wind
    return sounding_wind(o["sounding"], h)


def step(c, k):
    """One decision; the state is held after the end."""
    s, o, m, done, ok = c
    act, m = policy.apply(None, m, jax.tree.map(lambda x: x[None], o), done[None], k)
    s1, o1, _, d, info = env.step(s, act[0], k, params)
    s1, o1 = jax.tree.map(lambda p, q: jnp.where(done, p, q), (s, o), (s1, o1))
    ok = jnp.where(done, ok, info["success"])
    return (s1, o1, m, done | d, ok), (record(s1, o1), done | d, ok)


k0, k1 = jax.random.split(jax.random.PRNGKey(a.seed))
s0, o0 = jax.jit(env.reset)(k0, params)
_, (R, done, ok) = jax.jit(lambda: jax.lax.scan(step, (s0, o0, policy.init_carry(1), jnp.array(False), jnp.array(False)), jax.random.split(k1, 900)))()
R = jax.tree.map(np.asarray, R)
n = int(np.argmax(np.asarray(done))) + 1
burn = int(np.argmax(R["thrust"] > 0.2))
print(f"{n} decisions, engine on at {R['t'][burn]:.1f} s and {R['pos'][burn, 2]:.0f} m, landed: {bool(ok[-1])}, final speed {np.linalg.norm(R['vel'][n - 1]):.1f} m/s")

BG, FG, DIM = "#0b0e14", "#e8e8e8", "#7a8190"
TRUE, EST, PRIOR = "#ffb454", "#59c2ff", "#7a8190"
plt.rcParams.update({"font.size": 8.5, "text.color": FG, "axes.labelcolor": "#c8c8c8", "xtick.color": "#c8c8c8", "ytick.color": "#c8c8c8", "axes.edgecolor": "#3a4150"})
fig = plt.figure(figsize=(9.6, 4.8), facecolor=BG, dpi=100)
grid = fig.add_gridspec(4, 3, width_ratios=[0.8, 1.15, 1.35], left=0.065, right=0.985, top=0.87, bottom=0.1, wspace=0.24, hspace=0.22)
far, near = fig.add_subplot(grid[:, 0], facecolor=BG), fig.add_subplot(grid[:, 1], facecolor="#0f1624")
rows = [fig.add_subplot(grid[i, 2], facecolor=BG) for i in range(4)]
T = R["t"][:n]

x, z = R["pos"][:n, 0] / 1e3, R["pos"][:n, 2] / 1e3
far.plot(x, z, color="#2b3242", lw=1)
far.plot(x[burn:], z[burn:], color="#5a3a1c", lw=2)
far.set(xlabel="east, km", ylabel="altitude, km", ylim=(-1.0, 42.0), title="flight path")
far.scatter([0], [0], marker="s", s=14, color=EST)
path, = far.plot([], [], color=FG, lw=1.4)
dot, = far.plot([], [], "o", color=TRUE, ms=5)

near.set(title="vehicle and deck, to scale", xlabel="east, m", aspect="equal")
hull, = near.fill([0], [0], color="#d8dde6", zorder=3)
flame, = near.fill([0], [0], color="#ffb454", alpha=0.9, zorder=2)
legs, = near.plot([], [], color="#aab2c0", lw=1.5, zorder=3)
water = [near.fill([0], [0], color="#12324a", zorder=1)[0]]
deck, = near.fill([0], [0], color="#8a94a6", zorder=2)
near.yaxis.set_major_locator(plt.MultipleLocator(50))
near.xaxis.set_major_locator(plt.MultipleLocator(50))
near.ticklabel_format(useOffset=False)
near.grid(axis="y", color="#1c2536", lw=0.8)

truth, mean, std = R["truth"][:n], R["mean"][:n], R["std"][:n]
SERIES = [("propellant left, t", truth[:, 0], mean[:, 0], std[:, 0], R["book"][:n], "gauge in the flight computer"), ("axial force, multiplier", np.exp(truth[:, 1]), np.exp(mean[:, 1]), np.exp(mean[:, 1]) * std[:, 1], np.ones(n), "table of the twin"),
          ("wind east, m/s", truth[:, 4], mean[:, 4], std[:, 4], R["sounding"][:n, 0], "balloon before the flight"), ("oxygen slosh, m", truth[:, 6], mean[:, 6], std[:, 6], np.zeros(n), "")]
moving = []
for r, (label, true, est, sd, prior, what) in zip(rows, SERIES):
    r.set(xlim=(0, T[-1]))
    r.text(0.015, 0.95, label, transform=r.transAxes, va="top")
    lo, hi = np.percentile(np.r_[true, est, prior], [0.3, 99.7])
    r.set_ylim(lo - 0.12 * (hi - lo) - 1e-3, hi + 0.4 * (hi - lo) + 1e-3)
    p, = r.plot([], [], color=PRIOR, lw=1.0, ls="--")
    e, = r.plot([], [], color=EST, lw=1.2)
    q, = r.plot([], [], color=TRUE, lw=1.3)
    if what:
        r.text(0.985, 0.95, "dashed: " + what, transform=r.transAxes, ha="right", va="top", color="#9aa3b2", fontsize=7.5)
    moving.append(((q, true), (e, est), (p, prior)))
    if r is not rows[-1]:
        r.tick_params(labelbottom=False)
rows[-1].set_xlabel("time, s")
for q, (text, color) in enumerate((("not measured:", "#c8c8c8"), ("true value", TRUE), ("reconstruction", EST))):
    rows[0].text((0.0, 0.4, 0.68)[q], 1.06, text, transform=rows[0].transAxes, color=color, fontsize=9)
head = fig.suptitle("", fontsize=11, y=0.965)
xs = np.linspace(-200.0, 200.0, 81)


def shape(foot, axis, points):
    """Points (across, along) of the vehicle's plane, in the picture's plane."""
    d = np.array([axis[0], axis[2]]) / np.hypot(axis[0], axis[2])
    e = np.array([d[1], -d[0]])
    return np.array([[foot[0], foot[2]] + u * e + v * d for u, v in points])


def draw(i, hold=False):
    """Frame of decision `i`."""
    foot, axis, th, leg = R["foot"][i], R["axis"][i], float(R["thrust"][i]), float(R["legs"][i])
    r, L = veh.diameter / 2, veh.length
    hull.set_xy(shape(foot, axis, [(-r, 0), (-r, L - 3), (0, L), (r, L - 3), (r, 0)]))
    f = 34.0 * th * (1 + 0.08 * np.sin(2.4 * i))
    flame.set_xy(shape(foot, axis, [(-0.8 * r, 0), (0, -f), (0.8 * r, 0)] if th > 0.05 else [(0, 0)] * 3))
    if leg > 0.02:
        g = np.pi / 2 * (1 - leg) + leg * np.arctan2(veh.s_foot - 1.5, veh.leg_radius - r)
        reach = np.hypot(veh.leg_radius - r, veh.s_foot - 1.5)
        tip = (r + reach * np.cos(g), 1.5 + reach * np.sin(g))
        p = shape(foot, axis, [(-tip[0], tip[1]), (-r, 1.5), (r, 1.5), tip])
        legs.set_data(p[:, 0], p[:, 1])
    else:
        legs.set_data([], [])
    c = foot[2] + 0.35 * L
    if R["height"][i] < 160.0:
        c = max(c, 45.0) if R["height"][i] > 60.0 else 45.0
    cx = foot[0] if abs(foot[0]) > 60 else foot[0] * 0.5
    near.set_xlim(cx - 62, cx + 62)
    near.set_ylim(c - 88, c + 88)
    water[0].set_xy(np.c_[np.r_[xs + cx, xs[::-1] + cx], np.r_[R["sea"][i], np.full(81, -400.0)]])
    d0, d1 = R["deck"][i]
    w = plat.length / 2
    deck.set_xy([(-w, d0), (w, d1), (w - 5, d1 - 8), (-w + 5, d0 - 8)])
    path.set_data(x[:i + 1], z[:i + 1])
    dot.set_data([x[i]], [z[i]])
    for lines in moving:
        for line, v in lines:
            line.set_data(T[:i + 1], v[:i + 1])
    v = np.linalg.norm(R["vel"][i])
    what = ("landed" if bool(ok[-1]) else "lost") if hold else "engine on" if th > 0.05 else "engine off"
    head.set_text(f"rocket-landing-v1, {a.policy}: {T[i]:.0f} s, height {max(float(R['height'][i]), 0):,.0f} m, speed {v:.0f} m/s, {what}")
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])


frames = [*range(0, max(burn - 30, 0), 12), *range(max(burn - 30, 0), n - 1, 2), n - 1]
film = [draw(i, i == n - 1) for i in frames]
if a.still:
    draw((burn + n) // 2).save(a.still)
some = film[::max(1, len(film) // 12)]                      # one palette for the whole film, from frames of every phase
sheet = Image.new("RGB", (film[0].width, film[0].height * len(some)))
for i, f in enumerate(some):
    sheet.paste(f, (0, i * f.height))
colours = sheet.quantize(128, method=Image.Quantize.MAXCOVERAGE)
film = [f.quantize(palette=colours, dither=Image.Dither.NONE) for f in film]
film[0].save(a.out, save_all=True, append_images=film[1:], duration=[80] * (len(film) - 1) + [2500], loop=0, optimize=True)

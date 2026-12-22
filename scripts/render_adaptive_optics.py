# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Replay of one episode of adaptive-optics-v1 as a GIF: the mirror is held flat first, then the baseline `rule` closes the loop.

    python scripts/render_adaptive_optics.py --out docs/media/adaptive_optics.gif      # needs matplotlib and pillow

Every panel is computed from the simulated wavefront of the plant; nothing is drawn by hand. Tip and tilt are removed, as in the
score, because another mirror corrects them. The policy sees the lenslet slopes only.
"""
import argparse

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from physical_gym import core  # noqa: E402
from physical_gym.envs.adaptive_optics import optsim as O  # noqa: E402
from physical_gym.envs.adaptive_optics.env import FS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="adaptive_optics.gif")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--open", type=int, default=80, help="frames with a flat mirror")
ap.add_argument("--closed", type=int, default=220, help="frames under the rule")
ap.add_argument("--every", type=int, default=3, help="show every n-th frame")
a = ap.parse_args()

env = core.make("adaptive-optics-v1")
params, rule = env.default_params(), env.baselines()["rule"]
sel = np.flatnonzero(O.PUPIL.ravel() > 0)
basis = jnp.asarray(O.detilt_basis(), jnp.float32)
basis = basis / jnp.linalg.norm(basis, axis=0)


def flat(w):
    """Remove piston, tip and tilt over the pupil."""
    v = w.ravel()[sel]
    return jnp.zeros(w.size, jnp.float32).at[jnp.asarray(sel)].set(v - basis @ (v @ basis)).reshape(w.shape)


def step(c, x):
    """One frame of the recorded episode."""
    s, obs, carry, prev = c
    key, on = x
    act, carry = rule.apply(None, carry, obs[None], jnp.zeros(1, bool), key)
    s, obs, _, _, info = env.step(s, act[0] * on, key, params)
    acting = (1 - s.instance.latency) * s.cmd + s.instance.latency * prev
    air, mirror = env._plant_turbulence(s.instance, s.t / FS), env._mirror_um(s.instance, acting)
    left = flat(air + mirror)
    image = O.psf(left * 1e-6)[256 - 40:256 + 40, 256 - 40:256 + 40]
    return (s, obs, carry, s.cmd), (flat(air), flat(mirror), left, image, info["metrics"]["strehl"], info["metrics"]["wfe_nm"])


k0, k1 = jax.random.split(jax.random.PRNGKey(a.seed))
s0, o0 = env.reset(k0, params)
n = a.open + a.closed
on = (jnp.arange(n) >= a.open).astype(jnp.float32)
_, out = jax.jit(lambda: jax.lax.scan(step, (s0, o0, rule.init_carry(1), s0.cmd), (jax.random.split(k1, n), on)))()
air, mirror, left, image, strehl, wfe = map(np.asarray, out)
t = np.arange(1, n + 1) / FS * 1e3
before, after = slice(0, a.open), slice(a.open + 20, n)
print(f"Strehl ratio {strehl[before].mean():.3f} with a flat mirror, {strehl[after].mean():.3f} under the rule; "
      f"residual {wfe[before].mean():.0f} nm and {wfe[after].mean():.0f} nm")

plt.rcParams.update({"font.size": 9, "text.color": "#e8e8e8", "axes.labelcolor": "#c8c8c8", "xtick.color": "#c8c8c8", "ytick.color": "#c8c8c8"})
fig = plt.figure(figsize=(8.8, 3.9), facecolor="#0b0e14")
grid = fig.add_gridspec(2, 4, height_ratios=[2.6, 1], left=0.07, right=0.985, top=0.86, bottom=0.13, wspace=0.08, hspace=0.32)
lim = float(np.abs(air).max()) * 0.9
mask = np.where(O.PUPIL > 0, 1.0, np.nan)
ims = []
for j, (x, title) in enumerate(((air, "wave that arrives"), (mirror, "wave added by the mirror"), (left, "what is left"), (image, "image of the star"))):
    ax = fig.add_subplot(grid[0, j], facecolor="#0b0e14")
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()
    ims.append(ax.imshow(np.sqrt(x[0]), cmap="inferno", vmin=0, vmax=1, origin="lower") if j == 3 else
               ax.imshow(x[0] * mask, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower"))
ax = fig.add_subplot(grid[1, :], facecolor="#0b0e14")
ax.set(xlim=(0, t[-1]), ylim=(0, 1), xlabel="time, ms", ylabel="Strehl ratio")
ax.axvline(t[a.open], color="#7a8190", lw=1, ls="--")
ax.text(t[a.open] + 6, 0.06, "loop closed", color="#c8c8c8")
line, = ax.plot([], [], color="#ffb454", lw=1.6)
for sp in ax.spines.values():
    sp.set_color("#3a4150")
head = fig.suptitle("", fontsize=11, y=0.975)


def draw(i):
    """Frame `i` of the film."""
    for im, x in zip(ims, (air, mirror, left)):
        im.set_data(x[i] * mask)
    ims[3].set_data(np.sqrt(image[i]))
    line.set_data(t[:i + 1], strehl[:i + 1])
    head.set_text(f"adaptive-optics-v1, {'baseline rule' if i >= a.open else 'mirror held flat'}: residual wave {wfe[i]:.0f} nm rms, Strehl ratio {strehl[i]:.2f}")
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])


fig.set_dpi(80)
film = [draw(i) for i in range(0, n, a.every)]
some = film[::max(1, len(film) // 12)]                      # one palette for the whole film, from frames of every phase
sheet = Image.new("RGB", (film[0].width, film[0].height * len(some)))
for i, f in enumerate(some):
    sheet.paste(f, (0, i * f.height))
colours = sheet.quantize(224, method=Image.Quantize.MAXCOVERAGE)
film = [f.quantize(palette=colours, dither=Image.Dither.NONE) for f in film]
film[0].save(a.out, save_all=True, append_images=film[1:], duration=70, loop=0, optimize=True)

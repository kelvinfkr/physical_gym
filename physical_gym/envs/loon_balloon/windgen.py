# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Synthetic stratospheric winds for training: random fields whose spectra were estimated from public data.

Every random field is a bank of N plane waves in (x km, y km, ln p, t h).  Drawing the wave vectors from the spectral density of a Matern
or Gaussian covariance (random spectral features, Rahimi & Recht 2007) gives a field with that covariance and a closed form at any point,
so an episode needs a few kilobytes instead of a gridded reanalysis box.

    truth(point)     what the balloon feels
    forecast(point)  what the forecast centre publishes (ensemble mean)

The two never coincide.  Plant: truth = large-scale wind (ERA5 statistics) + unresolved wind (statistics of real balloon winds minus ERA5),
forecast = large-scale wind + forecast error (statistics of GEFS minus ERA5).  Twin: forecast = field with GEFS statistics,
truth = forecast + error drawn from the covariance of the assimilation twin.  With a Sample of real boxes (load_sample) the large-scale wind is
ERA5 itself and the forecast the GEFS mean of the same day; the unresolved wind and the twin's error stay random.
Numbers: data/wind_climate.json and data/frozen.json."""

import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...core import fast

from .grid import KM, features, multilinear

DATA = Path(__file__).parent / "data"
CLIMATE = json.loads((DATA / "wind_climate.json").read_text())
FROZEN = json.loads((DATA / "frozen.json").read_text())
LNP = np.array(CLIMATE["lnp"], np.float32)  # 20 levels, 53-148 hPa
LNP4 = np.array(CLIMATE["lnp4"], np.float32)  # 4 forecast levels
NOISE = {k: np.array(FROZEN["residual"][k], np.float32) for k in ("sig", "L")}
THETA = {k: np.array(v, np.float32) for k, v in FROZEN["theta"].items()}
SPREAD = np.array(CLIMATE["spread"], np.float32)  # [2, 4] m/s, mean spread of the GEFS ensemble
N_BIG, N_FINE = 96, 192  # waves per field


class Bank(NamedTuple):
    """A random field as a sum of plane waves."""

    w: jnp.ndarray  # [n, 4]      wave vectors
    a: jnp.ndarray  # [n, 2, 2]   amplitude of (u, v) x (cos, sin)
    adv: jnp.ndarray  # [n]         share of the background wind that carries the wave along


class WindBox(NamedTuple):
    """Wind on a grid around the balloon, in place of a `Field` in the states of a plan."""

    wind: jax.Array  # [2, lead, level, y, x] m/s
    centre: jax.Array  # [2] km
    now: jax.Array  # h, time of lead 0


class Field(NamedTuple):
    """Winds of one flight: large scale, forecast error and unresolved scales."""

    prof: jnp.ndarray  # [2, 20]  episode-mean profile
    err_prof: jnp.ndarray  # [2, 20]  forecast bias of this episode
    big: Bank
    err: Bank
    fine: Bank
    case: jnp.ndarray  # box of the real-wind sample (unused with synthetic winds)


class Sample(NamedTuple):
    """Real winds of a few station boxes, 2 deg, +-12 deg.  Time and box share an axis."""

    era: jnp.ndarray  # [2, box * 19 (3 h), 20 levels, 13 (north to south), 13]
    gefs: jnp.ndarray  # [2, box * 2 cycles * 9 (6 h), 4 levels, 13, 13]
    tprof: jnp.ndarray  # [box, 4]
    lat: jnp.ndarray
    lon: jnp.ndarray
    day: jnp.ndarray


def load_sample():
    """The eight real boxes. Temperatures are those of the forecast issued on the launch day."""
    z = np.load(DATA / "real_winds.npz")
    temperature = np.load(DATA / "real_temperature.npz")["by_cycle"][:, 0]
    j = lambda a, n: jnp.asarray(np.moveaxis(a * z["unit"], n, 0).reshape((2, -1) + a.shape[-3:]), jnp.float32)
    return Sample(
        j(z["era"], 1),
        j(z["gefs"], 2),
        jnp.asarray(temperature, jnp.float32),
        *(jnp.asarray(z[k], jnp.float32) for k in ("lat", "lon", "day")),
    )


def _rows(d, case, x):
    lat0 = d.lat[case]
    return 6.0 - x[1] / KM / 2.0, 6.0 + x[0] / (KM * jnp.cos(jnp.radians(lat0))) / 2.0


def reanalysis(d, case, x):
    """ERA5 wind at x = (km, km, ln p, h); held constant beyond +-12 deg and 54 h."""
    return multilinear(
        d.era, (19.0 * case + jnp.clip(x[3] / 3.0, 0.0, 17.999), fast.interp(x[2], LNP, jnp.arange(20.0)), *_rows(d, case, x))
    )


def cycle_mean(d, case, x, now):
    """GEFS ensemble mean of the newest cycle available at `now`; past hours use the cycle that was current then.  A cycle ends after 48 h."""
    c = (jnp.minimum(x[3], now) >= 30.0).astype(jnp.float32)
    return multilinear(
        d.gefs,
        (
            18.0 * case + 9.0 * c + jnp.clip((x[3] - 24.0 * c) / 6.0, 0.0, 7.999),
            fast.interp(x[2], LNP4, jnp.arange(4.0)),
            *_rows(d, case, x),
        ),
    )


def _bank(key, comps):
    """comps: (kind, n, sigma [2], length [4], wave-vector offset [4], advection)."""
    groups = {}  # components of the same kind and size are drawn together: the same numbers, a fraction of the program to compile
    for j, (kind, n, *_) in enumerate(comps):
        groups.setdefault((kind, n), []).append(j)

    def one(kj, kind, n):
        w, ph = features(kj, kind, n)
        return w, jnp.stack([ph, 2 * jnp.pi * jax.random.uniform(jax.random.fold_in(kj, 9), (n,))], -1)

    drawn = {}
    for (kind, n), js in groups.items():
        w, ph = jax.vmap(lambda j: one(jax.random.fold_in(key, j), kind, n))(jnp.array(js))
        drawn.update({j: (w[i], ph[i]) for i, j in enumerate(js)})
    N = [c[1] for c in comps]
    w, ph = (jnp.concatenate([drawn[j][i] for j in range(len(comps))]) for i in range(2))
    per = lambda i: jnp.asarray(np.repeat(np.stack([np.asarray(c[i], np.float32) for c in comps]), N, 0))
    amp = per(2) * jnp.sqrt(2.0 / jnp.asarray(np.repeat(N, N), jnp.float32))[:, None]
    return Bank(w / per(3) + per(4), (amp[:, :, None] * jnp.stack([jnp.cos(ph), -jnp.sin(ph)], -1)).astype(jnp.float32), per(5))


def _eval(b, x, ub=None):
    """Wave sum at x = (x km, y km, ln p, h); ub: background wind [m/s] that carries the pattern."""
    ph = b.w @ x
    if ub is not None:
        ph = ph - 3.6 * x[3] * b.adv * (b.w[:, :2] @ ub)
    return jnp.cos(ph) @ b.a[:, :, 0] + jnp.sin(ph) @ b.a[:, :, 1]


def _profile(key, c):
    m = jnp.asarray(c["modes"], jnp.float32)
    return jnp.asarray(c["mean"], jnp.float32) + jnp.einsum("q,qcz->cz", jax.random.normal(key, (m.shape[0],)), m)


def _matern(c, n):
    return [(0, n // 3, np.array(c["sig"][j]), np.array(c["L"][j]), np.zeros(4), 0.0) for j in range(3)]


def twin_error_components(n=N_FINE):
    """The static part of the covariance of the assimilation twin (analysis.py): three scales, four wave packets, and the
    localised ensemble term with the mean spread of the ensemble."""
    t = THETA
    q = n // 4
    out = [
        (0 if j == 0 else 1, q, np.exp(t["sig"][j]), np.exp([t[k][j] for k in ("lx", "ly", "lz", "lt")]), np.zeros(4), float(t["adv"][j]))
        for j in range(3)
    ]
    out += [
        (2, n // 32, np.exp(t["wsig"][j]), np.exp(t["wl"][j]), t["wk"][j] / np.array([1000.0, 1000.0, 1.0, 24.0]), 0.0) for j in range(4)
    ]
    return out + [
        (
            2,
            n - 3 * q - 4 * (n // 32),
            np.exp(t["beta"]) * SPREAD.mean(1),
            np.exp([t["loc_h"], t["loc_h"], t["loc_z"], t["loc_t"]]),
            np.zeros(4),
            0.0,
        )
    ]


def draw(key, role):
    """A new pair of truth and forecast for one episode."""
    return Field(*_draw(key, role), jnp.zeros((), jnp.int32))


def _draw(key, role):
    k = jax.random.split(key, 5)
    c = CLIMATE
    if role == "plant":
        return (
            _profile(k[0], c["era"]),
            _profile(k[1], c["err"]),
            _bank(k[2], _matern(c["era"], N_BIG)),
            _bank(k[3], _matern(c["err"], N_BIG)),
            _bank(k[4], [(1, N_FINE // 3, NOISE["sig"][j], NOISE["L"][j], np.zeros(4), 0.0) for j in range(3)]),
        )
    return (
        _profile(k[0], c["gefs"]),
        jnp.zeros((2, len(LNP)), jnp.float32),
        _bank(k[2], _matern(c["gefs"], N_BIG)),
        jax.tree.map(jnp.zeros_like, _bank(k[3], _matern(c["err"], N_BIG))),
        _bank(k[4], twin_error_components()),
    )


def _at(table, lnp):
    return jax.vmap(lambda f: fast.interp(lnp, LNP, f))(jnp.asarray(table, jnp.float32))


def large_scale(f, x, lon0, role):
    """Profile + waves + diurnal tide (harmonic in local solar time)."""
    c = CLIMATE["era" if role == "plant" else "gefs"]
    lst = 2 * jnp.pi * ((x[3] + lon0 / 15.0) / 24.0 + x[0] / 40075.0)
    t = jnp.asarray(c["tide"], jnp.float32)
    return _at(f.prof, x[2]) + _at(c["scale"], x[2]) * _eval(f.big, x) + _at(t[0], x[2]) * jnp.cos(lst) + _at(t[1], x[2]) * jnp.sin(lst)


def forecast(f, x, lon0, role, real=None, now=0.0):
    """Published forecast at x = (x km, y km, ln p, h) as known at hour `now`."""
    if real is not None:
        return cycle_mean(real, f.case, x, now)
    w = large_scale(f, x, lon0, role)
    return w if role == "twin" else w + _at(f.err_prof, x[2]) + _at(CLIMATE["err"]["scale"], x[2]) * _eval(f.err, x)


def truth(f, x, lon0, role, real=None):
    """Wind that the balloon feels at x = (x km, y km, ln p, h)."""
    big = (
        large_scale(f, x, lon0, role)
        if real is None
        else reanalysis(real, f.case, x)
        if role == "plant"
        else cycle_mean(real, f.case, x, x[3])
    )
    return big + _eval(f.fine, x, _at(f.prof, x[2]) if role == "twin" else None)


def _eval_column(b, x, y, lnp, h):
    """``_eval`` on the grid h x lnp above one place, with the derivatives along x and y: [value, d/dx, d/dy; h; lnp; component].
    The phase is a sum of a part that depends on time and one that depends on height, so cos and sin are needed
    n * (len(h) + len(lnp)) times instead of 3 n * len(h) * len(lnp) times and the rest is one matrix product."""
    wx, wy, wz, wt = b.w.T
    a, c = b.a[:, :, 0], b.a[:, :, 1]
    zero = (a, c)
    one = lambda w: (w[:, None] * c, -w[:, None] * a)
    a, c = (jnp.stack(v) for v in zip(zero, one(wx), one(wy)))  # [3, n, 2] amplitudes of cos and sin
    A = wx * x + wy * y + wt * h[:, None]
    Z = wz * lnp[:, None]
    ca, sa = jnp.cos(A)[None, ..., None], jnp.sin(A)[None, ..., None]  # [h, n], [z, n]
    p = a[:, None] * ca + c[:, None] * sa
    q = c[:, None] * ca - a[:, None] * sa  # [3, h, n, 2]
    return jnp.einsum("dhnc,zn->dhzc", p, jnp.cos(Z)) + jnp.einsum("dhnc,zn->dhzc", q, jnp.sin(Z))


def forecast_column(f, x, y, lnp, h, lon0, role):
    """``forecast`` on the grid h x lnp above (x, y) km and its derivatives per km: three arrays [h, lnp, component]."""
    c = CLIMATE["era" if role == "plant" else "gefs"]
    at = jax.vmap(_at, (None, 0))
    t = jnp.asarray(c["tide"], jnp.float32)
    k = 2 * jnp.pi / 40075.0
    lst = (2 * jnp.pi * (h + lon0 / 15.0) / 24.0 + k * x)[:, None, None]
    t0, t1 = at(t[0], lnp), at(t[1], lnp)
    w = at(c["scale"], lnp) * _eval_column(f.big, x, y, lnp, h)
    v = w[0] + at(f.prof, lnp) + t0 * jnp.cos(lst) + t1 * jnp.sin(lst)
    gx = w[1] + k * (t1 * jnp.cos(lst) - t0 * jnp.sin(lst))
    gy = w[2]
    if role != "twin":
        w = at(CLIMATE["err"]["scale"], lnp) * _eval_column(f.err, x, y, lnp, h)
        v, gx, gy = v + w[0] + at(f.err_prof, lnp), gx + w[1], gy + w[2]
    return v, gx, gy

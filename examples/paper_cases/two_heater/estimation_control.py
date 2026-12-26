"""Offline two-sensor estimation and a separate model-only control study.
Run python3 run.py and then python3 estimation_control.py. Uses no hardware.
Temperatures in the equations are kelvin; CSV temperatures are degrees Celsius.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run import BASE, advance, load, write_obj

LAST = 60  # initialize from row 0, then make 60 predictions before correction
P0 = np.diag(np.square([1., 1., .1, .1]))
Q = np.diag(np.square([.05, .05, .02, .02]))  # per second
R = np.eye(2) * .1**2
H = np.eye(4)[2:]
EPS = 1e-4
PI = np.array([4., .05, 0.])
TIME = np.arange(0, 601, 3)
BAND = .2
SEED = 20261226
MU = np.array([8., .1, 20.])
STD = np.array([5., .07, 15.])
UPPER = np.array([25., .4, 80.])
STD_MIN = np.array([.2, .002, .5])


def table(path, header, rows):
    with path.open('w', newline='') as fp:
        w = csv.writer(fp, lineterminator='\n')
        w.writerow(header.split(','))
        w.writerows(rows)


def score(pred, obs):
    v = np.square(np.asarray(pred) - obs)
    return dict(n=len(v), by_sensor_C=np.sqrt(v.mean(axis=0)).tolist(),
                pooled_C=float(np.sqrt(v.mean())))


def estimate(record, p, folder):
    pre = record[:LAST+1]
    t, u, y = pre[:, 0], pre[:, 1:3], pre[:, 3:]
    ambient = float(y[0].mean()) + 273.15
    x = np.array([ambient, ambient, *(y[0] + 273.15)])
    P = P0.copy()
    free = x.copy()
    rows = [[t[0], *y[0], *y[0], None, None, *(x - 273.15)]]
    for k, dt in enumerate(np.diff(t), 1):
        def step(z):
            return np.asarray(advance(z, u[k-1], ambient, p, dt))

        free = step(free)
        prior = step(x)
        # Linearize the discrete RK4 map around the previous posterior.
        F = np.column_stack([(step(x+d) - step(x-d))/(2*EPS) for d in EPS*np.eye(4)])
        M = F @ P @ F.T + Q*dt
        K = np.linalg.solve(H @ M @ H.T + R, H @ M).T
        yhat = H @ prior - 273.15
        x = prior + K @ (y[k] - yhat)
        A = np.eye(4) - K @ H
        P = A @ M @ A.T + K @ R @ K.T
        rows.append([t[k], *y[k], *(free[2:] - 273.15), *yhat, *(x - 273.15)])
    table(folder/'ekf.csv', 't_s,y1_C,y2_C,open1_C,open2_C,prior1_C,prior2_C,H1_C,H2_C,S1_C,S2_C', rows)
    pred = np.array(rows[1:])
    result = dict(initial_ambient_C=ambient-273.15, cut_s=float(t[-1]),
                  posterior_C=(x-273.15).tolist(), posterior_std_K=np.sqrt(P.diagonal()).tolist(),
                  P0_K2=P0.diagonal().tolist(), Q_K2_per_s=Q.diagonal().tolist(),
                  R_K2=R.diagonal().tolist(), difference_step_K=EPS,
                  prior=score(pred[:, 5:7], y[1:]), open_loop=score(pred[:, 3:5], y[1:]),
                  persistence=score(y[:-1], y[1:]))
    # A separate out-of-window continuation conditional on the logged commands.
    # Neither trajectory uses any later temperatures. Preserve x for control.
    tail = record[LAST:]
    frozen = x.copy()
    forecasts = []
    for dt, cmd in zip(np.diff(tail[:, 0]), tail[:-1, 1:3]):
        free = np.asarray(advance(free, cmd, ambient, p, dt))
        frozen = np.asarray(advance(frozen, cmd, ambient, p, dt))
        forecasts.append([*(free[2:]-273.15), *(frozen[2:]-273.15)])
    forecasts = np.array(forecasts)
    table(folder/'continuation.csv', 't_s,y1_C,y2_C,open1_C,open2_C,restart1_C,restart2_C',
          np.column_stack((tail[1:, 0], tail[1:, 3:], forecasts)))
    result['continuation'] = dict(end_s=float(tail[-1, 0]),
                                  open_loop=score(forecasts[:, :2], tail[1:, 3:]),
                                  restart=score(forecasts[:, 2:], tail[1:, 3:]))
    return x, result


def simulate(x0, p, gains):
    """Scalar RK4 identical to feedback.py; new initial condition and optional D.
    u[k] is held on [t[k],t[k+1]). No command is applied at the final sample.
    """
    kp, ki, kd = gains
    x = tuple(x0.tolist())
    prev, integral = x[2], 0.
    rows = []
    for t in TIME:
        ambient = 23. if t < 300 else 18.
        e = 316.15 - x[2]
        raw = 36.5 + kp*e + ki*integral - kd*(x[2]-prev)/3.
        q = np.floor(2*max(0., min(100., raw)))/2
        rows.append([t, ambient, x[2]-273.15, x[3]-273.15, q])
        prev = x[2]
        integral += 3*e
        if t < 600:
            x = advance(x, (q, 0.), ambient+273.15, p, 3.)
    return np.asarray(rows)


def tune(x, p, folder):
    """Eight rounds of 64 candidates. Rank by nominal 200-sample MAE only."""
    rng = np.random.default_rng(SEED)
    mu, std = MU.copy(), STD.copy()
    trials = []
    for r in range(8):
        gains = np.clip(rng.normal(mu, std, (64, 3)), 0., UPPER)
        scores = [np.mean(np.abs(simulate(x, p, g)[1:, 2]-43.)) for g in gains]
        trials.extend([[r+1, i+1, *g, scores[i]] for i, g in enumerate(gains)])
        elite = gains[np.argsort(scores, kind='stable')[:8]]
        mu, std = elite.mean(axis=0), np.maximum(elite.std(axis=0), STD_MIN)
    table(folder/'pid_trials.csv', 'round,draw,kp,ki,kd,mae_C', trials)
    best = min(trials, key=lambda row: row[-1])
    return np.array(best[2:5]), dict(seed=SEED, initial_mean=MU.tolist(), initial_std=STD.tolist(),
                                   upper=UPPER.tolist(), std_floor=STD_MIN.tolist(),
                                   rounds=8, draws=64, elite=8, best_round=best[0],
                                   best_draw=best[1], best_mae_C=best[-1])


def settling(errors):
    """Time to enter and stay within the inclusive band up to the segment end.
    Require at least 30 s of observed residence. None denotes right-censoring.
    """
    outside = np.flatnonzero(errors > BAND)
    start = int(outside[-1]+1) if len(outside) else 0
    return 3*start if start+10 < len(errors) else None


def metrics(z):
    abs_e = np.abs(z[:, 2]-43.)
    u = z[:-1, 4]
    return dict(mae_C=float(abs_e[1:].mean()), settle_s=settling(abs_e[:101]),
                recover_s=settling(abs_e[100:]), peak_post_C=float(abs_e[100:].max()),
                u_min_pct=float(u.min()), u_max_pct=float(u.max()),
                u_variation_pp=float(np.abs(np.diff(u)).sum()),
                at_rail_steps=int(np.sum((u == 0.) | (u == 100.))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=BASE/'run-output')
    folder = parser.parse_args().directory
    model = json.loads((folder/'model.json').read_text())
    p = model['locked_parameters']
    assert len(p) == 4 and model['candidates'][model['selected']]['edges'] == [['Q1', 'Q2']]
    x, estimation = estimate(load('hold'), p, folder)
    pid, search = tune(x, p, folder)
    rows, results = [], {}
    for scale in (1., .9, 1.1):
        # Perturb the simulated plant only, after selection, with no re-tuning.
        plant = [p[0]*scale, *p[1:]]
        results[str(scale)] = {}
        for name, gains in [('PI', PI), ('PID', pid)]:
            z = simulate(x, plant, gains)
            results[str(scale)][name] = metrics(z)
            rows.extend([[scale, name, int(t), ta, s1, s2, q if t < 600 else None]
                         for t, ta, s1, s2, q in z])
    assert results['1.0']['PID']['mae_C'] == search['best_mae_C']
    table(folder/'control.csv', 'g1_scale,controller,t_s,ambient_C,S1_C,S2_C,u1_pct', rows)
    data = dict(estimation=estimation, locked_parameters=p, search=search,
                gains=dict(PI=PI.tolist(), PID=pid.tolist()), control=results)
    write_obj(folder/'estimation_control.json', data)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

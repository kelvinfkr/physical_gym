"""One intermediate measurement in a 60-second, two-command heating task.

Run beside power_laws.py. This is a deterministic simulation on three candidate
power laws. No physical device, real-time scheduler or hardware interface is used.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from power_laws import BASE, advance, names, scaled
from run import dynamics

HORIZON, SWITCH, PROBE, Q1 = 60, 20, 80, 5
TARGET, TOL, K = 40.0, 0.2, 273.15
GRID = np.arange(101)
HERE = Path(__file__).resolve().parent


def read_inputs(folder):
    meta = json.loads((folder / 'power_laws.json').read_text(encoding='utf-8'))
    assert tuple(meta['order']) == tuple(names) == ('linear', 'quadratic', 'phase')
    assert meta['simulated_60s_q1_pct'] == Q1
    p = meta['fit_parameters']
    x0 = np.asarray(meta['common_state_C']) + K
    # Mean initial sensor temperature used by power_laws.states for this record.
    # The full 101-command check below also verifies this archived boundary value.
    ambient = 20.38 + K
    grid = np.loadtxt(folder / 'power_commands.csv', delimiter=',', skiprows=1)
    assert grid.shape == (101, 4) and np.array_equal(grid[:, 0], GRID)
    assert len(p) == 4 and x0.shape == (4,)
    return x0, ambient, p, grid[:, 1:].T


def batch_step(x, ambient, params, second=False):
    """Vectorised one-second RK4 using run.dynamics and integer commands.

    Dimensions are state, candidate, first command, [second command].
    The commands already lie on run.advance's quantisation grid.
    """
    gains = params[:, :, None, :] if second else params

    def f(state):
        return np.asarray(dynamics(state, (Q1, GRID), ambient, gains))

    a = f(x)
    b = f(x + 0.5 * a)
    c = f(x + 0.5 * b)
    d = f(x + c)
    return x + (a + 2*b + 2*c + d) / 6


def select(measured_T2, candidate_T2, final_predictions):
    """Choose from one scalar reading and precomputed model predictions only.

    No simulator identity or internal state is an argument. In a tie between
    model predictions, minimise the maximum error across all tied candidates.
    """
    distance = np.abs(candidate_T2 - measured_T2)
    mask = distance == distance.min()
    errors = np.abs(final_predictions[mask] - TARGET).max(axis=0)
    return int(errors.argmin())


def worst_with_measurement_noise(observed, ends, bound):
    """Exact worst error for this nearest-reading policy on disjoint branches.

    An interval can touch either neighbouring branch or their decision boundary.
    At a tie the policy minimises the largest error for the tied pair. Evaluate
    these cases explicitly to avoid sampling the noise interval.
    """
    order = np.argsort(observed)
    levels = observed[order]
    assert np.all(np.diff(levels) > 0)
    boundaries = (levels[:-1] + levels[1:]) / 2
    edges = np.r_[-np.inf, boundaries, np.inf]
    worst = 0.
    for j, z in enumerate(observed):
        a, b = z - bound, z + bound
        for i, m in enumerate(order):
            if a < edges[i+1] and b > edges[i]:
                u = select(observed[m], observed, ends)
                worst = max(worst, abs(ends[j, u] - TARGET))
        for i, cutoff in enumerate(boundaries):
            if a <= cutoff <= b:
                paired = ends[order[i:i+2]]
                u = np.abs(paired - TARGET).max(axis=0).argmin()
                worst = max(worst, abs(ends[j, u] - TARGET))
    return float(worst)


def enumerate_pairs(x0, ambient, p, constant):
    """Compute 59 x 101 x 101 plans, sharing each plan across three models."""
    params = np.array([[scaled(p, int(u), j) for u in GRID]
                       for j in range(len(names))]).transpose(2, 0, 1)
    x = np.broadcast_to(x0[:, None, None], params.shape)
    rows = []
    for t in range(1, HORIZON):
        x = batch_step(x, ambient, params)
        y = x[:, :, :, None]
        for _ in range(HORIZON - t):
            y = batch_step(y, ambient, params, second=True)
        final = y[3] - K
        np.testing.assert_allclose(np.diagonal(final, axis1=1, axis2=2),
                                   constant, atol=1e-8, rtol=0)
        worst = np.abs(final - TARGET).max(axis=0)
        first, last = map(int, np.unravel_index(worst.argmin(), worst.shape))
        observed, ends = x[3, :, PROBE] - K, final[:, PROBE, :]
        second = [select(float(z), observed, ends) for z in observed]
        achieved = ends[np.arange(len(names)), second]
        bound = float(np.min(np.diff(np.sort(observed))) / 2)
        row = dict(switch_s=t, open_first_pct=first, open_second_pct=last,
                   open_worst_error_C=float(worst.min()),
                   open_feasible_pairs=int((worst <= TOL).sum()),
                   probe_pct=PROBE, fixed_second_pct=int(worst[PROBE].argmin()),
                   fixed_worst_error_C=float(worst[PROBE].min()),
                   separation_radius_C=bound,
                   noise_0p1_worst_error_C=worst_with_measurement_noise(observed, ends, 0.1),
                   feedback_worst_error_C=float(np.abs(achieved - TARGET).max()))
        for j, label in enumerate(names):
            row[label + '_reading_C'] = float(observed[j])
            row[label + '_second_pct'] = second[j]
            row[label + '_final_C'] = float(achieved[j])
        rows.append(row)
        if t == SWITCH:
            policy = observed.copy(), ends.copy()
    return rows, policy


def simulate(x0, ambient, p, plant, first, decision, t_switch):
    """Score one policy with the scalar advance function from power_laws.py."""
    x, u = tuple(x0), first
    commands, readings = [], [float(x[3] - K)]
    for t in range(HORIZON):
        if t == t_switch:
            u = decision(readings[-1])
        commands.append(u)
        x = advance(x, [Q1, u], ambient, scaled(p, u, plant), 1.0)
        readings.append(float(x[3] - K))
    return readings, commands


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=BASE / 'reference',
                        help='Folder containing power_laws.json and power_commands.csv')
    parser.add_argument('--out', type=Path, default=HERE / 'run-output',
                        help='Directory for derived CSV and JSON files')
    args = parser.parse_args()
    if args.out.resolve() in ((BASE/'reference').resolve(), (BASE/'data').resolve()):
        parser.error('Use a separate output directory.')
    args.out.mkdir(parents=True, exist_ok=True)
    x0, ambient, p, constant = read_inputs(args.inputs)
    sweep, policy = enumerate_pairs(x0, ambient, p, constant)
    obs, endpoints = policy
    chosen = sweep[SWITCH - 1]
    global_best = min(sweep, key=lambda r: r['open_worst_error_C'])
    constant_error = np.abs(constant - TARGET).max(axis=0)
    fixed = int(constant_error.argmin())
    conditions = [
        ('constant', SWITCH, fixed, lambda _: fixed, float(constant_error.min())),
        ('same_probe', SWITCH, PROBE, lambda _: chosen['fixed_second_pct'],
         chosen['fixed_worst_error_C']),
        ('open', SWITCH, chosen['open_first_pct'], lambda _: chosen['open_second_pct'],
         chosen['open_worst_error_C']),
        ('open_all_times', global_best['switch_s'], global_best['open_first_pct'],
         lambda _: global_best['open_second_pct'], global_best['open_worst_error_C']),
        ('feedback', SWITCH, PROBE, lambda z: select(z, *policy),
         chosen['feedback_worst_error_C'])]
    traces, scores, report = [], [], {}
    for name, ts, u0, decision, expected in conditions:
        outcomes = []
        for j, label in enumerate(names):
            readings, commands = simulate(x0, ambient, p, j, u0, decision, ts)
            z, u1 = readings[ts], commands[ts]
            if u0 == PROBE and ts == SWITCH:
                np.testing.assert_allclose([z, readings[-1]], [obs[j], endpoints[j, u1]],
                                           atol=1e-9, rtol=0)
            error = abs(readings[-1] - TARGET)
            outcomes.append(error)
            scores.append(dict(policy=name, model=label, switch_s=ts, first_pct=u0,
                               switch_T2_C=z, second_pct=u1, final_T2_C=readings[-1],
                               abs_error_C=error, within_band=int(error <= TOL)))
            for t, T2 in enumerate(readings):
                traces.append(dict(policy=name, model=label, t_s=t, T2_C=T2,
                                   Q2_next_pct=commands[t] if t < HORIZON else '',
                                   observed=int(name == 'feedback' and t == ts)))
        np.testing.assert_allclose(max(outcomes), expected, atol=1e-8, rtol=0)
        report[name] = dict(worst_error_C=max(outcomes),
                            in_band_models=sum(err <= TOL for err in outcomes))

    # Post-hoc robustness check. Only the single reading is perturbed.
    radius = chosen['separation_radius_C']
    noise_rows = []
    for j, label in enumerate(names):
        for e in (-0.15, -0.10, 0., 0.10, 0.15):
            u = select(obs[j] + e, *policy)
            end = float(endpoints[j, u])
            if abs(e) < radius:
                assert u == select(obs[j], *policy)
            noise_rows.append(dict(model=label, noise_C=e, observed_T2_C=float(obs[j]+e),
                                   second_pct=u, final_T2_C=end,
                                   abs_error_C=abs(end-TARGET)))
    good = [r['switch_s'] for r in sweep if r['noise_0p1_worst_error_C'] <= TOL]
    assert good == list(range(18, 23))
    assert sum(r['open_feasible_pairs'] for r in sweep) == 0
    assert report['feedback']['in_band_models'] == len(names)
    result = dict(target_C=TARGET, tolerance_C=TOL, horizon_s=HORIZON,
                  switch_s=SWITCH, first_probe_pct=PROBE, Q1_pct=Q1,
                  open_plan_count=len(sweep)*len(GRID)**2,
                  feasible_open_plans=sum(r['open_feasible_pairs'] for r in sweep),
                  noise_radius_strict_C=radius,
                  switches_certified_for_0p1_C_and_target_s=good, policies=report)
    write_csv(args.out / 'feedback40_trajectories.csv', traces)
    write_csv(args.out / 'feedback40_scores.csv', scores)
    write_csv(args.out / 'feedback40_sweep.csv', sweep)
    write_csv(args.out / 'feedback40_noise.csv', noise_rows)
    summary = json.dumps(result, indent=2, allow_nan=False)
    (args.out / 'feedback40_summary.json').write_text(summary + '\n', encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    main()

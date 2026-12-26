"""Compute Figure 3 from the 60 s endpoint grid produced by power_laws.py.

Heater 1 is held at 5%. Heater 2 takes a constant integer command in 0..100%.
Ties are resolved by selecting the smaller command. All calculations are offline.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = ('linear', 'quadratic', 'phase')
TOL = 0.2


def evaluate(target, commands, terminal):
    error = np.abs(terminal - target)
    each = error.argmin(axis=0)
    worst = error.max(axis=1)
    k = int(worst.argmin())
    passes = error <= TOL
    sets = [commands[ok] for ok in (*passes.T, passes.all(axis=1))]
    assert bool(len(sets[-1])) == (worst[k] <= TOL)
    row = dict(target_C=target, tolerance_C=TOL)
    for j, name in enumerate(NAMES):
        row[name + '_best_pct'] = commands[each[j]]
        row[name + '_best_error_C'] = f'{error[each[j], j]:.10f}'
    for name, feasible in zip((*NAMES, 'intersection'), sets):
        row[name + '_feasible_pct'] = ' '.join(map(str, feasible))
    row['minimax_pct'] = commands[k]
    row['minimax_error_C'] = f'{worst[k]:.10f}'
    for name, y in zip(NAMES, terminal[k]):
        row[name + '_at_minimax_C'] = f'{y:.10f}'
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=HERE / 'run-output',
                        help='Output directory used by power_laws.py')
    parser.add_argument('--check', action='store_true',
                        help='Check all results against reference/feasibility.csv')
    args = parser.parse_args()
    path = args.directory / 'power_commands.csv'
    if not path.exists():
        parser.error(f'Missing {path}. Run power_laws.py first.')
    with path.open(encoding='utf-8') as f:
        if f.readline().strip() != 'Q2_pct,linear_C,quadratic_C,phase_C':
            raise ValueError('Unexpected command grid header')
        grid = np.loadtxt(f, delimiter=',')
    if (grid.shape != (101, 4) or not np.array_equal(grid[:, 0], np.arange(101))
            or not np.isfinite(grid).all()):
        raise ValueError('Expected one finite prediction per model at each command from 0 to 100')
    commands = grid[:, 0].astype(int)
    rows = [evaluate(r, commands, grid[:, 1:]) for r in range(36, 41)]
    output = args.directory / 'feasibility.csv'
    reference = HERE / 'reference' / output.name
    if output.resolve() == reference.resolve():
        parser.error('Choose a working directory distinct from the reference archive')
    with output.open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Target (C)   Minimax (%)   Worst error (C)   Common commands (%)')
    for row in rows:
        print(f"{row['target_C']:>10} {row['minimax_pct']:>13} "
              f"{float(row['minimax_error_C']):>17.6f}   "
              f"{row['intersection_feasible_pct'] or 'none'}")
    if args.check:
        with reference.open(encoding='utf-8', newline='') as src:
            expected = list(csv.DictReader(src))
        if len(expected) != len(rows):
            raise ValueError('Number of targets differs from reference')
        for row, ref in zip(rows, expected):
            if row.keys() != ref.keys():
                raise ValueError('Column names differ from reference')
            for key in row:
                if key.endswith('_C') and key not in ('target_C', 'tolerance_C'):
                    np.testing.assert_allclose(float(row[key]), float(ref[key]),
                                               atol=5e-5, rtol=0, err_msg=key)
                elif str(row[key]) != ref[key]:
                    raise ValueError(f"Mismatch at {row['target_C']} C for {key}")
        print(f'PASS {len(rows)} targets, {len(rows[0])} columns each')


if __name__ == '__main__':
    main()

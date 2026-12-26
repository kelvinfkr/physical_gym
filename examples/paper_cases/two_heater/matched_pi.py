"""Equal-budget PI sensitivity analysis. Run after estimation_control.py.
All three random coordinates are drawn in the original order. The derivative
gain is set to zero before simulation, leaving proportional and integral gains.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from estimation_control import (BASE, MU, SEED, STD, STD_MIN, UPPER, metrics,
                                simulate, table, write_obj)


def tune_pi(x, p, folder):
    rng = np.random.default_rng(SEED)
    mu, std = MU.copy(), STD.copy()
    trials = []
    for r in range(8):
        gains = np.clip(rng.normal(mu, std, (64, 3)), 0., UPPER)
        gains[:, 2] = 0.
        scores = [np.mean(np.abs(simulate(x, p, g)[1:, 2]-43.)) for g in gains]
        trials.extend([[r+1, i+1, *g, scores[i]] for i, g in enumerate(gains)])
        elite = gains[np.argsort(scores, kind='stable')[:8]]
        mu, std = elite.mean(axis=0), np.maximum(elite.std(axis=0), STD_MIN)
    table(folder/'pi_trials.csv', 'round,draw,kp,ki,kd,mae_C', trials)
    best = min(trials, key=lambda row: row[-1])
    return np.array(best[2:5]), dict(seed=SEED, rounds=8, draws=64, elite=8,
                                    best_round=best[0], best_draw=best[1], best_mae_C=best[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=BASE/'run-output')
    folder = parser.parse_args().directory
    source = json.loads((folder/'estimation_control.json').read_text())
    p = source['locked_parameters']
    x = np.asarray(source['estimation']['posterior_C']) + 273.15
    assert p == json.loads((folder/'model.json').read_text())['locked_parameters']
    gains, search = tune_pi(x, p, folder)
    pi_trials, pid_trials = (np.loadtxt(folder/name, delimiter=',', skiprows=1)
                             for name in ('pi_trials.csv', 'pid_trials.csv'))
    assert pi_trials.shape == pid_trials.shape == (512, 6)
    assert np.array_equal(pi_trials[:64, :4], pid_trials[:64, :4])
    assert np.all(pi_trials[:, 4] == 0.) and np.isfinite(pi_trials).all()
    assert np.array_equal(gains, pi_trials[np.argmin(pi_trials[:, 5]), 2:5])
    results = {}
    for scale in (1., .9, 1.1):
        plant = [p[0]*scale, *p[1:]]
        # Verify identical initial state, loop and metrics against both earlier runs.
        for name, params in source['gains'].items():
            ref = metrics(simulate(x, plant, params))
            assert ref == source['control'][str(scale)][name]
        results[str(scale)] = metrics(simulate(x, plant, gains))
    assert results['1.0']['mae_C'] == search['best_mae_C']
    data = dict(search=search, gains=gains.tolist(), control=results)
    write_obj(folder/'matched_pi.json', data)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

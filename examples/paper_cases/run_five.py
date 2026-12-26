# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Replay identical sampled actions in the plant and its planning model."""
import argparse
import json
from pathlib import Path

TASKS = {
    'optics': 'adaptive-optics-v1',
    'battery': 'battery-fastcharge-v1',
    'balloon': 'loon-balloon-v2',
    'rocket': 'rocket-landing-v1',
    'tokamak': 'tokamak-v2',
}


def replay(task, seed, steps):
    import jax
    import physical_gym as pg

    def serial(tree):
        return jax.tree_util.tree_map(lambda a: a.tolist() if hasattr(a, 'tolist') else a, tree)

    plant, params = pg.make(TASKS[task])
    twin, tp = pg.make(TASKS[task], role='twin')
    key, reset = jax.random.split(jax.random.PRNGKey(seed))
    y, state = plant.reset(reset, params)
    z, shadow = twin.reset(reset, tp)
    yield dict(task=task, seed=seed, step=0, plant=serial(y), twin=serial(z))
    for k in range(1, steps + 1):
        key, control, noise = jax.random.split(key, 3)
        act = plant.sample_action(control, params)
        y, state, r, done, trunc, _ = plant.step(noise, state, act, params)
        z, shadow, s, done2, trunc2, _ = twin.step(noise, shadow, act, tp)
        stop = [bool(done or trunc), bool(done2 or trunc2)]
        yield dict(task=task, seed=seed, step=k, action=serial(act), plant=serial(y),
                   twin=serial(z), rewards=[float(r), float(s)], stopped=stop)
        if any(stop):
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['all', *TASKS])
    parser.add_argument('--seed', default=7, type=int)
    parser.add_argument('--steps', default=2, type=int)
    parser.add_argument('--out', default=Path('paired_runs'), type=Path)
    args = parser.parse_args()
    if args.steps < 1 or not 0 <= args.seed < 2**32:
        parser.error('Use a positive number of steps and an unsigned 32-bit seed.')
    args.out.mkdir(parents=True, exist_ok=True)
    for name in (TASKS if args.task == 'all' else [args.task]):
        records = list(replay(name, args.seed, args.steps))
        output = args.out / f'{name}-{args.seed}.jsonl'
        rows = [json.dumps(item, allow_nan=False) for item in records]
        with output.open('x', encoding='utf-8') as f:
            f.write('\n'.join(rows) + '\n')
        print(name, 'steps', len(records)-1, 'plant/twin rewards', records[-1]['rewards'], output, flush=True)

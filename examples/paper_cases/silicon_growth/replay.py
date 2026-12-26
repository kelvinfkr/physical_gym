"""Recompute the two diameter metrics from the paired, simulated first hour."""
from pathlib import Path
import csv

def compare():
    with Path(__file__).with_name('silicon.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert [int(r['minute']) for r in rows] == list(range(1, 61))
    for name in ('fixed', 'feedback'):
        errors = [abs(float(r[name + '_d_mm']) - 306.0) for r in rows]
        print(f"{name}: final absolute error {errors[-1]:.2f} mm, "
              f"outside ±3 mm at {sum(v > 3 for v in errors)}/60 samples")

if __name__ == '__main__':
    compare()

# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""Train the network of one of the environments from the equations: python -m physical_gym.envs.pinn battery --out mine.npz"""
import argparse
import time
from pathlib import Path

from .env import TRAIN, save


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m physical_gym.envs.pinn", description=__doc__)
    ap.add_argument("kind", choices=sorted(TRAIN))
    ap.add_argument("--iterations", type=int, help="default: as for the network of the package")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    t = time.perf_counter()
    net, sizes, about = TRAIN[a.kind](seed=a.seed, **({"iterations": a.iterations} if a.iterations else {}))
    save(a.out, a.kind, net, sizes, about)
    print(f"{a.out}: {about}; {time.perf_counter() - t:.0f} s with compilation")


if __name__ == "__main__":
    main()

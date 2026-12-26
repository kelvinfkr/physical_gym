"""Fetch the three TCLab records at fixed Git revisions. Standard library only."""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

DEST = Path(__file__).resolve().parent / "data"
APM = "https://raw.githubusercontent.com/APMonitor/arduino/f36e65a70dd7122d1829883899e40e56bf6c4279/"
DOE = "https://raw.githubusercontent.com/dowlinglab/pyomo-doe/d250c5b0625afb35007c075df1e0f7125e74017d/"
RECORDS = {
    "train.csv": (
        APM + "2_Regression/Energy_balance_MIMO/Python_minimize/data.txt",
        104948, "10278caee2b095cca028e19acd9146157a75cdd8426e0490231de7a9def8ebdc",
    ),
    "hold.csv": (
        APM + "2_Regression/2nd_order_MIMO/GEKKO/data.txt",
        25186, "60d009e96a592c3379cf2808cc06180ff517fd28b133eea9edf7038ce2d76b01",
    ),
    "transfer.csv": (
        DOE + "data/tclab_step_test.csv",
        26515, "0c5fc5917a3693ca73a9240f0f40aea711fe1458853b88dd9c9db54fded776ec",
    ),
}


def check(name, payload):
    _, size, digest = RECORDS[name]
    if len(payload) != size or hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"{name} failed byte count or SHA-256. Preserve the original line endings.")


def fetch(name, local):
    url, size, _ = RECORDS[name]
    if local:
        with (local / name).open("rb") as source:
            return source.read(size + 1)
    print("Fetching", url)
    request = Request(url, headers={"User-Agent": "Physical-Gym-TCLab/1"})
    with urlopen(request, timeout=30) as response:
        return response.read(size + 1)


def install(path, payload):
    # Publish verified bytes in one operation, without overwriting any existing file.
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.link(tmp, path)
        finally:
            tmp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--check", action="store_true", help="Verify local data only. Never download.")
    opts.add_argument("--from-dir", type=Path, metavar="DIR",
                      help="Use train.csv, hold.csv and transfer.csv in DIR instead of GitHub.")
    args = parser.parse_args()
    try:
        pending = {}
        for name in RECORDS:
            path = DEST / name
            if path.is_symlink():
                raise ValueError(f"Refusing to follow a data-file symlink at {path}")
            if path.exists() or args.check:
                check(name, path.read_bytes())
                print("Verified", path)
            else:
                pending[name] = fetch(name, args.from_dir)
                check(name, pending[name])
        if pending:
            DEST.mkdir(parents=True, exist_ok=True)
            for name, payload in pending.items():
                install(DEST / name, payload)
                print("Installed", DEST / name)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Data setup failed. {exc}\nSee PROVENANCE.md for offline installation.\n")


if __name__ == "__main__":
    main()

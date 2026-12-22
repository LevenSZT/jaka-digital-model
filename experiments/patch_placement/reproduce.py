"""Re-run the fixed trial list in a fresh directory, or verify an existing batch."""
import argparse
import csv
from pathlib import Path
from placement import compute, folder, PROFILES
from check import check
from report import summary
from screen import screen


def matrix():
    with Path(__file__).with_name("matrix.csv").open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            params = (row["arm"], int(row["us"]), float(row["mu"]),
                      float(row["shift"]), row["profile"])
            if params[-1] not in PROFILES:
                raise ValueError(params)
            yield params, row["audit"] == "1"


def verify_batch(root):
    expected = {folder(*p): audited for p, audited in matrix()}
    actual = {p.parent.name: (p.parent / 'audit.json').exists()
              for p in root.glob("*/result.json")}
    if expected != actual:
        raise ValueError("Missing or extra trials or audits")
    preview = {f"{dt}_0.65_g{i}.json" for dt in (100, 50) for i in range(20)}
    if preview != {p.name for p in (root / "screen").glob("*.json")}:
        raise ValueError("Incomplete preview grid")
    summary(root)


def reproduce(root):
    root.mkdir(parents=True, exist_ok=False)
    for us in (100, 50):
        screen(root / "screen", us, .65, range(20))
    previous = None
    for params, audited in matrix():
        if params[:-1] != previous:
            cache = {}
            previous = params[:-1]
        out = root / folder(*params)
        compute(out, *params, cache)
        if audited:
            check(out)
    verify_batch(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", action="store_true", help="Check coverage and refresh summaries only")
    args = parser.parse_args()
    (verify_batch if args.verify else reproduce)(args.root.resolve())

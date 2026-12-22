"""Seeded paired layout tests. Keep all planning rejections and task failures."""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def cases(seed, count, radius):
    rng = random.Random(seed)
    pairs = ["".join(x) for x in permutations("ABCD", 2)]
    for i in range(count):
        if i % len(pairs) == 0:
            rng.shuffle(pairs)
        pair = pairs[i % len(pairs)]
        order = rng.choice(["01", "10"])
        mm = [0, 0, 0]+[rng.randint(-radius, radius) for _ in range(12)]
        for arm in ("C7", "R7"):
            yield dict(index=i, key=arm+"-"+pair+order, layout_mm=mm)


def run(job):
    from scripts.dual_lab import Lab
    from scripts.lab_layout import Rejected
    start = time.monotonic()
    row = dict(job, planned=False, passed=False)
    try:
        lab = Lab(job["key"], job["layout_mm"])
    except Rejected as exc:
        row.update(reason=str(exc), seconds=time.monotonic()-start)
        return row
    row.update(planned=True, preflight=lab.plan["preflight"], planning_s=time.monotonic()-start)
    samples = []
    while not lab.done:
        for f in lab.step(chunk=True):
            if f["clearance"]:
                samples.append(f["clearance"])
    row.update(**lab.result, retained=lab.retained(), lift_mm=lab.lift, simulation_ms=lab.ms,
               seconds=time.monotonic()-start, near_samples=samples,
               reason=",".join(k for k,v in lab.result["checks"].items() if not v))
    return row


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def summarize(rows):
    ok = [r for r in rows if r["passed"]]
    planned = [r for r in rows if r["planned"]]
    return dict(total=len(rows), planned=len(planned), passed=len(ok),
                planning_rejected=len(rows)-len(planned), physics_failed=len(planned)-len(ok),
                pairs_both_pass=sum(all(v["passed"] for v in rows if v["index"] == i)
                                    for i in {r["index"] for r in rows}),
                max_landing_mm=max((max(r["errors"]) for r in ok), default=None),
                min_fixture_mm=min((r["closest_fixture"]["mm"] for r in planned
                                    if r["closest_fixture"]), default=None),
                max_rcm_mm=max((r["preflight"]["max_rcm_mm"] for r in planned), default=None),
                min_gap_mm=min((r["preflight"]["gap_mm"] for r in planned), default=None),
                min_ratio=min((r["preflight"]["min_ratio"] for r in planned), default=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=14021)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--radius", type=int, choices=range(1,6), default=3)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.count < 1 or not 1 <= args.workers <= 8:
        parser.error("count >= 1 and 1 <= workers <= 8 required")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.chdir(ROOT)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    jobs = list(cases(args.seed, args.count, args.radius))
    save(out/"inputs.json", dict(seed=args.seed, radius=args.radius, jobs=jobs))
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(run, jobs):
            save(out/f"{row['index']:03d}_{row['key']}.json", row)
            print(row["index"], row["key"], row["planned"], row["passed"], row["reason"], flush=True)
            rows.append({k:v for k,v in row.items() if k != "near_samples"})
    with (out/"results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    save(out/"summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()

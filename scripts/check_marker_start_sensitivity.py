"""Repeat the long-transfer virtual target strip with the archived local right-arm starts."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_desktop_right_targets import SOURCE, evaluate, replay
from scripts.compare_desktop_ports import write
from scripts.compare_dual_rcm import PortStudy

DATA = SOURCE.parent
OUT = DATA / "desktop_start_sensitivity"


def run(job):
    pair, seed, q, marker, goal = job
    row = evaluate((pair, marker), markers={marker: goal}, output=OUT / f"seed_{seed}",
                   geometry_only=True, layout="long_transfer", right_start=q)
    return dict(seed=seed, **row)


def plot(report):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), layout="constrained", sharex=True)
    keys = [f"column_{i}_offset_{offset}" for i in range(-1, 5) for offset in (-2, 0, 2)]
    for ax, port in zip(axes, (4, 7)):
        rows = {(r["seed"], r["marker"]): r for r in report["results"] if r["pair"] == f"right_{port}_opposed_y7"}
        cells = [[rows[s,k]["failure"] is None for k in keys] for s in range(1, 6)]
        ax.imshow(cells, aspect="auto", vmin=0, vmax=1, cmap=ListedColormap(["#e8d5c5", "#267469"]))
        for x in range(3, 18, 3):
            ax.axvline(x-.5, color="white", linewidth=2)
        ax.set_yticks(range(5), [f"{s['seed_offset_rad']:+.1f}" for s in report["starts"] if s["pair"] == f"right_{port}_opposed_y7"])
        ax.set(ylabel="IK seed (rad)", title=f"Right port {port}")
    axes[-1].set_xticks(range(1,18,3), [f"{i*3.75:g}" for i in range(-1,5)])
    axes[-1].set_xlabel("Along-track distance (mm). Within each group: cross-track −2, 0, +2 mm.")
    fig.suptitle("Long transfer: green = path passed, beige = failed")
    fig.savefig(OUT/"coverage.png", dpi=160)
    plt.close(fig)


def main():
    if sys.argv[1:] == ["--plot-only"]:
        plot(json.loads((OUT/"comparison.json").read_bytes()))
        return
    archive = json.loads((DATA/"matched_right_postures.json").read_bytes())
    control = json.loads((DATA/"desktop_marker_strip_long_transfer/comparison.json").read_bytes())
    results = [dict(seed=3, **r) for r in control["results"]]
    jobs, starts = [], []
    study = PortStudy()
    for port in (4, 7):
        pair = f"right_{port}_opposed_y7"
        plan = json.loads((SOURCE/pair/"long_transfer_16mm/plan.json").read_bytes())
        base, = plan["results"]
        targets = [r for r in control["results"] if r["pair"] == pair]
        if len({r["marker"] for r in targets}) != 18:
            raise ValueError("Incomplete reference target strip")
        for seed in range(1, 6):
            old = archive["starts"][f"refined_left_right_{port}_seed_{seed}"]
            if old["start_failure"]:
                raise ValueError("Archived start failed its validation")
            q0 = np.array(old["start_q_rad"][1])
            solved = study.solve("right", q0, study.geometry("right", q0)["tip"], np.array(base["right_rcm_m"]), 96)
            if not solved.success:
                raise ValueError(f"Start reprojection failed: {pair} seed {seed}")
            q = solved.q.tolist()
            starts.append(dict(pair=pair, seed=seed, seed_offset_rad=archive["seed_offsets_rad"][seed-1],
                               q_rad=q, achieved_tip_m=study.geometry("right", solved.q)["tip"].tolist()))
            if seed == 3:
                np.testing.assert_allclose(q, base["right_park_q_rad"], rtol=0, atol=1e-10)
            else:
                jobs.extend((pair, seed, q, r["marker"], r["target_m"]) for r in targets)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(run, jobs):
            results.append(row)
            if len(results) % 18 == 0:
                print(f"{len(results)}/180 paths including archived controls", flush=True)
    scores = []
    for start in starts:
        seed, pair = start["seed"], start["pair"]
        rows = [r for r in results if r["pair"] == pair and r["seed"] == seed]
        passed = [r for r in rows if r["failure"] is None]
        if passed and seed != 3:
            boundary = max(passed, key=lambda r: r["max_angle_deg"])
            boundary["trials"] = replay(OUT/f"seed_{seed}"/pair/boundary["marker"], "long_transfer",
                                        np.array(boundary["target_m"]))
        trials = [t for r in rows for t in r["trials"]]
        scores.append(dict(pair=pair, seed=seed, passed=len(passed), total=len(rows),
                           physics_passed=sum(t["passed"] for t in trials), physics_total=len(trials)))
    report = dict(layout="long_transfer", condition="opposed_y7", archived_control_seed=3,
          control_report="desktop_marker_strip_long_transfer/comparison.json", starts=starts, scores=scores, results=results)
    write(OUT/"comparison.json", report)
    plot(report)


if __name__ == "__main__":
    main()

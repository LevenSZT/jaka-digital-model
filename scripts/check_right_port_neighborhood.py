"""Compare two virtual ports near the archived 63 mm layout using matched starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_joint_port_perturbation import OUT, evaluate_case, summarize
from scripts.compare_dual_rcm import PortStudy
from scripts.compare_right_start_postures import REPORT

# Vary one layout coordinate at a time around the previous failing case.
ANCHOR = (-21, 4, 11, 63)
LAYOUTS = [tuple(value + (delta if i == axis else 0) for i, value in enumerate(ANCHOR))
           for axis in range(4) for delta in (-3, 3)]
SCENARIOS = (
    ("opposed_y3", (3, 0), (-3, 0)),
    ("opposed_y7", (7, 0), (-7, 0)),
    ("diagonal_2_3", (2, 3), (-2, -3)),
)
CONTROL = ("opposed_y5", (5, 0), (-5, 0))
RESULT = OUT / "right_port_neighborhood.json"


def audit_failed_waypoints(result):
    """Repeat only the first unsolved IK waypoints; leave the path scores intact."""
    import numpy as np

    study = PortStudy()
    checks = []
    for row in result["rows"]:
        for layout, sample in zip(result["layouts_xyz_separation_mm"], row["samples"]):
            for failed in sample.get("failed_ik", {}).get("solutions", []):
                name = failed["arm"]
                seed, goal, port = (np.array(failed[k]) for k in ("seed_rad", "goal_m", "port_m"))
                solved = study.solve(name, seed, goal, port, 240)
                checks.append(dict(candidate=row["candidate"], scenario=row["scenario"], layout=layout,
                                   combined_at_48_mm=failed["combined_mm"], converged=solved.success,
                                   **study.ik_diagnostic(name, seed, goal, port, solved)))
    output = RESULT.with_name("right_port_neighborhood_budget.json")
    output.write_text(json.dumps(dict(max_iters=240, checks=checks), indent=2, allow_nan=False), encoding="utf-8")
    print(f"Converged at 240 iterations: {sum(c['converged'] for c in checks)}/{len(checks)}")


def plot_results(result):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap

    rows = result["rows"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.8), layout="constrained")
    for ax, port in zip(axes, ("4", "7"), strict=True):
        trials = [row for row in rows if row["candidate"] == port]
        cells = [[False] * row["total"] if row.get("start_failure")
                 else [sample["failure"] is None for sample in row["samples"]] for row in trials]
        ax.imshow(cells, cmap=ListedColormap(["#ead3bd", "#24746b"]), aspect="auto", vmin=0, vmax=1)
        for y, trial in enumerate(cells):
            for x, passed in enumerate(trial):
                ax.text(x, y, "Pass" if passed else "Fail", ha="center", va="center",
                        color="white" if passed else "#3b2618")
        ax.set_yticks(range(len(trials)), [row["scenario"].replace("_", " ") for row in trials])
        ax.set_xticks(range(len(LAYOUTS)), [f"{axis} {delta:+d}" for axis in ("X","Y","Z","Gap") for delta in (-3,3)])
        ax.set_title(f"Right port {port}")
    axes[-1].set_xlabel("Change from the original 63 mm layout (mm)")
    fig.savefig(RESULT.with_suffix(".png"), dpi=160)
    plt.close(fig)


def paired_counts(rows):
    counts = dict(both=0, only_4=0, only_7=0, neither=0)
    by_case = {(row["candidate"], row["scenario"]): row for row in rows}
    for scenario, *_ in SCENARIOS:
        outcomes = []
        for port in ("4", "7"):
            row = by_case[port, scenario]
            outcomes.append([False] * row["total"] if row.get("start_failure")
                            else [s["failure"] is None for s in row["samples"]])
        for a, b in zip(*outcomes, strict=True):
            key = ("both" if b else "only_4") if a else ("only_7" if b else "neither")
            counts[key] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plot-only", action="store_true")
    mode.add_argument("--audit-budget", action="store_true")
    args = parser.parse_args()
    if args.audit_budget:
        audit_failed_waypoints(json.loads(RESULT.read_bytes()))
        return
    if args.plot_only:
        plot_results(json.loads(RESULT.read_bytes()))
        return
    archive = json.loads(REPORT.read_bytes())
    starts = {port: archive["starts"][f"refined_left_right_{port}_seed_3"] for port in ("4", "7")}
    if any(start["start_failure"] for start in starts.values()):
        raise ValueError("Archived center seed failed its start check")
    jobs = [(port, start, scenario, layouts, True) for port, start in starts.items()
            for scenario, layouts in [(CONTROL, [ANCHOR]), *((s, LAYOUTS) for s in SCENARIOS)]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate_case, jobs))
    controls = [row for row in rows if row["scenario"] == CONTROL[0]]
    trials = [row for row in rows if row["scenario"] != CONTROL[0]]
    result = dict(source=REPORT.name, starts=starts, anchor_mm=ANCHOR, control=CONTROL,
                  layouts_xyz_separation_mm=LAYOUTS, scenarios_yz_mm=SCENARIOS,
                  waypoint_mm=6, joint_step_deg=1, clearance_mm=2, waypoint_ik_iters=48,
                  ik_combined_tolerance_mm=0.75, control_rows=controls, rows=trials,
                  summary={port: summarize([r for r in trials if r["candidate"] == port]) for port in starts},
                  paired=paired_counts(trials))
    pending = RESULT.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(RESULT)
    plot_results(result)
    print(json.dumps(result["paired"]))


if __name__ == "__main__":
    main()

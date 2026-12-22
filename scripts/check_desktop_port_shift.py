"""Replay matched nominal and perturbed virtual tabletop tasks with the archived starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_desktop_ports import DATA, run_condition, write

SOURCE = DATA / "right_port_neighborhood.json"
OUTPUT = DATA / "desktop_opposed_y7"


def score_trial(trial):
    if not trial["physics_ran"]:
        return False
    stages = {row["last"]: row for row in trial["history"]}
    return (trial["passed"] and stages["close"]["jaws"] == 2 and stages["lift"]["jaws"] == 2
            and stages["lift"]["lift_mm"] > 25 and stages["transfer"]["jaws"] == 2
            and stages["settle"]["jaws"] == 0)


def plot_report(report):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    cells, labels = [], []
    for row in report["results"]:
        labels.append(f"{row['pair'].replace('_', ' ')} / {row['layout'].replace('_', ' ')}")
        cells.append([0 if not t["physics_ran"] else 2 if score_trial(t) else 1 for t in row["trials"]])
    ax.imshow(cells, cmap=ListedColormap(["#d6dce1", "#e3a95e", "#34776a"]), vmin=0, vmax=2, aspect="auto")
    for y, values in enumerate(cells):
        for x, value in enumerate(values):
            ax.text(x, y, ["Geometry fail", "Task fail", "Pass"][value], ha="center", va="center",
                    color="white" if value == 2 else "#24292c")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(range(4), ["Ring", "Arc 0°", "Arc −20°", "Arc +20°"])
    ax.set_title("Virtual tabletop contact and release")
    fig.savefig(OUTPUT / "trial_matrix.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot_report(json.loads((OUTPUT / "comparison.json").read_bytes()))
        return
    archive = json.loads(SOURCE.read_bytes())
    jobs = []
    conditions = {}
    for port in ("4", "7"):
        initial = archive["starts"][port]
        shifted, = [r for r in archive["rows"] if r["candidate"] == port and r["scenario"] == "opposed_y7"]
        if initial["start_failure"] or shifted.get("start_failure"):
            raise ValueError(f"Missing accepted archived start for port {port}")
        for name, row in (("nominal", initial), ("opposed_y7", shifted)):
            pair = f"right_{port}_{name}"
            conditions[pair] = dict(port=port, condition=name, ports_m=row["ports_m"],
                                    actual_shift_mm=row.get("actual_shift_mm", [0, 0]))
            for layout in ("nominal", "long_transfer"):
                jobs.append((pair, layout, 16, row["ports_m"], row["start_q_rad"]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(partial(run_condition, output=OUTPUT), jobs))
    scores = {}
    for pair in conditions:
        trials = [t for row in results if row["pair"] == pair for t in row["trials"]]
        scores[pair] = dict(physics_ran=sum(t["physics_ran"] for t in trials), total=len(trials),
                            ring=sum(score_trial(t) for t in trials if t["task"] == "ring"),
                            arc=sum(score_trial(t) for t in trials if t["task"] == "needle"))
    report = dict(source=SOURCE.name, conditions=conditions, scores=scores,
          layouts=["nominal", "long_transfer"], release_height_mm=16, right_motion_mm=16,
          score_rule="Geometry pass, physics pass, two jaws at closure/lift/transfer, lift >25 mm, zero jaws after settling.",
          results=results)
    write(OUTPUT / "comparison.json", report)
    plot_report(report)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()

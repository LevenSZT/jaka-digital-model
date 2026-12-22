"""Probe placement sensitivity with fixed virtual supports, targets and arm trajectories."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.check_prepared_ring import inputs, run
from scripts.compare_desktop_ports import write


def evaluate(job):
    yaw, label, placement = job
    _, prep, case, baseline = inputs()
    result = run(prep, case, baseline, yaw, object_placement=placement)
    stages = {s["last"]: s for s in result["history"]}
    checks = [
        ("close", stages["close"]["jaws"] == 2),
        ("lift", stages["lift"]["jaws"] == 2 and stages["lift"]["lift_mm"] > 25),
        ("lift_marker", result["marker_errors_mm"]["lift"] <= 3),
        ("transfer", stages["transfer"]["jaws"] == 2),
        ("transfer_marker", result["marker_errors_mm"]["transfer"] <= 3),
        ("settle", result["passed"]),
    ]
    result.update(label=label, first_failed_check=next((k for k, passed in checks if not passed), None))
    return result


def main():
    folder, *_ = inputs()
    out = folder/"placement"
    settings = [("center",(0,0,0))]
    for axis in range(2):
        for offset in (-4,-2,2,4):
            placement = [0,0,0]
            placement[axis] = offset
            settings.append((f"{'XY'[axis]} {offset:+}",tuple(placement)))
    orientations = [("yaw -10",(0,0,-10)),("yaw +10",(0,0,10))]
    jobs = [(yaw,label,placement) for yaw in (None,0,-20,20)
            for label,placement in settings + (orientations if yaw is not None else [])]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(evaluate,jobs))
    write(out/"comparison.json", dict(layout="long_transfer", seed_offset_rad=.4,
          placement_units=["world X mm","world Y mm","free body yaw degrees"],trials=rows))
    labels = [p[0] for p in settings+orientations]
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    cells = []
    for yaw in (None,0,-20,20):
        failures = {r["label"]:r["first_failed_check"] for r in rows if r["yaw_deg"]==yaw}
        cells.append([0 if k not in failures else 1 if failures[k] else 2 for k in labels])
    fig, ax = plt.subplots(figsize=(10,3),layout="constrained")
    ax.imshow(cells,aspect="auto",cmap=ListedColormap(["#dadfe1","#de995c","#297368"]),vmin=0,vmax=2)
    for y, line in enumerate(cells):
        for x, value in enumerate(line):
            ax.text(x,y,["—","Fail","Pass"][value],ha="center",va="center",color="white" if value==2 else "#24292c")
    ax.set_xticks(range(len(labels)),labels)
    ax.set_yticks(range(4),["Ring","Arc 0°","Arc −20°","Arc +20°"])
    ax.set_title("Fixed trajectory: placement offsets (mm) and extra yaw (degrees)")
    fig.savefig(out/"placement.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()

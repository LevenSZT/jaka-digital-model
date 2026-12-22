"""Measure sampled placement tolerance in the world XY plane of the virtual tabletop scene."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_arc_support_upgrade import Contacts
from scripts.check_prepared_ring import inputs, run
from scripts.compare_desktop_ports import write
from scripts.desktop_ring import DesktopRing

DISTANCES = (2., 2.5, 3., 3.5, 4.)
DIRECTIONS = {"X+": (1,0), "X-": (-1,0), "Y+": (0,1), "Y-": (0,-1)}
DIAGONAL_COMPONENT = 1 / np.sqrt(2)
DIAGONALS = {
    "X+Y+": (DIAGONAL_COMPONENT, DIAGONAL_COMPONENT),
    "X+Y-": (DIAGONAL_COMPONENT, -DIAGONAL_COMPONENT),
    "X-Y+": (-DIAGONAL_COMPONENT, DIAGONAL_COMPONENT),
    "X-Y-": (-DIAGONAL_COMPONENT, -DIAGONAL_COMPONENT),
}


def evaluate(job):
    yaw, axis, distance, prep, case, baseline, hold_s = job
    placement = [float(distance*d) for d in (DIRECTIONS | DIAGONALS)[axis]] + [0.]
    scene = DesktopRing("long_transfer", yaw, baseline_file=baseline, preparation=prep, object_placement=placement)
    dt = scene.model.opt.timestep
    expected_prep_end = .4 + scene.preparation_seconds
    start_time = scene.data.time
    ticks = round(hold_s/dt)
    monitor = Contacts()
    scene.observe_step = monitor
    scene.move(scene.pose, 0, (ticks-.25)*dt)
    requested = scene.model.qpos0[:3].copy()
    requested[:2] += np.array(placement[:2])/1000
    drift = float(np.linalg.norm(scene.data.qpos[:3]-requested)*1000)
    clock_ok = (abs(start_time-expected_prep_end)<dt/2 and
                abs(scene.data.time-start_time-ticks*dt)<dt/2 and monitor.steps==ticks)
    stable = bool(clock_ok and monitor.support_steps==ticks and monitor.platform_steps==0 and drift<=1)
    result = dict(yaw_deg=yaw, direction=axis, distance_mm=distance, clock_ok=bool(clock_ok),
                  placement_xy_mm=placement[:2], baseline_file=baseline.relative_to(ROOT).as_posix(),
                  hold_s=ticks*dt, support_ticks=monitor.support_steps, ticks=ticks, platform_ticks=monitor.platform_steps,
                  drift_mm=drift, stable=stable, accepted=False, replay=None, jaw_fixture_ticks=None)
    if stable:
        contacts = Contacts()
        live = run(prep, case, baseline, yaw, observe_step=contacts, object_placement=placement)
        result.update(replay=live, jaw_fixture_ticks=contacts.jaw_fixture_steps,
                      accepted=bool(live["passed"] and contacts.jaw_fixture_steps==0))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagonal", action="store_true", help="Test four diagonal offsets of total length 3 mm")
    args = parser.parse_args()
    folder, prep, case, _ = inputs()
    archive = folder/"arc_placement_boundary"
    out = folder/"arc_diagonal_3mm" if args.diagonal else archive
    directions = DIAGONALS if args.diagonal else DIRECTIONS
    distances = (3.,) if args.diagonal else DISTANCES
    centers = json.loads((folder/"arc_support_upgrade/outward/comparison.json").read_bytes())["results"]
    jobs = []
    for center in centers:
        if center["label"] == "center":
            for axis, d in product(directions, distances):
                jobs.append((center["yaw_deg"],axis,d,prep,case,ROOT/center["replay"]["baseline_file"],center["wait_s"]))
    if sorted(c["yaw_deg"] for c in centers if c["label"] == "center") != [-20, 0, 20]:
        raise ValueError("Expected three reference orientations")
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(evaluate,jobs):
            rows.append(row)
            write(out/"trials.json",rows)
            print(f"{len(rows)}/{len(jobs)}",flush=True)
    if args.diagonal:
        compare_diagonals(rows, archive, out)
    else:
        summarize(rows,out)


def compare_diagonals(rows, archive, out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap

    axial = [r for r in json.loads((archive/"trials.json").read_bytes()) if r["distance_mm"] == 3.]
    yaws = (0, -20, 20)
    ordered = ("X+", "X+Y+", "Y+", "X-Y+", "X-", "X-Y-", "Y-", "X+Y-")
    indexed = {(r["yaw_deg"], r["direction"]): r for r in axial + rows}
    if len(axial) != 12 or len(rows) != 12 or set(indexed) != set(product(yaws, ordered)):
        raise ValueError("Incomplete 3 mm comparison")
    counts, cells = [], []
    for yaw in yaws:
        reference = indexed[yaw, "X+"]
        path = reference["replay"]
        line = []
        for direction in ordered:
            row = indexed[yaw, direction]
            replay = row["replay"]
            baseline = row.get("baseline_file") or replay["baseline_file"]
            if (baseline != path["baseline_file"] or row["hold_s"] != reference["hold_s"]
                    or (replay and replay["task_plan_sha256"] != path["task_plan_sha256"])):
                raise ValueError(f"Different baseline or hold for {yaw} {direction}")
            line.append(0 if not row["clock_ok"] else 1 if not row["stable"] else 2 if not row["accepted"] else 3)
        cells.append(line)
        counts.append(dict(yaw_deg=yaw, axial_passed=line[::2].count(3), diagonal_passed=line[1::2].count(3),
                           baseline_file=path["baseline_file"], task_plan_sha256=path["task_plan_sha256"]))

    fig, ax = plt.subplots(figsize=(9, 3), layout="constrained")
    ax.imshow(cells, aspect="auto", cmap=ListedColormap(["#646a74","#d4b395","#e6ca68","#297568"]), vmin=0, vmax=3)
    for i, line in enumerate(cells):
        for j, value in enumerate(line):
            ax.text(j, i, ["Clock", "Unstable", "Task fail", "Passed"][value], ha="center", va="center",
                    color="white" if value in (0, 3) else "#271e16")
    ax.set_xticks(range(8), ordered)
    ax.set_yticks(range(3), [f"{yaw:+}°" for yaw in yaws])
    ax.set(xlabel="World XY offset direction", ylabel="Workpiece yaw", title="Virtual arc transfer at 3 mm radial offset")
    fig.savefig(out/"directions.png", dpi=150)
    plt.close(fig)
    write(out/"summary.json", dict(distance_mm=3., support_radius_mm=3.2, inner_angle_deg=55,
                                   per_yaw=counts, axial_source=(archive/"trials.json").relative_to(ROOT).as_posix()))


def summarize(rows,out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap

    cells, labels = [], []
    for yaw,axis in product((0,-20,20),DIRECTIONS):
        line = sorted((r for r in rows if r["direction"]==axis and r["yaw_deg"]==yaw),key=lambda r:r["distance_mm"])
        if [r["distance_mm"] for r in line]!=list(DISTANCES):
            raise ValueError("Incomplete directional sweep")
        cells.append([0 if not r["clock_ok"] else 1 if not r["stable"] else 2 if not r["accepted"] else 3 for r in line])
        labels.append(f"{yaw:+}°   {axis}")
    fig,ax=plt.subplots(figsize=(7,6),layout="constrained")
    ax.imshow(cells,aspect="auto",cmap=ListedColormap(["#646a74","#d4b395","#e6ca68","#297568"]),vmin=0,vmax=3)
    for i,line in enumerate(cells):
        for j,value in enumerate(line):
            ax.text(j,i,["Clock","Unstable","Task fail","Passed"][value],ha="center",va="center",
                    color="white" if value in (0,3) else "#271e16")
    ax.set_xticks(range(5),DISTANCES)
    ax.set_yticks(range(12),labels)
    ax.set(xlabel="Initial offset (mm)",title="Virtual arc placement: fixed long-transfer path")
    fig.savefig(out/"directions.png",dpi=150)
    plt.close(fig)
    counts = []
    for d in DISTANCES:
        group=[r for r in rows if r["distance_mm"]==d]
        counts.append(dict(distance_mm=d,total=len(group),clock_errors=sum(not r["clock_ok"] for r in group),
                           stable=sum(r["stable"] for r in group),accepted=sum(r["accepted"] for r in group)))
    write(out/"summary.json",dict(support_radius_mm=3.2,inner_angle_deg=55,counts=counts))


if __name__=="__main__":
    main()

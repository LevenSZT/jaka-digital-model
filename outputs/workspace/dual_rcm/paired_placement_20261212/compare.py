"""Compare four archived port/posture pairs on matched virtual workpiece placements."""
import hashlib
import importlib.metadata
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.check_arc_support_upgrade import Contacts
from scripts.check_desktop_port_shift import score_trial
from scripts.check_moving_right_ring import audit
from scripts.compare_desktop_ports import write
from scripts.compare_dual_rcm import PortStudy
from scripts.desktop_ring import DesktopRing
from scripts.scan_arc_placement_boundary import DIRECTIONS, DIAGONALS

DATA = OUT.parent
PAIRS = [f"{left}_left_right_{right}" for left, right in product(("prior","refined"), (4,7))]
TASKS = ("insertion", "world_marker")
DIRECTIONS_XY = DIRECTIONS | DIAGONALS
YAWS = (0,-20,20)
ACTIONS = ("next","next","close","next","next","next","open","next","settle")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def joint_margin(row):
    study = PortStudy()
    margins = {}
    for arm in ("left", "right"):
        urdf = study.models[arm].joint_limits
        config = study.config["arms"][arm].get("joint_limits") or study.config["arm_common"]["joint_limits"]
        low = np.maximum(urdf["lower"], config["lower"])
        high = np.minimum(urdf["upper"], config["upper"])
        samples = []
        for stage in row["stages"]:
            if arm == "right":
                samples.extend(stage["right_path_rad"])
            else:
                points = stage["path_waypoints_rad"] if "path_waypoints_rad" in stage else [stage["q_rad"]]
                samples.extend(q[:6] for q in points)
        q = np.asarray(samples)
        margins[arm] = float(np.rad2deg(np.minimum(q-low,high-q).min()))
    return margins


def geometry(job):
    pair, task, marker = job
    source = DATA/"desktop_pair_holdout"/pair/"long_transfer_16mm"
    manifest = read(source/"baseline.json")
    plan = read(source/"plan.json")
    row, = plan["results"]
    dest = OUT/task/pair
    evidence = dict(pair=pair, task=task, source_plan_sha256=digest(source/"plan.json"),
                    ports_m=[row["rcm_m"],row["right_rcm_m"]], failure=None)
    if not (np.allclose(plan["ring_center_m"],[-.698,.005,-.36]) and np.allclose(plan["peg_base_m"],[-.769,.053,-.38])
            and plan["release_height_m"] == .016 and row["passed"]):
        raise ValueError("Inconsistent archived long-transfer setup")
    target = marker if task == "world_marker" else None
    try:
        samples = audit(plan, row, .016, right_target_m=target)
    except ValueError as exc:
        if not any(label in str(exc) for label in ("IK did not converge", "gap=")):
            raise
        return dict(evidence, failure=str(exc))
    plan.update(arc_support_radius_m=.0032, arc_support_inner_angle_deg=55)
    write(dest/"plan.json",plan)
    manifest["layouts"] = {"long_transfer": (dest/"plan.json").relative_to(ROOT).as_posix()}
    write(dest/"baseline.json",manifest)
    return dict(evidence, plan_sha256=digest(dest/"plan.json"), samples=len(samples),
                min_gap_mm=min(s["gap_m"] for s in samples)*1000,
                max_rcm_mm=1000*max(max(s["left_rcm_m"],s["right_rcm_m"]) for s in samples),
                min_joint_margin_deg=joint_margin(row),
                min_rcond={arm:min(s[f"{arm}_task_rcond"] for s in samples) for arm in ("left","right")},
                max_flange_deg=max(s["right_angle_deg"] for s in samples))


def trial(job):
    evidence, yaw, direction, marker = job
    pair, task = evidence["pair"], evidence["task"]
    xy = [float(3*v) for v in DIRECTIONS_XY[direction]]
    row = dict(pair=pair, task=task, yaw_deg=yaw, direction=direction, xy_mm=xy,
               accepted=False, replayed=False, failure=evidence["failure"])
    if evidence["failure"]:
        return row
    options = dict(baseline_file=OUT/task/pair/"baseline.json", object_placement=[*xy,0.])
    hold = DesktopRing("long_transfer",yaw,**options)
    dt = hold.model.opt.timestep
    requested = hold.model.qpos0[:3] + np.r_[xy,0.]/1000
    trace = Contacts()
    hold.observe_step = trace
    ticks = round(5.7/dt)
    hold.move(hold.pose,0,(ticks-.25)*dt)
    drift = float(1000*np.linalg.norm(requested-hold.data.qpos[:3]))
    clock_ok = abs(hold.data.time-(.4+ticks*dt)) < dt/2 and trace.steps == ticks
    row.update(hold_clock_ok=clock_ok, drift_mm=drift, support_steps=trace.support_steps,
               platform_steps=trace.platform_steps, hold_steps=ticks)
    if not clock_ok or trace.support_steps != ticks or trace.platform_steps or drift>1:
        return dict(row, failure="hold_clock" if not clock_ok else "unstable_hold")
    trace = Contacts()
    scene = DesktopRing("long_transfer",yaw,observe_step=trace,**options)
    errors = {}
    clock_ok = abs(scene.data.time-.4)<dt/2
    for action in ACTIONS:
        scene.apply(action)
        clock_ok &= abs(scene.data.time-trace.steps*dt)<dt/2
        if scene.last in ("lift","transfer") and task=="world_marker":
            errors[scene.last] = float(np.linalg.norm(scene.data.site("right_tip").xpos-marker)*1000)
    passed = score_trial(dict(history=scene.history, physics_ran=True, passed=scene.history[-1]["placed"]))
    reason = None
    if not clock_ok:
        reason = "replay_clock"
    elif trace.jaw_fixture_steps:
        reason = "jaw_fixture"
    elif not passed:
        reason = "transfer_acceptance"
    elif max(errors.values(),default=0)>3:
        reason = "world_marker"
    return dict(row, accepted=reason is None, replayed=True, failure=reason, replay_clock_ok=bool(clock_ok),
                history=scene.history, jaw_fixture_steps=trace.jaw_fixture_steps, marker_errors_mm=errors)


def main():
    previous = read(DATA/"desktop_start_sensitivity/comparison.json")
    case, = [r for r in previous["results"] if r["pair"]=="right_7_opposed_y7" and r["seed"]==4 and r["trials"]]
    marker = case["target_m"]
    protocol = dict(pairs=PAIRS, tasks=TASKS, marker_m=marker, marker_source=case["marker"], yaws_deg=YAWS,
                    radial_offset_mm=3, directions={k:list(v) for k,v in DIRECTIONS_XY.items()},
                    hold_s=5.7, hold_drift_limit_mm=1, support_radius_mm=3.2, inner_angle_deg=55,
                    start="archived task posture per nominal pair; no preparation segment",
                    right_ik_budget=96, jaw_fixture_allowed_steps=0, min_arm_gap_mm=2, flange_limit_deg=3,
                    python=platform.python_version(), mujoco=importlib.metadata.version("mujoco"),
                    script_sha256=digest(Path(__file__)))
    write(OUT/"protocol.json",protocol)
    with ProcessPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(geometry, [(p,t,marker) for p,t in product(PAIRS,TASKS)]))
        write(OUT/"geometry.json",paths)
        for path in paths:
            print(path["pair"],path["task"],path["failure"] or "geometry passed",flush=True)
        jobs = [(p,y,d,marker) for p,y,d in product(paths,YAWS,DIRECTIONS_XY)]
        rows = []
        for result in pool.map(trial,jobs):
            rows.append(result)
            if len(rows)%24==0:
                print(len(rows),"/",len(jobs),flush=True)
                write(OUT/"trials.json",rows)
    scores = []
    for path in paths:
        subset = [r for r in rows if (r["pair"],r["task"])==(path["pair"],path["task"])]
        assert len({(r["yaw_deg"],r["direction"]) for r in subset})==24
        scores.append(dict(pair=path["pair"],task=path["task"],total=len(subset),
                           replayed=sum(r["replayed"] for r in subset),passed=sum(r["accepted"] for r in subset)))
    write(OUT/"summary.json",scores)


if __name__=="__main__":
    main()

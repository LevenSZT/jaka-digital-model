"""Audit synchronous right-tool insertion and withdrawal along an archived left ring path."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_dual_rcm_ring import BilateralRingTask
from scripts.compare_dual_rcm import PortStudy
from scripts.compute_left_workspace import WorkspaceScan


def insertion(stage, fraction):
    blend = fraction**2 * (3 - 2*fraction)
    if stage == "lift":
        return blend
    if stage == "transfer":
        return 1.
    if stage == "lower_to_peg":
        return 1. - blend
    return 0.


def audit(plan, row, depth, *, right_target_m=None, object_setup=None):
    study = PortStudy()
    ports = np.array([row["rcm_m"], row["right_rcm_m"]])
    study.set_ports(ports)
    ring = np.array(plan["ring_center_m"])
    peg = np.r_[plan["peg_base_m"][:2], ring[2]]
    scan = WorkspaceScan(study.state, SimpleNamespace(step_mm=40, tip_tolerance_mm=3,
        rcm_tolerance_mm=3, waypoint_step_mm=6, path_step_deg=1, collision_clearance_mm=0,
        port_radius_mm=20, ik_max_iters=240))
    task = BilateralRingTask(scan, ring, peg, ports, plan["release_height_m"])
    if object_setup is not None:
        object_setup(task)
    q = np.array(row["right_park_q_rad"])
    home = study.geometry("right", q)
    direction = home["shaft_direction"]
    displacement = depth * direction if right_target_m is None else np.asarray(right_target_m) - home["tip"]
    history = []
    ring_position = task.ring.copy()
    for stage in row["stages"]:
        name = stage["stage"]
        grasp_event = "opening_samples" in stage
        if grasp_event:
            points = np.repeat([stage["q_rad"]], len(stage["opening_samples"]), axis=0)
            openings = [s["opening"] for s in stage["opening_samples"]]
            ring_start = ring_end = ring_position
        else:
            points = np.array(stage["path_waypoints_rad"])
            openings = [stage["opening"]] * len(points)
            ring_start, ring_end = np.array(stage["ring_start_m"]), np.array(stage["ring_end_m"])
        right_path = []
        for i, left in enumerate(points):
            fraction = i / max(1, len(points)-1)
            goal = home["tip"] + insertion(name, fraction) * displacement
            target = q
            if i and not grasp_event and name in ("lift", "lower_to_peg"):
                solution = study.solve("right", q, goal, ports[1], 96)
                if not solution.success:
                    raise ValueError(f"{name}/{i}: right IK did not converge")
                target = solution.q
            prev_left = points[max(0,i-1)]
            subdivisions = max(1, int(np.ceil(np.rad2deg(max(np.max(abs(left-prev_left)), np.max(abs(target-q)))))))
            for step in range(1, subdivisions+1):
                a = step/subdivisions
                t = (max(0,i-1)+a*int(i>0)) / max(1,len(points)-1)
                ql = prev_left + a*(left-prev_left)
                qr = q + a*(target-q)
                opening = openings[max(0,i-1)] + a*(openings[i]-openings[max(0,i-1)])
                task.pose(ql, opening)
                study.move_meshes("left", ql[:6])
                study.move_meshes("right", qr)
                desired = home["tip"] + insertion(name,t)*displacement
                error, right = study.kinematics("right", qr, ports[1], desired)
                left_error, left_stats = study.kinematics("left", ql[:6], ports[0])
                failure = error or left_error or study.collision(("left","right"))
                other = study.managers["right"]
                ring_transform = np.eye(4)
                ring_transform[:3,3] = ring_start+t*(ring_end-ring_start)
                task.object.set_transform("ring", ring_transform)
                gap = other.min_distance_other(study.managers["left"])
                if other.in_collision_other(task.fixture) or other.in_collision_other(task.object):
                    failure = "right_fixture_or_ring_collision"
                g = study.geometry("right", qr)
                angle = np.rad2deg(Rotation.from_matrix(home["link6"][:3,:3].T@g["link6"][:3,:3]).magnitude())
                if failure or gap < .002 or angle > 3.:
                    reason = failure or ("arm_clearance" if gap < .002 else "orientation")
                    raise ValueError(f"{name}/{i}/{step}: {reason}, gap={gap}, angle={angle}")
                history.append(dict(stage=name, waypoint=i, fraction=t, gap_m=gap, right_angle_deg=angle,
                    left_rcm_m=left_stats["rcm_m"], right_rcm_m=right["rcm_m"], right_tip_error_m=right["tip_m"],
                    left_task_rcond=study.task_condition("left", ql[:6], ports[0]),
                    right_task_rcond=study.task_condition("right", qr, ports[1]),
                    right_insertion_m=float((g["tip"]-home["tip"])@direction)))
            q = target
            right_path.append(q.tolist())
        stage["right_path_rad"] = right_path
        ring_position = ring_end
    return history


def main():
    root = ROOT/"outputs/workspace/dual_rcm"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=root/"ring_16mm/ring_plan.json")
    parser.add_argument("--output-dir", type=Path, default=root/"ring_moving_right")
    parser.add_argument("--insertion-mm", type=float, default=16.)
    args = parser.parse_args()
    if not np.isfinite(args.insertion_mm) or args.insertion_mm <= 0:
        parser.error("insertion must be positive and finite")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    row = next(r for r in plan["results"] if r["passed"] and r["name"]=="dual_rcm_ring")
    history = audit(plan, row, args.insertion_mm/1000)
    row["name"] = "moving_right_ring"
    row["parked_baseline_minimum_gap_m"] = row.pop("minimum_moving_arm_to_other_mesh_m")
    worst_condition = {
        arm: min(history, key=lambda r:r[arm+"_task_rcond"])
        for arm in ("left", "right")
    }
    plan.update(results=[row], scope="Synchronous bilateral sampled geometry with a planned ring trajectory.",
                requested_insertion_mm=args.insertion_mm, source_plan=str(args.plan.resolve()),
                min_arm_gap_mm=1000*min(r["gap_m"] for r in history),
                max_right_insertion_mm=1000*max(r["right_insertion_m"] for r in history),
                max_right_orientation_deg=max(r["right_angle_deg"] for r in history),
                max_right_tip_error_mm=1000*max(r["right_tip_error_m"] for r in history),
                max_rcm_error_mm=1000*max(max(r["left_rcm_m"], r["right_rcm_m"]) for r in history),
                worst_sampled_task_condition=worst_condition, samples=history)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/"ring_plan.json").write_text(json.dumps(plan,indent=2,allow_nan=False),encoding="utf-8")
    print({k:v for k,v in plan.items() if k.startswith(("min_", "max_"))})


if __name__ == "__main__":
    main()

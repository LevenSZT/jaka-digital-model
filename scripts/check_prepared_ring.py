"""Replay a virtual ring transfer after the verified local preparation without resetting physics."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_desktop_port_shift import score_trial
from scripts.check_desktop_right_targets import SOURCE
from scripts.compare_desktop_ports import write
from scripts.desktop_ring import DesktopRing


def inputs():
    data = SOURCE.parent
    folder = data/"desktop_preparation"
    report = json.loads((folder/"timed_comparison.json").read_bytes())
    prep, = [p for p in report["paths"] if p["seed_offset_rad"] == .4]
    archive = data/"desktop_start_sensitivity"
    rows = json.loads((archive/"comparison.json").read_bytes())["results"]
    case, = [r for r in rows if r["seed"] == 4 and r["pair"] == "right_7_opposed_y7" and r["trials"]]
    baseline = archive/"seed_4"/case["pair"]/case["marker"]/"baseline.json"
    return folder, prep, case, baseline


def run(prep, case, baseline, yaw=None, observe_step=None, object_placement=(0., 0., 0.)):
    scene = DesktopRing("long_transfer", yaw, baseline_file=baseline, preparation=prep, observe_step=observe_step,
                        object_placement=object_placement)
    state = scene.data
    pickup_pose = state.qpos[:7].tolist()
    path, = scene.plan["results"]
    first = path["stages"][0]
    q0 = np.array(prep["end_rad"])
    q_task = np.r_[first["path_waypoints_rad"][0][:6], first["right_path_rad"][0],
                   first["path_waypoints_rad"][0][6:]]
    q_next = np.r_[first["path_waypoints_rad"][1][:6], first["right_path_rad"][1],
                   first["path_waypoints_rad"][1][6:]]
    joint_gap = float(np.max(abs(q_task-q0)))
    dt = scene.model.opt.timestep
    _, poses, seconds = scene.moves[0]
    # A quadratic progress law over twice the original duration joins rest to
    # the original segment's average speed. First-step speeds are discrete.
    steps = int(np.ceil(2*seconds/dt))
    first_pose = poses[0][0]
    linear = np.linalg.norm(first_pose[:3,3]-scene.pose[:3,3])
    angle = Rotation.from_matrix(scene.pose[:3,:3].T@first_pose[:3,:3]).magnitude()
    h = dt/scene.preparation_seconds
    prep_last_rate = (q0-np.asarray(prep["start_rad"])) * (h**3*(10-15*h+6*h*h))/dt
    task_first_rate = (q_next-q_task)/(steps**2*dt)
    seam = dict(max_joint_gap_rad=joint_gap,
                planned_last_step_peak_rad_s=float(np.max(abs(prep_last_rate))),
                planned_first_step_peak_rad_s=float(np.max(abs(task_first_rate))),
                planned_step_rate_change_rad_s=float(np.max(abs(task_first_rate-prep_last_rate))),
                first_wrist_step_mm_s=float(1000*linear/(steps**2*dt)),
                first_wrist_step_rad_s=float(angle/(steps**2*dt)),
                original_first_wrist_speed_mm_s=float(1000*linear/(np.ceil(seconds/dt)*dt)),
                start_task_at_s=float(state.time), prep_duration_s=scene.preparation_seconds)
    if joint_gap > 1e-10:
        raise ValueError("Mismatch at first task waypoint")
    errors = {}
    for action in ("next","next","close","next","next","next","open","next","settle"):
        scene.apply(action)
        if scene.last in ("lift","transfer"):
            errors[scene.last] = float(1000*np.linalg.norm(state.site("right_tip").xpos-case["target_m"]))
    trial = dict(history=scene.history, passed=scene.history[-1]["seated" if yaw is None else "placed"], physics_ran=True)
    # MuJoCo may reset its clock after an unstable step while retaining MjData identity.
    prep_clock_ok = abs(seam["start_task_at_s"] - (.4 + scene.preparation_seconds)) < dt/2
    stage_times = [seam["start_task_at_s"], *(s["time_s"] for s in scene.history)]
    clock_ok = bool(prep_clock_ok and np.all(np.diff(stage_times) > 0))
    passed = clock_ok and scene.data is state and score_trial(trial) and max(errors.values()) <= 3
    return dict(passed=passed, seam=seam, marker=case["marker"], object=scene.object_name, yaw_deg=yaw,
          placement_xy_mm_yaw_deg=object_placement, pose_after_preparation=pickup_pose,
          ports_m=scene.baseline["ports_m"], baseline_file=baseline.relative_to(ROOT).as_posix(),
          target_m=case["target_m"], marker_errors_mm=errors, history=scene.history,
          one_physics_state=scene.data is state, clock_check_passed=clock_ok, task_plan_sha256=scene.baseline["sha256"])


def main():
    folder, prep, case, baseline = inputs()
    result = run(prep, case, baseline)
    write(folder/"prepared_ring.json", result)
    if not result["passed"]:
        raise RuntimeError("Joined replay failed")


if __name__ == "__main__":
    main()

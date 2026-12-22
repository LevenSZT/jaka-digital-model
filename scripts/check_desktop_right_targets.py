"""Replay virtual transport while the right tip tracks a fixed world-space marker."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_desktop_port_shift import OUTPUT as SOURCE, score_trial
from scripts.compare_desktop_ports import write
from scripts.check_moving_right_ring import audit
from scripts.desktop_ring import DesktopRing

OUT = SOURCE.with_name("desktop_world_targets")
# Same two markers for both perturbed candidates, fixed before the comparison.
MARKERS = {"near": [-.670, .054, -.353], "lateral": [-.680, .043, -.351]}


def evaluate(job, *, markers=MARKERS, output=OUT, geometry_only=False, layout="nominal", right_start=None):
    pair, marker = job
    source = SOURCE / pair / f"{layout}_16mm"
    folder = output / pair / marker
    baseline = json.loads((source / "baseline.json").read_bytes())
    plan = json.loads((source / "plan.json").read_bytes())
    row, = plan["results"]
    if right_start is not None:
        row["right_park_q_rad"] = right_start
    goal = np.array(markers[marker])
    result = dict(pair=pair, marker=marker, target_m=goal.tolist(), failure=None, trials=[])
    try:
        samples = audit(plan, row, 0, right_target_m=goal)
    except ValueError as exc:
        result["failure"] = str(exc)
        return result
    result.update(min_gap_mm=min(s["gap_m"] for s in samples)*1000,
                  max_angle_deg=max(s["right_angle_deg"] for s in samples),
                  max_rcm_mm=max(max(s["left_rcm_m"],s["right_rcm_m"]) for s in samples)*1000,
                  transfer_error_mm=max(s["right_tip_error_m"] for s in samples if s["stage"]=="transfer")*1000)
    plan.update(scope="Left virtual tabletop transport and synchronous right world marker.", right_target_m=goal.tolist())
    write(folder/"plan.json", plan)
    baseline["layouts"] = {layout:(folder/"plan.json").relative_to(ROOT).as_posix()}
    write(folder/"baseline.json", baseline)
    if not geometry_only:
        result["trials"] = replay(folder, layout, goal)
    return result


def replay(folder, layout, goal):
    trials = []
    for yaw in (None, 0, -20, 20):
        scene = DesktopRing(layout, yaw, baseline_file=folder/"baseline.json")
        marker_errors = {}
        for action in ("next","next","close","next","next","next","open","next","settle"):
            scene.apply(action)
            if scene.last in ("lift","transfer"):
                marker_errors[scene.last] = float(np.linalg.norm(scene.data.site("right_tip").xpos-goal)*1000)
        final = scene.history[-1]
        trial = dict(task=scene.object_name, yaw_deg=yaw, history=scene.history, physics_ran=True,
                     passed=final["seated"] if yaw is None else final["placed"], marker_errors_mm=marker_errors)
        trial["passed"] = score_trial(trial) and max(marker_errors.values()) <= 3
        trials.append(trial)
    return trials


def main():
    jobs = [(f"right_{port}_opposed_y7", marker) for port in (4,7) for marker in MARKERS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(evaluate, jobs))
    write(OUT/"comparison.json", dict(markers_m=MARKERS, layout="nominal", joint_sampling_deg=1,
          orientation_limit_deg=3, clearance_mm=2, target_tolerance_mm=3, planned_tasks_per_marker=4,
          source=SOURCE.relative_to(ROOT).as_posix(), results=results))
    for row in results:
        print(row["pair"], row["marker"], row["failure"], sum(t["passed"] for t in row["trials"]), flush=True)


if __name__ == "__main__":
    main()

"""Paired offline test of measured pickup-point correction with a stationary fixture."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_prepared_ring import inputs, run
from scripts.check_ring_approach import ApproachStudy
from scripts.check_left_ring_task import RING_RADIUS
from scripts.check_moving_right_ring import audit
from scripts.compare_desktop_ports import write


def pickup_delta(reference, measured, grip):
    def rotation(pose):
        return Rotation.from_quat(np.asarray(pose)[[4,5,6,3]])
    local = rotation(reference).inv().apply(grip - reference[:3])
    return np.asarray(measured[:3]) + rotation(measured).apply(local) - grip


def evaluate(job, *, arc_geometry=False, observe_step=None):
    old, reference, prep, case, baseline, out = job
    label, yaw = old["label"], old["yaw_deg"]
    result = dict(label=label, yaw_deg=yaw, before=old["passed"], passed=False,
                  geometry_failure=None, replay=None)
    if label != "center":
        manifest = json.loads(baseline.read_bytes())
        plan = json.loads((ROOT/manifest["layouts"]["long_transfer"]).read_bytes())
        row, = plan["results"]
        approach = ApproachStudy(plan,row)
        task = approach.task
        grip = task.ring + RING_RADIUS * task.radial
        delta = pickup_delta(reference,old["pose_after_preparation"],grip)
        result["pickup_shift_mm"] = (1000*delta).tolist()
        # Move the planned grip target and its geometric ring proxy only.
        # The fixture, physical object placement, release target and ports stay fixed.
        task.ring = task.ring + delta
        setup = None
        if arc_geometry:
            from functools import partial
            from scripts.arc_contact_audit import install_geometry
            setup = partial(install_geometry, plan=plan, state=approach.study.state, yaw=yaw,
                            measured=old["pose_after_preparation"], anchor=task.ring.copy())
            setup(task)
        stages = task.run(np.array(row["start_q_rad"]))
        failed = next((s for s in stages if not s["passed"]), None)
        if failed:
            result["geometry_failure"] = [failed["stage"], *failed["failures"]]
            if arc_geometry and failed["stage"] == "start":
                _, pairs, contacts = task.object.in_collision_other(task.fixture, return_names=True, return_data=True)
                result["initial_fixture_pairs"] = sorted([list(pair) for pair in pairs])
                result["max_reported_penetration_mm"] = max((1000*c.depth for c in contacts), default=None)
            return result
        row["stages"] = stages
        try:
            samples = audit(plan,row,0,right_target_m=np.array(case["target_m"]),object_setup=setup)
        except ValueError as exc:
            result["geometry_failure"] = [str(exc)]
            return result
        result["min_gap_mm"] = 1000*min(s["gap_m"] for s in samples)
        dest = out/f"{yaw}_{label.replace(' ','_')}"
        write(dest/"plan.json", plan)
        manifest["layouts"]["long_transfer"] = (dest/"plan.json").relative_to(ROOT).as_posix()
        baseline = dest/"baseline.json"
        write(baseline,manifest)
    replay = run(prep,case,baseline,yaw,object_placement=old["placement_xy_mm_yaw_deg"],observe_step=observe_step)
    np.testing.assert_allclose(replay["pose_after_preparation"],old["pose_after_preparation"],atol=1e-7,rtol=0)
    result.update(replay=replay,passed=replay["passed"])
    return result


def main():
    folder, prep, case, baseline = inputs()
    rows = json.loads((folder/"placement/comparison.json").read_bytes())["trials"]
    references = {r["yaw_deg"]:r["pose_after_preparation"] for r in rows if r["label"]=="center"}
    out = folder/"pickup_correction"
    jobs = [(r,references[r["yaw_deg"]],prep,case,baseline,out) for r in rows
            if r["first_failed_check"]=="close" or r["label"]=="center"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(evaluate,jobs))
    write(out/"comparison.json", dict(source="placement/comparison.json",results=results))
    for r in results:
        print(r["yaw_deg"],r["label"],r["passed"],r["geometry_failure"])


if __name__=="__main__":
    main()

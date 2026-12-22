"""Validate a true-jaw ring task at the selected bilateral RCMs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_left_ring_task import (
    ANGLE_TOLERANCE, POSITION_TOLERANCE, RING_RADIUS, RING_TUBE, RingTask,
)
from scripts.compare_dual_rcm import PortStudy
from scripts.compute_left_workspace import WorkspaceScan
from pico_teleop.sim.official_urdf_state import official_arm_state_to_json

SOURCE = ROOT / "outputs/workspace/dual_rcm/left_refinement_validation.json"


class BilateralRingTask(RingTask):
    def __init__(self, scan, ring, peg, ports, release_height):
        super().__init__(scan, ring, peg, ports[0],release_height=release_height)
        scan.collision.set_port(ports[0],scan.center,scan.radii,scan.rotation,.020,
                                additional_ports=[ports[1]])
        self.minimum_gap = None

    def check(self, q, opening, ring_center, allow_jaws):
        error, contacts, failures = super().check(q,opening,ring_center,allow_jaws)
        if not failures:
            gap = self.scan.collision.left.min_distance_other(self.scan.collision.other)
            self.minimum_gap = gap if self.minimum_gap is None else min(self.minimum_gap,gap)
            if gap < .002:
                failures.append("inter_arm_clearance")
        return error,contacts,failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/workspace/dual_rcm/ring")
    parser.add_argument("--layout", default="nominal",choices=("nominal","shift"))
    parser.add_argument("--release-mm",type=float,default=16.)
    args = parser.parse_args()
    if not 2 < args.release_mm < 35:
        parser.error("Release height must be between 2 and 35 mm above the platform")
    selection = json.loads(SOURCE.read_text(encoding="utf-8"))
    ports = np.array(selection["ports_m"])
    study = PortStudy()
    study.set_ports(ports)
    base = np.array(selection["start_q_rad"])
    for name,q,port in zip(("left","right"),base,ports):
        error,_ = study.kinematics(name,q,port)
        if error:
            raise RuntimeError(f"Invalid selected {name} starting pose: {error}")
        study.move_meshes(name,q)
    initial_collision = study.collision(("left","right"))
    if initial_collision:
        raise RuntimeError(f"Selected starting pose is in collision: {initial_collision}")
    # Begin the left task at the selected start. Search a fixed right parking
    # configuration through a checked bilateral path from the selected pair.
    ring = np.array([-.710,0.,-.360])
    peg = np.array([-.755,.045,-.360])
    if args.layout == "shift":
        ring += [0.,-.010,0.]
        peg += [0.,-.010,0.]
    wrist = study.config["arms"]["left"]["instrument"]["q"].copy()
    left_tip = study.geometry("left",base[0])["tip"]
    park_origin = study.geometry("right",base[1])["tip"]
    scan = WorkspaceScan(study.state,SimpleNamespace(step_mm=40,tip_tolerance_mm=3,rcm_tolerance_mm=3,
        waypoint_step_mm=6,path_step_deg=1,collision_clearance_mm=0,port_radius_mm=20,ik_max_iters=240))
    task = BilateralRingTask(scan,ring,peg,ports,args.release_mm/1000)
    results = []
    for offset in ([0,0,0],[0,35,15],[35,35,15],[0,55,20],[35,55,20],[50,45,30]):
        study.config["arms"]["left"]["instrument"].update(q=wrist.copy(),gripper_opening=1.)
        parking = park_origin+np.array(offset)/1000
        failed,park_checks,park_path = study.connect(base,[np.array([left_tip,parking])],ports,
                                                     .002,1,.006)
        record = dict(name="dual_rcm_ring",rcm_m=ports[0].tolist(),right_rcm_m=ports[1].tolist(),
                      park_offset_mm=offset,park_failure=failed,park_checks=park_checks,passed=False)
        results.append(record)
        if failed:
            print("park",offset,failed,flush=True)
            continue
        parked = np.array(park_path[-1])
        right = official_arm_state_to_json("right",study.config,study.models["right"],parked[1])
        for part in right["meshes"]:
            if part["visual_mesh"] or part["collision_mesh"]:
                scan.collision.other.set_transform("right/"+part["link"],np.asarray(part["transform"]))
        clashes = set()
        for i, goal in enumerate(park_path):
            previous = park_path[max(0,i-1)]
            count = max(1,int(np.ceil(np.max(np.abs(np.array(goal)-previous))/np.deg2rad(1))))
            for between in np.linspace(previous,goal,count+1)[1:]:
                for arm, angles in zip(("left","right"),between):
                    study.move_meshes(arm,angles)
                    if study.managers[arm].in_collision_other(task.fixture):
                        clashes.add(arm+"_fixture_during_parking")
        if clashes:
            record["stages"] = [dict(stage="fixture",passed=False,failures=sorted(clashes))]
            print(offset,sorted(clashes),flush=True)
            continue
        start = np.r_[parked[0],wrist]
        task.minimum_gap = None
        task.fixture_contact_pairs.clear()
        stages = task.run(start)
        record.update(park_waypoints_rad=park_path,right_park_q_rad=parked[1].tolist(),start_q_rad=start.tolist(),
                      grip_point_in_distal_link_m=task.grip_local.tolist(),stages=stages,
                      left_fixture_collision_pairs=sorted(task.fixture_contact_pairs),
                      minimum_moving_arm_to_other_mesh_m=task.minimum_gap,
                      passed=len(stages)==8 and all(s["passed"] for s in stages))
        print(offset,[(s["stage"],s["failures"]) for s in stages],flush=True)
        if record["passed"]:
            break
    args.output_dir.mkdir(parents=True,exist_ok=True)
    report = dict(scope="Dual-port positioning plus left pose-constrained geometric ring task."
                 " The right arm stays parked during manipulation.",
                 layout=args.layout,release_height_m=args.release_mm/1000,
                 ring_center_m=ring.tolist(),peg_base_m=[*peg[:2],task.table_z],
                 platform_top_z_m=task.table_z,peg_height_m=.036,peg_radius_m=.004,
                 ring_major_radius_m=RING_RADIUS,ring_tube_radius_m=RING_TUBE,
                 grip_position_tolerance_m=POSITION_TOLERANCE,
                 grip_orientation_tolerance_deg=float(np.rad2deg(ANGLE_TOLERANCE)),
                 joint_sample_step_deg=1,minimum_arm_gap_m=.002,
                 results=results)
    (args.output_dir/"ring_plan.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    main()

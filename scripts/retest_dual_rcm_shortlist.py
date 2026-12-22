"""Retest both shortlisted port pairs under identical registration shifts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.compare_dual_rcm import ARMS, PortStudy, evaluate

OUT = ROOT/"outputs/workspace/dual_rcm"
CASES = [(0,-1,0)] + list(product(range(2),(1,2),(-5,-2,2,5)))


def retest(job):
    candidate, (arm,axis,shift) = job
    study = PortStudy()
    ports = np.array(candidate["ports_m"])
    start = np.array(candidate["start_q_rad"])
    targets = [np.array(row["targets_m"]) for row in candidate["samples"]]
    actual = 0.
    if shift:
        displaced = ports[arm] + np.eye(3)[axis]*shift/1000
        new_port = study.surface(study.local(displaced))
        actual = float(np.linalg.norm(new_port-ports[arm])*1000)
        tip = study.geometry(ARMS[arm],start[arm])["tip"]
        solved = study.solve(ARMS[arm],start[arm],tip,new_port,96)
        ports[arm] = new_port
        start[arm] = solved.q
        if not solved.success:
            return dict(arm=ARMS[arm],axis="xyz"[axis],shift_mm=shift,actual_mm=actual,
                        passed=0,total=len(targets),start_failure="ik",samples=[])
    result = evaluate(study,dict(ports_m=ports,start_q_rad=start),targets,.002,1,
                      retreat=True,waypoint_step=.006)
    return dict(arm=ARMS[arm] if shift else None,axis="xyz"[axis] if shift else None,
                shift_mm=shift,actual_mm=actual,ports_m=ports.tolist(),start_q_rad=start.tolist(),**result)


def visibility(candidate, nominal):
    study = PortStudy()
    study.set_ports(np.array(candidate["ports_m"]))
    scope = study.endoscope
    return {
        "vertical_fov_deg": scope["vertical_fov_deg"],
        "eyes_world_m": [scope["left_camera"],scope["right_camera"]],
        "eye_ellipsoid_values": [
            float(study.local(np.asarray(scope[eye])) @ study.local(np.asarray(scope[eye])))
            for eye in ("left_camera","right_camera")
        ],
        "model": "Circular 70-degree nominal field cone; narrow segment per eye; nominal goal samples only.",
        "targets": [
            view_row(study,row) for row in nominal["samples"] if row["failure"] is None
        ],
    }


def view_row(study, row):
    index = row["goal_waypoint_indices"][0]
    q = row["path_waypoints_rad"][index]
    for arm, angles in zip(ARMS,q):
        study.move_meshes(arm,angles)
    return dict(targets_m=row["targets_m"],tips=[
        study.view_status(study.geometry(arm,angles)["tip"]) for arm,angles in zip(ARMS,q)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--port",type=int,choices=(4,7),required=True)
    parser.add_argument("--visibility-only",action="store_true")
    args = parser.parse_args()
    candidates = json.loads((OUT/"refined_paths.json").read_text(encoding="utf-8"))["pairs"]
    port, pose = args.port-1, int(args.port==7)
    selected = next(p for p in candidates if (p["right"],p["right_seed"])==(port,pose))
    if args.visibility_only:
        case = retest((selected,CASES[0]))
        report = visibility(selected,case)
        (OUT/f"visibility_port_{args.port}.json").write_text(
            json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        print(Counter(tuple(eye) for row in report["targets"] for eye in row["tips"]))
        return
    scenarios = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(retest,[(selected,case) for case in CASES]):
            scenarios.append(row)
            print(args.port,row["arm"],row["axis"],row["shift_mm"],row["passed"],flush=True)
    print(Counter(row["passed"] for row in scenarios))
    (OUT/f"robustness_port_{args.port}.json").write_text(json.dumps(
        dict(port=args.port,pose=pose+1,ports_m=selected["ports_m"],scenarios=scenarios),
        indent=2,allow_nan=False),encoding="utf-8")
    print("Completed",args.port,flush=True)


if __name__=="__main__":
    main()

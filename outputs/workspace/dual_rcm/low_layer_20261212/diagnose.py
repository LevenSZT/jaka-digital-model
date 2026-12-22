"""Lower bound on right-flange rotation and the actual nominal IK trace."""
from pathlib import Path
import sys
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
OUT = Path(__file__).resolve().parent
DATA = OUT.parent
HOLDOUT = DATA/"world_holdout_20261212"
sys.path.insert(0,str(HOLDOUT))
from run_holdout import read, write, source, replay
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.check_moving_right_ring import insertion
from scripts.compare_dual_rcm import PortStudy

PAIR = "refined_left_right_7"
SPEC = read(HOLDOUT/"protocol.json")


def angle_deg(initial, current):
    return float(np.rad2deg(Rotation.from_matrix(initial.T @ current).magnitude()))


def diagnose():
    study = PortStudy()
    results = []
    for suffix in ("4","7"):
        record = SPEC["starts"][suffix]
        port = np.array(record["ports_m"][1])
        start = np.array(record["start_q_rad"][1])
        home = study.geometry("right",start)
        axis = home["shaft_direction"]
        transverse = np.eye(3)-np.outer(axis,axis)
        offset = transverse @ (home["tip"]-home["shaft_point"])
        for name, xyz in SPEC["targets_mm"].items():
            target = np.array(xyz)/1000
            # Express target-minus-port in the home flange frame. Rotation can move
            # this vector by at most 2 |target-port| sin(angle/2). The two position
            # residuals contribute at most sqrt(2) times their joint norm.
            mismatch = np.linalg.norm(transverse@(target-port)-offset)
            required = max(0., mismatch - np.sqrt(2)*.00075)
            lower = np.rad2deg(2*np.arcsin(required/(2*np.linalg.norm(target-port))))
            q = start.copy()
            trace = []
            for i in range(1,10):
                goal = home["tip"] + insertion("lift",i/9)*(target-home["tip"])
                solved = study.solve("right",q,goal,port,96)
                if not solved.success:
                    raise ValueError((suffix,name,i,"IK"))
                q = solved.q
                geometry = study.geometry("right",q)
                trace.append(dict(waypoint=i,angle_deg=angle_deg(home["link6"][:3,:3],geometry["link6"][:3,:3]),
                                  residual_mm=1000*solved.residual_norm))
            assert trace[-1]["angle_deg"]>=lower-1e-7
            old = read(HOLDOUT/f"refined_left_right_{suffix}"/name/"result.json")
            results.append(dict(port=suffix,target=name,xyz_mm=xyz,lower_deg=lower,
                                first_failure=old["failure"],lift=trace))
            print(suffix,name,round(lower,3),round(trace[-1]["angle_deg"],3),flush=True)
    write(OUT/"low_diagnostic.json",results)


if __name__=="__main__":
    diagnose()

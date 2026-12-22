"""Try alternative approach waypoints for a failed dual-arm trajectory."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_dual_rcm import ARMS, PortStudy, retry_approach

OUT = ROOT / "outputs/workspace/dual_rcm"


def main():
    base = json.loads((OUT/"joint_port_perturbation.json").read_text(encoding="utf-8"))
    case = next(row for row in base["rows"]
                if row["candidate"] == "refined_left" and row["scenario"] == "diagonal")
    target = np.array(next(sample["targets_m"] for sample in case["samples"] if sample["failure"]))
    ports = np.array(case["ports_m"])
    start = np.array(case["start_q_rad"])
    study = PortStudy()
    study.set_ports(ports)
    origin = np.array([study.geometry(name,q)["tip"] for name,q in zip(ARMS,start)])
    followup = target.copy()
    followup[0,2] += .012
    followup[1,0] += .012
    attempts = retry_approach(study,start,[target,followup,origin],ports,.002,1,.006)
    for attempt in attempts:
        print(attempt["left_midpoint_offset_mm"],attempt["failure"],flush=True)
    report = dict(ports_m=ports.tolist(),start_q_rad=start.tolist(),targets_m=target.tolist(),attempts=attempts)
    (OUT/"diagonal_replanned.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    main()

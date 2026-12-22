"""Search near the shortlisted left port and retest identical two-arm tasks."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.compare_dual_rcm import PortStudy
from scripts.retest_dual_rcm_shortlist import CASES, OUT, retest

OFFSETS = ((0,0),(-4,0),(0,-4),(-4,-4),(-7,-4))
SCREEN = ((0,-1,0),(0,1,5),(0,2,5))


def shifted(task):
    base,offset = task
    study = PortStudy()
    ports = np.array(base["ports_m"])
    start = np.array(base["start_q_rad"])
    if offset != (0,0):
        ports[0] = study.surface(study.local(ports[0]+np.array([0,*offset])/1000))
        target = study.geometry("left",start[0])["tip"]
        solved = study.solve("left",start[0],target,ports[0],96)
        if not solved.success:
            return dict(offset_yz_mm=offset,passed=0,results=[],failure="start_ik")
        start[0] = solved.q
    candidate = dict(ports_m=ports.tolist(),start_q_rad=start.tolist(),samples=base["samples"])
    results = [retest((candidate,case)) for case in SCREEN]
    print("screen",offset,[r["passed"] for r in results],flush=True)
    return dict(offset_yz_mm=offset,candidate=candidate,passed=sum(r["passed"] for r in results),results=results)


def main():
    base = next(p for p in json.loads((OUT/"refined_paths.json").read_text(encoding="utf-8"))["pairs"]
                if p["right"]==6 and p["right_seed"]==1)
    with ProcessPoolExecutor(max_workers=5) as pool:
        records = list(pool.map(shifted,[(base,offset) for offset in OFFSETS]))
        (OUT/"left_refinement_screen.json").write_text(json.dumps(records,indent=2,allow_nan=False),encoding="utf-8")
        winner = max((r for r in records if "candidate" in r),key=lambda r:r["passed"])
        if winner["offset_yz_mm"]==(0,0):
            return
        results = list(winner["results"])
        nominal = winner["candidate"]
        for row in pool.map(retest,[(nominal,case) for case in CASES if case not in SCREEN]):
            results.append(row)
            print("confirm",row.get("arm"),row.get("axis"),row["shift_mm"],row["passed"],flush=True)
        (OUT/"left_refinement_validation.json").write_text(json.dumps(dict(
            offset_yz_mm=winner["offset_yz_mm"],ports_m=nominal["ports_m"],
            start_q_rad=nominal["start_q_rad"],passed=sum(r["passed"] for r in results),
            total=sum(r["total"] for r in results),scenarios=results),indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()

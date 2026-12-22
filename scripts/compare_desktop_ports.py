"""Compare archived port/posture pairs in matched virtual tabletop tasks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.desktop_ring import DesktopRing
from scripts.check_ring_approach import ApproachStudy, DATA, summary
from scripts.check_moving_right_ring import audit

OUT = DATA/"desktop_pair_comparison"
SOURCE = DATA/"joint_port_perturbation_factorial_retry.json"
# Fixed before comparison. XY offsets in mm from the nominal pickup and destination.
HOLDOUT = {"offset_x": ((15, -5), (12, -12)),
           "diagonal": ((-12, 12), (2, 18)),
           "long_transfer": ((12, 5), (-14, 8))}


def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(path)


def run_condition(job, output=None):
    pair, layout, release, ports, starts = job
    if output is None:
        output = OUT.with_name("desktop_pair_holdout") if layout in HOLDOUT else OUT
    folder = output/pair/f"{layout}_{release}mm"
    template = DATA/("ring_shift_29mm" if layout=="shift" else "ring_16mm")/"ring_plan.json"
    plan = json.loads(template.read_bytes())
    original = next(r for r in plan.pop("results") if r["passed"])
    plan.update(layout=layout,release_height_m=release/1000,start_candidate="wrist_plus")
    if layout in HOLDOUT:
        for field,offset in zip(("ring_center_m","peg_base_m"),HOLDOUT[layout]):
            plan[field][:2] = (np.array(plan[field][:2])+np.array(offset)/1000).tolist()
    row = dict(rcm_m=ports[0],right_rcm_m=ports[1],right_park_q_rad=starts[1],
               start_q_rad=starts[0]+original["start_q_rad"][6:])
    study = ApproachStudy(plan,row)
    q, samples, setup, failures = study.compare(None,"wrist_plus")
    result = dict(pair=pair,layout=layout,release_mm=release,ports_m=ports,
                  archived_start_rad=starts,ring_center_m=plan["ring_center_m"],peg_base_m=plan["peg_base_m"],
                  failures=failures,trials=[])
    if failures:
        result["approach_failure_samples"] = [s for s in setup + samples if s["failures"]][:5]
    if not failures:
        result.update(approach=summary(samples),setup=summary(setup))
        stages = study.task.run(q)
        row.update(start_q_rad=q.tolist(),stages=stages,name="moving_right_ring",passed=False)
        if len(stages)!=8 or not all(s["passed"] for s in stages):
            failures.extend([stages[-1]["stage"]+"/"+e for e in stages[-1]["failures"]])
        else:
            try:
                path_samples = audit(plan,row,.016)
            except ValueError as exc:
                failures.append(str(exc))
            else:
                result.update(min_arm_gap_mm=min(s["gap_m"] for s in path_samples)*1000,
                              max_rcm_mm=max(max(s["left_rcm_m"],s["right_rcm_m"]) for s in path_samples)*1000)
                row["passed"] = True
                plan.update(results=[row],scope="Matched tabletop port comparison, sampled bilateral path.")
                write(folder/"plan.json",plan)
                write(folder/"selection.json",{"ports_m":ports})
                write(folder/"baseline.json",dict(label=pair,frame="world",units="m",start_candidate="wrist_plus",
                      selection=(folder/"selection.json").relative_to(ROOT).as_posix(),
                      layouts={layout:(folder/"plan.json").relative_to(ROOT).as_posix()}))
    objects = ([None,0,-20,20] if layout!="shift" else [None] if release==29 else [0,-20,20])
    for yaw in objects:
        trial = dict(task="ring" if yaw is None else "needle",yaw_deg=yaw,passed=False,
                     physics_ran=not failures)
        if not failures:
            scene = DesktopRing(layout,yaw,baseline_file=folder/"baseline.json")
            for action in ("next","next","close","next","next","next","open","next","settle"):
                scene.apply(action)
            final = scene.metrics()
            lift = next(s for s in scene.history if s["last"]=="lift")
            trial.update(passed=final["seated"] if yaw is None else final["placed"],
                         lift_mm=lift["lift_mm"],history=scene.history)
        result["trials"].append(trial)
    write(folder/"result.json",result)
    print(pair,layout,release,sum(t["passed"] for t in result["trials"]),failures,flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--holdout",action="store_true",help="Evaluate the three fixed unseen tabletop layouts.")
    args=parser.parse_args()
    source=json.loads(SOURCE.read_bytes())
    layouts = [(name,16) for name in HOLDOUT] if args.holdout else [("nominal",16),("shift",29),("shift",16)]
    jobs=[(pair,layout,height,ports,source["candidate_starts_rad"][pair])
          for pair,ports in source["candidates"].items()
          for layout,height in layouts]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(run_condition,jobs))
    scores={}
    for pair in source["candidates"]:
        conditions=[c for c in results if c["pair"]==pair]
        trials=[t for c in conditions for t in c["trials"]]
        scores[pair]={name:sum(t["passed"] for t in trials if t["task"]==name) for name in ("needle","ring")}
        scores[pair]["trajectory_passed"]=source["summary"][pair]["passed"]
    output = OUT.with_name("desktop_pair_holdout") if args.holdout else OUT
    write(output/"comparison.json",dict(scores=scores,ring_cases=3 if args.holdout else 2,
          needle_cases=9 if args.holdout else 6,trajectory_cases=30,
          offsets_xy_mm=HOLDOUT if args.holdout else None,
          score_rule="Geometric failures count as failed tasks. Task and perturbation totals reported separately.",
          conditions=results))
    print(json.dumps(scores,indent=2))


if __name__=="__main__":
    main()

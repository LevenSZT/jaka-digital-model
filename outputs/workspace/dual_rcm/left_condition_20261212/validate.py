"""Join the corrected transition to the approach and replay each complete long transfer."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from probe import BASE, HERE, read, write, np
from diagnose import SPEC, replay, PortStudy
from frame_check import frames
from run_holdout import digest
import audit_paths

PAIRS=("refined_left_right_4","refined_left_right_7")
DT=.060
OFFSET=50


def prepare(pair,name):
    origin=BASE/pair/name/"slower"
    dest=HERE/pair/name
    plan=read(origin/"plan.json")
    manifest=read(origin/"baseline.json")
    before=read(HERE/f"corrected_{OFFSET}.json")
    after=read(HERE/f"approach_{OFFSET}.json")
    assert not before["summary"]["failures"] and not after["summary"]["failures"]
    assert before["points"][-1]==after["points"][0]
    path=before["points"]+after["points"][1:]
    row,=plan["results"]
    first=row["stages"][0]
    assert path[0]==row["start_q_rad"] and path[-1]==row["stages"][1]["path_waypoints_rad"][0]
    assert first["stage"]=="approach" and first["opening"]==1.
    assert all(q==row["right_park_q_rad"] for q in first["right_path_rad"])
    first.update(path_waypoints_rad=path,waypoint_seconds=DT,right_path_rad=[row["right_park_q_rad"]]*len(path),
                 via_index=len(before["points"])-1,via_offset_mm=OFFSET)
    checks=before["records"]+after["records"]
    first.update(path_max_rcm_error_m=max(r["rcm_mm"] for r in checks)/1000,
                 max_path_position_error_m=max(r["grip_mm"] for r in checks)/1000,
                 max_path_orientation_deg=max(r["angle_deg"] for r in checks))
    for key in ("waypoint_angle_error_deg","waypoint_position_error_m"):
        first.pop(key,None)
    plan["scope"]="Two approach segments with a via pose, then the saved long transfer."
    manifest["layouts"]={"long_transfer":(dest/"plan.json").relative_to(HERE.parents[3]).as_posix()}
    write(dest/"plan.json",plan)
    write(dest/"baseline.json",manifest)
    return row["stages"][:3]


def check_prefix(pair):
    blocks=[prepare(pair,name) for name in SPEC["targets_mm"]]
    assert all(b==blocks[0] for b in blocks)
    audit_paths.OUT=HERE
    audit_paths.audit(pair,"T01",common=True)
    samples=read(HERE/pair/"prefix.json")
    failures=[r for r in samples if r["failures"]]
    if failures:
        raise ValueError(failures[0])
    print(pair,len(samples),"prefix samples passed",flush=True)


def check_path(job):
    pair,name=job
    folder=HERE/pair/name
    plan=read(folder/"plan.json")
    old=read(BASE/pair/name/"slower/plan.json")
    assert old["results"][0]["stages"][1:]==plan["results"][0]["stages"][1:]
    assert plan["right_target_m"]==old["right_target_m"]
    trace=read(HERE/pair/"prefix.json")+read(BASE/pair/name/"trace.json")
    assert not any(r["failures"] for r in trace)
    check=frames(PortStudy(),plan)
    if check["jumps"]:
        raise ValueError(check["jumps"][0])
    trials=[replay(folder/"baseline.json",yaw,np.array(plan["right_target_m"])) for yaw in (None,0)]
    result=dict(pair=pair,name=name,hash=digest(folder/"plan.json"),frames=check,
                min_gap_mm=min(r["gap_mm"] for r in trace),max_rcm_mm=max(max(r["left_rcm_mm"],r["right_rcm_mm"]) for r in trace),
                min_task_ratio=min(r["left_task"] for r in trace),
                min_after_via=min(r["left_task"] for r in trace if r["stage"]!="approach" or r["waypoint"]>25),
                peak_speed_fraction=max(r["arm_speed_ratio"] for r in trace),
                trials=trials,passed=all(t["passed"] for t in trials))
    write(folder/"result.json",result)
    print(pair,name,result["passed"],flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(check_prefix,PAIRS))
        jobs=[pool.submit(check_path,(pair,name)) for name,pair in product(SPEC["targets_mm"],PAIRS)]
        for job in as_completed(jobs):
            job.result()

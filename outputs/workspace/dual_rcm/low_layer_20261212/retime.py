"""Check the longer approach at 12 Hz and replay both free bodies for every path."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from frame_check import frames
from diagnose import OUT, DATA, SPEC, read, write, replay, PortStudy
import numpy as np


def retime(pair,name):
    folder=OUT/pair/name
    geometry=read(folder/"result.json")
    assert geometry["failed"]==0
    dest=folder/"slower"
    plan=read(folder/"plan.json")
    approach=plan["results"][0]["stages"][0]
    assert approach["stage"]=="approach" and approach["waypoint_seconds"]==.06
    approach["waypoint_seconds"]=.075
    check=frames(PortStudy(),plan)
    if check["jumps"]:
        raise ValueError((pair,name,check["jumps"]))
    baseline=read(folder/"baseline.json")
    baseline["layouts"]["long_transfer"]=(dest/"plan.json").relative_to(DATA.parents[2]).as_posix()
    write(dest/"plan.json",plan)
    write(dest/"baseline.json",baseline)
    target=np.array(plan["right_target_m"])
    trials=[replay(dest/"baseline.json",yaw,target) for yaw in (None,0)]
    result=dict(name=name,pair=pair,frames=check,trials=trials,passed=all(t["passed"] for t in trials))
    write(dest/"result.json",result)
    return result


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        jobs=[pool.submit(retime,"refined_left_right_"+suffix,name)
              for name in SPEC["targets_mm"] for suffix in ("4","7")]
        for job in as_completed(jobs):
            result=job.result()
            print(result["pair"],result["name"],result["passed"],flush=True)

"""Sensitivity of the refined-left geometry comparison to symmetric right IK seeds."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from run_holdout import DATA, OUT, audit, read, source, write, protocol
import numpy as np


def check(job):
    pair, name, seed = job
    spec=read(OUT/"protocol.json")
    target=np.array(spec["targets_mm"][name])/1000
    archive=read(DATA/"matched_right_postures.json")
    start=archive["starts"][f"{pair}_seed_{seed}"]
    plan=read(source(pair)/"plan.json")
    row,=plan["results"]
    assert not start["start_failure"] and row["right_rcm_m"]==start["ports_m"][1]
    row["right_park_q_rad"]=start["start_q_rad"][1]
    result=dict(pair=pair,name=name,seed=seed,seed_offset_rad=archive["seed_offsets_rad"][seed-1],
                failure=None, reused=seed==3)
    if seed==3:
        record=read(OUT/pair/name/"result.json")
        result["failure"]=record["failure"]
        result["max_angle_deg"]=record.get("max_angle_deg")
        return result
    try:
        samples=audit(plan,row,0,right_target_m=target)
    except ValueError as exc:
        if "gap=" not in str(exc) and "IK did not converge" not in str(exc):
            raise
        result["failure"]=str(exc)
    else:
        result.update(max_angle_deg=max(s["right_angle_deg"] for s in samples),
                      min_gap_mm=1000*min(s["gap_m"] for s in samples),
                      max_rcm_mm=1000*max(max(s["left_rcm_m"],s["right_rcm_m"]) for s in samples))
    return result


if __name__=="__main__":
    spec=read(OUT/"protocol.json")
    assert spec==protocol()
    pairs=[p for p in spec["pairs"] if p.startswith("refined")]
    archive=read(DATA/"matched_right_postures.json")
    seeds=(2,3,4)
    for seed in seeds:
        a,b=[archive["starts"][f"{p}_seed_{seed}"] for p in pairs]
        assert a["seed_rad"]==b["seed_rad"]
    rows=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for result in pool.map(check,product(pairs,spec["targets_mm"],(2,4))):
            rows.append(result)
            if len(rows)%12==0:
                print(len(rows),"/48 additional paths",flush=True)
    rows.extend(check(job) for job in product(pairs,spec["targets_mm"],(3,)))
    counts={}
    for p in pairs:
        passed={str(s):[r["name"] for r in rows if r["pair"]==p and r["seed"]==s and not r["failure"]]
                for s in seeds}
        counts[p]=dict(by_seed=passed,common=sorted(set.intersection(*(set(v) for v in passed.values()))),
                       union=sorted(set.union(*(set(v) for v in passed.values()))))
    write(OUT/"start_sensitivity.json",dict(summary=counts,rows=rows))
    print(counts)

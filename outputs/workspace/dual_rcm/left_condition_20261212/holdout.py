"""Evaluate a wider right-tip grid using the same corrected left-hand trajectory."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from validate import HERE, PAIRS, SPEC, read, write, np, PortStudy, frames, audit_paths, digest
import rotation_ik

GRID=HERE/"wider_grid"
TARGETS={f"W{i:02}":list(p) for i,p in enumerate(product((-667,-679,-691),(45,60),(-359,-347)),1)}


def test_target(job):
    pair,name=job
    original=HERE/pair/"T01"
    folder=GRID/pair/name
    plan=read(original/"plan.json")
    study=PortStudy()
    rotation_ik.SPEC=dict(SPEC,targets_mm=TARGETS)
    audit_paths.OUT=GRID
    result=dict(pair=pair,name=name,xyz_mm=TARGETS[name],passed=False,physics_runs=0)
    try:
        stats=rotation_ik.plan_right(study,plan,name,pair[-1])
    except ValueError as error:
        if "Combined tip/RCM residual" not in str(error):
            raise
        return dict(result,failure=str(error))
    row,=plan["results"]
    assert row["stages"][:3]==read(original/"plan.json")["results"][0]["stages"][:3]
    write(folder/"ik.json",stats)
    result.update(peak_angle_deg=max(s["angle_deg"] for s in stats),
                  peak_step_deg=max(s["joint_delta_deg"] for s in stats))
    if result["peak_angle_deg"]>3:
        return dict(result,failure="flange_rotation")
    if result["peak_step_deg"]>5:
        return dict(result,failure="joint_step")
    check=frames(study,plan)
    write(folder/"frames.json",check)
    if check["jumps"]:
        return dict(result,failure="frame_jump")
    manifest=read(original/"baseline.json")
    manifest["layouts"]={"long_transfer":(folder/"plan.json").relative_to(HERE.parents[3]).as_posix()}
    write(folder/"plan.json",plan)
    write(folder/"baseline.json",manifest)
    report=audit_paths.audit(pair,name)
    return dict(result,passed=report["passed"],physics_runs=len(report["trials"]),
                min_gap_mm=report["min_gap_mm"],peak_angle_deg=report["peak_angle_deg"],
                right_rcm_mm=report["peak_right_rcm_mm"],
                failure=report["first_failure"][0]["failures"] if report["failed"] else
                        None if report["passed"] else "contact_replay")


if __name__=="__main__":
    protocol=dict(targets_mm=TARGETS,pairs=PAIRS,starts=SPEC["starts"],max_angle_deg=3,max_joint_step_deg=5,
                  previous_targets_mm=SPEC["targets_mm"],solver_hash=digest(Path(rotation_ik.__file__)),
                  plans={p:digest(HERE/p/"T01/plan.json") for p in PAIRS})
    assert not set(map(tuple,TARGETS.values())) & set(map(tuple,SPEC["targets_mm"].values()))
    write(GRID/"protocol.json",protocol)
    for pair in PAIRS:
        write(GRID/pair/"prefix.json",read(HERE/pair/"prefix.json"))
    rows=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        jobs=[pool.submit(test_target,(p,n)) for n,p in product(TARGETS,PAIRS)]
        for job in as_completed(jobs):
            r=job.result()
            rows.append(r)
            print(r["pair"],r["name"],r["failure"] or "passed",flush=True)
    write(GRID/"results.json",sorted(rows,key=lambda r:(r["pair"],r["name"])))

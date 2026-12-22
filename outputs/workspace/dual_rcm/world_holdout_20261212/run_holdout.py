"""Paired world-coordinate targets, fixed common IK seed, nominal RCM pairs."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

OUT = Path(__file__).resolve().parent
DATA = OUT.parent
sys.path.insert(0, str(DATA/"paired_placement_20261212"))
from compare import PAIRS, ROOT, ACTIONS, digest, joint_margin, read, write
import mujoco as mj
from scripts.check_left_ring_physics import JAWS
from scripts.check_desktop_port_shift import score_trial
from scripts.check_moving_right_ring import audit
from scripts.desktop_ring import DesktopRing


def source(pair):
    return DATA/"desktop_pair_holdout"/pair/"long_transfer_16mm"


def protocol():
    old = read(DATA/"matched_right_postures.json")
    starts = {str(i):old["starts"][f"refined_left_right_{i}_seed_3"] for i in (4,7)}
    assert starts["4"]["seed_rad"] == starts["7"]["seed_rad"]
    assert old["seed_offsets_rad"][2] == 0 and old["ik_start_iters"]==96
    grid = list(product((-665,-670,-675),(49,55),(-356,-350)))
    targets = {f"T{i:02}":list(v) for i,v in enumerate(grid,1)}
    previous = [read(DATA/"paired_placement_20261212/protocol.json")["marker_m"]]
    for folder in ("desktop_marker_strip","desktop_marker_strip_long_transfer","desktop_world_targets",
                   "desktop_start_sensitivity"):
        previous.extend(r["target_m"] for r in read(DATA/folder/"comparison.json")["results"])
    separation = min(np.linalg.norm(np.array(previous)*1000-p,axis=1).min() for p in grid)
    assert separation > .001
    return dict(targets_mm=targets, pairs=PAIRS, starts=starts, start_target_m=old["target_tcp_m"],
                closest_prior_marker_mm=float(separation), iter_limit=96, right_angle_deg=3,
                min_clearance_mm=2, joint_sampling_deg=1, rcm_limit_mm=3, target_limit_mm=3,
                objects=["ring","arc_0deg"], support_radius_mm=3.2, support_angle_deg=55,
                input_sha256={p:digest(source(p)/"plan.json") for p in PAIRS},
                script_sha256=digest(Path(__file__)))


class FixtureContact:
    def __init__(self):
        self.steps = 0
        self.jaw_fixture_steps = 0

    def __call__(self, scene):
        model = scene.model
        if self.steps == 0:
            self.fixture = {i for i in range(model.ngeom) if model.geom(i).name.startswith(
                ("needle_support", "support", "peg", "platform"))}
            self.jaws = {i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name in JAWS}
        self.steps += 1
        for i, contact in enumerate(scene.data.contact):
            pair = set(contact.geom)
            if contact.dist <= 0 and pair & self.fixture and pair & self.jaws:
                force = np.zeros(6)
                mj.mj_contactForce(model,scene.data,i,force)
                if force[0]>0:
                    self.jaw_fixture_steps += 1
                    break


def replay(baseline, yaw, target):
    trace = FixtureContact()
    scene = DesktopRing("long_transfer",yaw,baseline_file=baseline,observe_step=trace)
    errors = {}
    dt = scene.model.opt.timestep
    clock_ok = abs(scene.data.time-.4)<dt/2
    for action in ACTIONS:
        scene.apply(action)
        clock_ok &= abs(scene.data.time-trace.steps*dt)<dt/2
        if scene.last in ("lift","transfer"):
            errors[scene.last] = float(1000*np.linalg.norm(scene.data.site("right_tip").xpos-target))
    success = scene.history[-1]["seated" if yaw is None else "placed"]
    grasp = score_trial(dict(history=scene.history,passed=success,physics_ran=True))
    passed = clock_ok and grasp and max(errors.values())<=3 and trace.jaw_fixture_steps==0
    return dict(object="ring" if yaw is None else "arc_0deg", passed=bool(passed),
                clock_ok=bool(clock_ok), marker_errors_mm=errors, jaw_fixture_steps=trace.jaw_fixture_steps,
                history=scene.history)


def run_case(pair, name, spec):
    dest = OUT/pair/name
    start = spec["starts"][pair[-1]]
    plan = read(source(pair)/"plan.json")
    manifest = read(source(pair)/"baseline.json")
    row, = plan["results"]
    assert row["passed"] and row["right_rcm_m"]==start["ports_m"][1] and not start["start_failure"]
    assert plan["ring_center_m"]==[-.698,.005,-.36] and plan["peg_base_m"]==[-.769,.053,-.38]
    row["right_park_q_rad"] = start["start_q_rad"][1]
    target = np.array(spec["targets_mm"][name])/1000
    result = dict(pair=pair, name=name, target_m=target.tolist(), failure=None, trials=[], passed=False)
    try:
        samples = audit(plan,row,0,right_target_m=target)
    except ValueError as exc:
        if "gap=" not in str(exc) and "IK did not converge" not in str(exc):
            raise
        result["failure"] = str(exc)
    else:
        plan.update(arc_support_radius_m=.0032,arc_support_inner_angle_deg=55,right_target_m=target.tolist())
        write(dest/"plan.json",plan)
        manifest["layouts"]={"long_transfer":(dest/"plan.json").relative_to(ROOT).as_posix()}
        write(dest/"baseline.json",manifest)
        result.update(samples=len(samples), plan_hash=digest(dest/"plan.json"),
                      gap_mm=1000*min(s["gap_m"] for s in samples),
                      max_rcm_mm=1000*max(max(s["left_rcm_m"],s["right_rcm_m"]) for s in samples),
                      max_angle_deg=max(s["right_angle_deg"] for s in samples),
                      margins_deg=joint_margin(row),
                      min_rcond={a:min(s[a+"_task_rcond"] for s in samples) for a in ("left","right")})
        result["trials"]=[replay(dest/"baseline.json",yaw,target) for yaw in (None,0)]
        result["passed"]=all(t["passed"] for t in result["trials"])
    write(dest/"result.json",result)
    return result


if __name__=="__main__":
    spec=protocol()
    archive=OUT/"protocol.json"
    if archive.exists() and read(archive)!=spec:
        raise ValueError("Protocol or inputs changed")
    write(archive,spec)
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures=[]
        for name,pair in product(spec["targets_mm"],PAIRS):
            if not (OUT/pair/name/"result.json").exists():
                futures.append(pool.submit(run_case,pair,name,spec))
        for completed in as_completed(futures):
            result=completed.result()
            print(result["name"],result["pair"],result["failure"] or result["passed"],flush=True)

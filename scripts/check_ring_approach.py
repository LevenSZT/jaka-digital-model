"""Compare virtual start postures at fixed ports and a matched pregrasp target."""
import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pico_teleop.sim.official_urdf_state import official_arm_state_to_json
from scripts.check_dual_rcm_ring import BilateralRingTask
from scripts.check_left_ring_task import ANGLE_TOLERANCE, POSITION_TOLERANCE, WAYPOINT_SECONDS
from scripts.compare_dual_rcm import PortStudy
from scripts.compute_left_workspace import WorkspaceScan

DATA = ROOT / "outputs/workspace/dual_rcm"
PAIR_IDS = ((1, 3), (2, 4))
STEP_DEG = .25
CASES = {"archived": 0., "replanned": 0., "wrist_minus": -.20, "wrist_plus": .20}


class ApproachStudy:
    def __init__(self, plan, row):
        self.study = PortStudy()
        study = self.study
        self.ports = np.array([row["rcm_m"], row["right_rcm_m"]])
        study.set_ports(self.ports)
        self.start = np.array(row["start_q_rad"])
        scan = WorkspaceScan(study.state, SimpleNamespace(step_mm=40, tip_tolerance_mm=3,
            rcm_tolerance_mm=3, waypoint_step_mm=6, path_step_deg=1, collision_clearance_mm=0,
            port_radius_mm=20, ik_max_iters=240))
        ring = np.array(plan["ring_center_m"])
        self.task = BilateralRingTask(scan, ring, np.r_[plan["peg_base_m"][:2],ring[2]], self.ports,
                                      plan["release_height_m"])
        self.goal = self.task.approach_target()
        self.arm = lambda name, q: official_arm_state_to_json(name, study.config, study.models[name], q)
        for p in self.arm("right", row["right_park_q_rad"])["meshes"]:
            if p["collision_mesh"] or p["visual_mesh"]:
                scan.collision.other.set_transform("right/"+p["link"], np.array(p["transform"]))
        self.links = {}
        for p in self.arm("left",self.start[:6])["meshes"]:
            if p["link"] in ("Link_1","Link_2","Link_3","Link_4"):
                mesh = scan.collision.meshes[p["collision_mesh"] or p["visual_mesh"]]
                self.links[p["link"]] = manager = trimesh.collision.CollisionManager()
                manager.add_object(p["link"], mesh, np.array(p["transform"]))
        self.home, self.axes, geom = self.task.pose(self.start,1.)
        self.tip_offset = self.axes.T @ (geom["tip"]-self.home)
        config = study.config["arms"]["left"].get("joint_limits") or study.config["arm_common"]["joint_limits"]
        self.speed = np.minimum(study.models["left"].joint_limits["velocity"], config["velocity"])

    def measure(self, q, desired, axes, rate, t):
        task = self.task
        rcm, _, failures = task.check(q, 1., task.ring, False)
        grip, actual_axes, geom = task.checked_pose
        shaft_error, _ = self.study.kinematics("left", q[:6], self.ports[0])
        if shaft_error and shaft_error not in failures:
            failures.append(shaft_error)
        for p in self.arm("left",q[:6])["meshes"]:
            if p["link"] in self.links:
                self.links[p["link"]].set_transform(p["link"],np.array(p["transform"]))
        gaps = {}
        for a,b in PAIR_IDS:
            gaps[f"gap_{a}_{b}_mm"] = 1000*self.links[f"Link_{a}"].min_distance_other(self.links[f"Link_{b}"])
        angle = Rotation.from_matrix(axes.T@actual_axes).magnitude()
        grip_error = np.linalg.norm(grip-desired)
        row = dict(time_s=t, rcond=self.study.task_condition("left",q[:6],self.ports[0]),
            arm_speed_fraction=float(max(abs(rate[:6])/self.speed)),
            arm_speed_rad_s=float(max(abs(rate[:6]))), wrist_speed_rad_s=float(max(abs(rate[6:]))),
            grip_error_mm=1000*grip_error, tcp_error_mm=1000*np.linalg.norm(geom["tip"]-(desired+axes@self.tip_offset)),
            angle_deg=np.rad2deg(angle), rcm_mm=1000*rcm, **gaps)
        row.update({f"qdot_{i+1}_rad_s":v for i,v in enumerate(rate)})
        if grip_error > POSITION_TOLERANCE or angle > ANGLE_TOLERANCE:
            failures.append("grip_pose")
        if np.any(q < task.lower) or np.any(q > task.upper):
            failures.append("joint_limit")
        if row["arm_speed_fraction"] > 1:
            failures.append("arm_velocity")
        row["failures"] = ",".join(failures)
        return row

    def sample(self, points, goal, rotation, seconds=WAYPOINT_SECONDS):
        slerp = Slerp([0,1],Rotation.from_matrix([self.axes,rotation]))
        rows = [self.measure(points[0],self.home,self.axes,np.zeros(11),0.)]
        for i,(start,end) in enumerate(zip(points,points[1:])):
            delta = end-start
            subdivisions = max(1,int(np.ceil(max(abs(np.rad2deg(delta)))/STEP_DEG)))
            for j in range(1,subdivisions+1):
                progress = i+j/subdivisions
                frac = progress/(len(points)-1)
                rows.append(self.measure(start+delta*j/subdivisions,self.home+frac*(goal-self.home),
                                         slerp(frac).as_matrix(),delta/seconds,progress*seconds))
        return rows

    def compare(self, archived, name):
        bias = CASES[name]
        start = self.start
        setup_rows = []
        if bias:
            seed = start.copy()
            seed[7] += bias
            start = self.task.solve(seed,self.home,self.axes,1.)
            # Preposition from the same archived joints with max 2 degrees per 120 ms.
            segments = max(1,int(np.ceil(max(abs(np.rad2deg(start-self.start)))/2)))
            setup_rows = self.sample(np.linspace(self.start,start,segments+1), self.home,self.axes)
            if any(r["failures"] for r in setup_rows):
                return start, [], setup_rows, ["setup"]
        seconds = WAYPOINT_SECONDS
        if name != "archived":
            _, path, _, errors, _, _, metrics = self.task.travel(start,self.goal,self.task.rotation,1.,
                                                                 self.task.ring,self.task.ring)
            seconds = metrics["waypoint_seconds"]
            if errors:
                return start, [], setup_rows, errors
        else:
            path = archived
        rows = self.sample(np.array(path),self.goal,self.task.rotation,seconds)
        return start, rows, setup_rows, sorted({r["failures"] for r in rows if r["failures"]})


def summary(rows):
    low = min(rows,key=lambda r:r["rcond"])
    return dict(samples=len(rows), duration_s=rows[-1]["time_s"], min_rcond=low["rcond"],
                min_rcond_time_s=low["time_s"], max_arm_speed_fraction=max(r["arm_speed_fraction"] for r in rows),
                max_wrist_speed_rad_s=max(r["wrist_speed_rad_s"] for r in rows),
                max_grip_error_mm=max(r["grip_error_mm"] for r in rows),
                max_tcp_error_mm=max(r["tcp_error_mm"] for r in rows), max_rcm_mm=max(r["rcm_mm"] for r in rows),
                min_gap_1_3_mm=min(r["gap_1_3_mm"] for r in rows), min_gap_2_4_mm=min(r["gap_2_4_mm"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout",choices=("nominal","shift"),required=True)
    parser.add_argument("--release-mm",type=float,help="Override simulated release height for a new verified plan.")
    parser.add_argument("--output-dir",type=Path,default=DATA/"approach_postures")
    parser.add_argument("--verify-case", choices=("wrist_minus","wrist_plus"),
                        help="Replan all ring stages after validating the candidate setup and approach.")
    args = parser.parse_args()
    source = DATA/("ring_16mm" if args.layout=="nominal" else "ring_shift_29mm")/"ring_plan.json"
    plan = json.loads(source.read_text(encoding="utf-8"))
    if args.release_mm is not None:
        if not args.verify_case or not 2 < args.release_mm < 35:
            parser.error("Use --verify-case and a simulated height between 2 and 35 mm")
        plan["release_height_m"] = args.release_mm/1000
    record = next(r for r in plan["results"] if r["passed"])
    audit = ApproachStudy(plan,record)
    out = args.output_dir/args.layout
    if args.release_mm is not None:
        out = out/f"release_{args.release_mm:g}mm"
    out.mkdir(parents=True,exist_ok=True)
    if args.verify_case:
        q, rows, setup, errors = audit.compare(record["stages"][0]["path_waypoints_rad"], args.verify_case)
        if errors:
            raise ValueError(f"Candidate approach rejected: {errors}")
        audit.task.minimum_gap = None
        audit.task.fixture_contact_pairs.clear()
        stages = audit.task.run(q)
        passed = len(stages)==8 and all(s["passed"] for s in stages)
        record.update(start_q_rad=q.tolist(), stages=stages, passed=passed,
                      minimum_moving_arm_to_other_mesh_m=audit.task.minimum_gap,
                      left_fixture_collision_pairs=sorted(audit.task.fixture_contact_pairs),
                      setup_from_q_rad=audit.start.tolist(), setup_audit=summary(setup),
                      approach_audit=summary(rows))
        plan.update(results=[record],start_candidate=args.verify_case,
                    scope="Checked setup from archived posture, then eight ring stages with parked right arm.")
        destination = out/args.verify_case
        destination.mkdir(exist_ok=True)
        (destination/"ring_plan.json").write_text(json.dumps(plan,indent=2,allow_nan=False),encoding="utf-8")
        if not passed:
            raise ValueError(f"Ring sequence failed: {stages[-1]['failures']}")
        return
    report = dict(source=str(source.relative_to(ROOT)),sample_step_deg=STEP_DEG,waypoint_seconds=WAYPOINT_SECONDS,
                  wrist_velocity_note="URDF specifies zero for wrist velocity; reported without a calibrated limit.",
                  speed_model="Piecewise linear joint interpolation; each segment speed is reported through its endpoint.",
                  cases={})
    traces = []
    for name,bias in CASES.items():
        q, rows, setup, errors = audit.compare(record["stages"][0]["path_waypoints_rad"], name)
        case = dict(start_q_rad=q.tolist(),wrist_seed_offset_rad=bias,failures=errors)
        report["cases"][name] = case
        for phase,samples in (("setup",setup),("approach",rows)):
            if samples:
                case[phase] = summary(samples)
                traces.extend(dict(candidate=name,phase=phase,**r) for r in samples)
        print(name,case.get("approach",{}),errors,flush=True)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    with (out/"trace.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(traces[0]))
        writer.writeheader()
        writer.writerows(traces)
    fig,axes = plt.subplots(4,1,sharex=True,figsize=(8,8),layout="constrained")
    for name in CASES:
        rows = [r for r in traces if r["candidate"]==name and r["phase"]=="approach"]
        if not rows:
            continue
        for ax,key,ylabel in zip(axes,("rcond","arm_speed_fraction","tcp_error_mm","gap_2_4_mm"),
                                 ("Task rcond","Speed / arm limit","TCP error (mm)","Link 2-4 gap (mm)")):
            ax.plot([r["time_s"] for r in rows],[r[key] for r in rows],label=name)
            ax.set_ylabel(ylabel)
    axes[0].legend()
    axes[-1].set_xlabel("Time from approach start (s)")
    fig.suptitle(f"Left approach | {args.layout}")
    fig.savefig(out/"approach.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

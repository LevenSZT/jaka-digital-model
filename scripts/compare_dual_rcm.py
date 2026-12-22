"""Compare paired RCM ports with sampled two-arm trajectories in the digital twin."""
import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pico_teleop.sim.instrument import instrument_model
from pico_teleop.sim.official_urdf_ik import solve_official_position_ik
from pico_teleop.sim.official_urdf_state import official_arm_state_to_json, official_tool_geometry
from pico_teleop.sim.rcm import rcm_residual_vector
from pico_teleop.sim.transforms import pose_matrix
from pico_teleop.webxr_server import WebXRState
from scripts.workspace_collision import load_scene_mesh

ARMS = ("left", "right")
LEFT_RUNS = ("left_path", "left_path_candidate")
TOL = .003
PORT_RADIUS = .020
TASK_CENTER = np.array([-.710, .0, -.345])
TASK_SEPARATION = .070
STARTS_PER_PORT = 2
# Fixed candidate order and budget for both RCM configurations.
APPROACH_OFFSETS_MM = (
    (0,0,6), (0,-6,0), (6,0,0), (0,0,-6), (0,6,0),
    (0,0,12), (0,-12,0), (12,0,0), (0,0,-12),
)


class PortStudy:
    def __init__(self):
        self.state = WebXRState(sim_config="configs/jaka_multi_arm_official.yaml",
                                joint_state="Jaka-sim/dual_robot_joint_state.yaml",
                                rcm_config="configs/rcm_constraints.yaml")
        self.config = self.state.sim_config_data
        self.models = self.state.official_models
        abdomen = self.config["abdomen"]
        self.transform = pose_matrix(**abdomen["pose_in_world"])
        self.center = self.transform[:3, 3]
        self.axes = self.transform[:3, :3]
        self.radii = np.array(abdomen["ellipsoid_radii"])
        self.current = {k:np.array(v) for k,v in self.state.q_by_arm.items()}
        self.managers = {}
        self.body = {}
        self.parts = {}
        self.expected = {}
        meshes = {}
        scene = self.state.sim_state()
        self.endoscope = next(arm["endoscope"] for arm in scene["arms"] if arm["name"] == "assistant")
        for arm in scene["arms"]:
            name = arm["name"]
            self.managers[name] = trimesh.collision.CollisionManager()
            self.body[name] = trimesh.collision.CollisionManager()
            self.parts[name] = set()
            for part in arm["meshes"]:
                url = part["collision_mesh"] or part["visual_mesh"]
                if not url:
                    continue
                if url not in meshes:
                    meshes[url] = load_scene_mesh(self.state,url)
                link = part["link"]
                self.parts[name].add(link)
                self.managers[name].add_object(link,meshes[url],np.array(part["transform"]))
                if link != "Link_0":
                    self.body[name].add_object(link,meshes[url],np.array(part["transform"]))
            self.expected[name] = {frozenset((j.parent,j.child)) for j in self.models[name].joints}
        instrument = self.config["arms"]["left"]["instrument"]
        self.expected["left"].update(frozenset(("instrument_"+j.parent,"instrument_"+j.child))
                                      for j in instrument_model(instrument["urdf"]).joints)
        self.expected["left"].update(map(frozenset,[("Link_6","instrument_base_link"),
                                                   ("instrument_jaw_c3","instrument_jaw_c6")]))
        right_chain = ("Link_6","tool_adapter_1","tool_adapter_2","tool_shaft","tool_electrode","tool_hook")
        self.expected["right"].update(map(frozenset,zip(right_chain,right_chain[1:])))
        self.support = trimesh.collision.CollisionManager()
        frame = self.config["frame"]
        self.support.add_object("frame",trimesh.creation.box(frame["size"]),
                                pose_matrix(**frame["origin_in_world"]))
        self.shell = trimesh.creation.icosphere(subdivisions=5)
        self.shell.vertices = (self.shell.vertices*self.radii)@self.axes.T+self.center
        self.wall = None
        self.view_probe = trimesh.collision.CollisionManager()

    def view_status(self, target):
        camera = self.endoscope
        forward = np.asarray(camera["camera_forward"])
        half_fov = np.deg2rad(camera["vertical_fov_deg"]/2)
        statuses = []
        for eye in ("left_camera","right_camera"):
            start = np.array(camera[eye])
            ray = target-start
            distance = np.linalg.norm(ray)
            # Circular cone based on the vertical half-angle.
            if distance <= .004 or (ray@forward)/distance < np.cos(half_fov):
                statuses.append("outside_view_cone")
                continue
            direction = ray/distance
            segment = [start+.001*direction,target-.003*direction]
            probe = trimesh.creation.cylinder(radius=.0001,sections=6,segment=segment)
            self.view_probe.add_object("line_of_sight",probe)
            for name,mesh in (("wall",self.wall),("left",self.managers["left"]),
                              ("right",self.managers["right"]),("support",self.support)):
                if self.view_probe.in_collision_other(mesh):
                    statuses.append(name+"_occlusion")
                    break
            else:
                statuses.append("visible")
        return statuses

    def local(self, point):
        return ((point-self.center) @ self.axes)/self.radii

    def surface(self, direction):
        return self.center+(direction/np.linalg.norm(direction)*self.radii)@self.axes.T

    def set_ports(self, ports):
        shell = self.shell.copy()
        keep = np.ones(len(shell.faces),dtype=bool)
        for port in ports:
            inside = np.linalg.norm(shell.vertices-port,axis=1) <= PORT_RADIUS
            keep &= ~inside[shell.faces].all(axis=1)
        shell.update_faces(keep)
        shell.remove_unreferenced_vertices()
        self.wall = trimesh.collision.CollisionManager()
        self.wall.add_object("wall",shell)

    def geometry(self, name, q):
        return official_tool_geometry(self.config,self.models[name],name,q)

    def move_meshes(self, name, q):
        arm = official_arm_state_to_json(name,self.config,self.models[name],q)
        for p in arm["meshes"]:
            link = p["link"]
            if link in self.parts[name]:
                matrix = np.array(p["transform"])
                self.managers[name].set_transform(link,matrix)
                if link != "Link_0":
                    self.body[name].set_transform(link,matrix)

    def solve(self,name,seed,goal,port,iterations):
        return solve_official_position_ik(self.config,self.models[name],name,seed,goal,port,
                                         rcm_weight=1.,max_iters=iterations,tolerance=.00075)

    def ik_diagnostic(self, name, seed, goal, port, result):
        bounds = self.models[name].joint_limits
        setup = self.config["arms"][name].get("joint_limits") or self.config["arm_common"]["joint_limits"]
        lower = np.maximum(bounds["lower"], setup["lower"])
        upper = np.minimum(bounds["upper"], setup["upper"])
        margins = np.minimum(result.q - lower, upper - result.q)
        joint = int(np.argmin(margins))
        _, stats = self.kinematics(name, result.q, port, goal)
        return dict(arm=name, goal_m=goal.tolist(), port_m=port.tolist(), seed_rad=seed.tolist(),
                    solved_q_rad=result.q.tolist(), iterations=result.iterations,
                    combined_mm=result.residual_norm * 1000, tip_mm=stats["tip_m"] * 1000,
                    rcm_mm=stats["rcm_m"] * 1000, rod_margin_mm=stats["rod_margin_m"] * 1000,
                    joint_margins_deg=np.rad2deg(margins).tolist(), closest_joint=joint + 1,
                    closest_bound="lower" if result.q[joint]-lower[joint] <= upper[joint]-result.q[joint] else "upper")

    def kinematics(self,name,q,port,goal=None):
        limits = self.models[name].joint_limits
        setup = self.config["arms"][name].get("joint_limits") or self.config["arm_common"]["joint_limits"]
        g = self.geometry(name,q)
        shaft_start, shaft_end = g["shaft_point"],g["shaft_end"]
        shaft = shaft_end-shaft_start
        length = np.linalg.norm(shaft)
        axis = g["shaft_direction"]
        rcm_error = float(np.linalg.norm(rcm_residual_vector(shaft_start,axis,port)))
        projection = np.dot(port-shaft_start,axis)
        stats = dict(rcm_m=rcm_error,rod_margin_m=float(min(projection,length-projection)),
                     tip_m=None if goal is None else float(np.linalg.norm(g["tip"]-goal)))
        if not np.all((q>=np.maximum(limits["lower"],setup["lower"])) &
                      (q<=np.minimum(limits["upper"],setup["upper"]))):
            return "joint_limit",stats
        if stats["tip_m"] is not None and stats["tip_m"]>TOL:
            return "tip_error",stats
        if rcm_error>TOL:
            return "rcm_error",stats
        if stats["rod_margin_m"]<=0 or np.linalg.norm(self.local(shaft_start))<=1 or np.linalg.norm(self.local(shaft_end))>=1:
            return "shaft_range",stats
        if np.linalg.norm(self.local(g["tip"]))>=1:
            return "tip_outside",stats
        # The shaft segment has one exterior and one interior endpoint.
        a = self.local(shaft_start)
        d = self.local(shaft_end)-a
        denom = d@d
        root = (-(a@d)-np.sqrt((a@d)**2-denom*(a@a-1)))/denom
        if np.linalg.norm(shaft_start+root*shaft-port)>PORT_RADIUS:
            return "wrong_wall_crossing",stats
        return None,stats

    def collision(self, names):
        self.collision_pairs = []
        for name in names:
            m = self.managers[name]
            _, hits = m.in_collision_internal(return_names=True)
            unexpected = {frozenset(pair) for pair in hits}-self.expected[name]
            if unexpected:
                self.collision_pairs = sorted(sorted(pair) for pair in unexpected)
                return name+":self_collision"
            obstacles = [("support",self.support),("abdomen",self.wall),
                         ("assistant",self.managers["assistant"])]
            for obstacle,other in obstacles:
                moving = self.body[name] if obstacle=="support" else m
                if moving.in_collision_other(other):
                    return name+":"+obstacle+"_collision"
        left,right = (self.managers[n] for n in ARMS)
        if len(names)==2 and left.in_collision_other(right):
            return "arm_collision"
        return None

    def posture_search(self,port):
        self.set_ports([port])
        # Reflection offers a useful initial seed without imposing symmetry on the result.
        right = self.current["right"]
        seed_offsets = ([0,0,0,0,0,0],[0,-1,-1,0,1,0],[0,-1,-1,0,1,2],
                        [0,0,-1,1,1,0],[1,-1,-1,0,1,-2],[0,0,0,0,0,2])
        bounds = self.models["right"].joint_limits
        seeds = [np.clip(right+offset,bounds["lower"],bounds["upper"]) for offset in seed_offsets]
        goal = TASK_CENTER+np.array([0,TASK_SEPARATION/2,0])
        found, failures = [], Counter()
        for target in (goal, .75*goal+.25*port, .85*goal+.15*self.center):
            for seed in seeds:
                result = self.solve("right",seed,target,port,96)
                if not result.success:
                    failures["ik"] += 1
                    continue
                error, stats = self.kinematics("right",result.q,port,target)
                if error is None:
                    self.move_meshes("right",result.q)
                    error = self.collision(("right",))
                if error:
                    failures[error] += 1
                elif all(np.linalg.norm(result.q-q)>.25 for q in found):
                    found.append(result.q)
                    if len(found)==STARTS_PER_PORT:
                        return found,failures
        return found,failures

    def connect(self, start, goals, ports, clearance, angle_deg, waypoint_step):
        q = np.array(start)
        for name,row in zip(ARMS,q):
            self.move_meshes(name,row)
        peaks = dict(rcm_m=0.,rod_margin_m=1.,inter_arm_gap_m=None,duration_s=0.,
                     task_rcond_min=None,endpoint_tip_error_m=None,goal_waypoint_indices=[])
        path = [q.tolist()]
        for goal_pair in goals:
            begin = np.array([self.geometry(n,j)["tip"] for n,j in zip(ARMS,q)])
            segments = max(1,math.ceil(np.linalg.norm(goal_pair-begin,axis=1).max()/waypoint_step))
            for waypoint_index, waypoint in enumerate(np.linspace(begin,goal_pair,segments+1)[1:], 1):
                solutions = [self.solve(n,j,t,p,48) for n,j,t,p in zip(ARMS,q,waypoint,ports)]
                failed = [n for n,s in zip(ARMS,solutions) if not s.success]
                if failed:
                    peaks["failed_ik"] = dict(goal_index=len(peaks["goal_waypoint_indices"]),
                        waypoint=waypoint_index, waypoints_in_leg=segments,
                        solutions=[self.ik_diagnostic(n,j,t,p,s) for n,j,t,p,s in
                                   zip(ARMS,q,waypoint,ports,solutions) if not s.success])
                    return "+".join(failed)+":ik",peaks,path
                end = np.array([s.q for s in solutions])
                delta = end-q
                divisions = max(2,math.ceil(np.abs(delta).max()/np.deg2rad(angle_deg)))
                speed = np.array([self.models[n].joint_limits["velocity"] for n in ARMS])
                # Minimum duration for a quintic rest-to-rest segment under velocity limits.
                peaks["duration_s"] += float(max(.1,np.max(1.875*abs(delta)/speed)))
                for index,between in enumerate(np.linspace(q,end,divisions+1)[1:],1):
                    for name,row,t,p in zip(ARMS,between,waypoint,ports):
                        error,stats = self.kinematics(name,row,p,t if index==divisions else None)
                        if error:
                            return name+":"+error,peaks,path
                        peaks["rcm_m"] = max(peaks["rcm_m"],stats["rcm_m"])
                        peaks["rod_margin_m"] = min(peaks["rod_margin_m"],stats["rod_margin_m"])
                        self.move_meshes(name,row)
                    error = self.collision(ARMS)
                    if error:
                        peaks["failed_collision_pairs"] = self.collision_pairs
                        peaks["failed_goal_index"] = len(peaks["goal_waypoint_indices"])
                        peaks["failed_q_rad"] = between.tolist()
                        return error,peaks,path
                    if clearance:
                        gap = self.managers["left"].min_distance_other(self.managers["right"])
                        if gap < clearance:
                            return "arm_clearance",peaks,path
                        prev = peaks["inter_arm_gap_m"]
                        peaks["inter_arm_gap_m"] = gap if prev is None else min(prev,gap)
                q = end
                path.append(q.tolist())
            peaks["goal_waypoint_indices"].append(len(path)-1)
            peaks["endpoint_tip_error_m"] = max(peaks["endpoint_tip_error_m"] or 0.,
                max(float(np.linalg.norm(self.geometry(n,j)["tip"]-t)) for n,j,t in zip(ARMS,q,goal_pair)))
            if clearance:
                value = min(self.task_condition(n,j,p) for n,j,p in zip(ARMS,q,ports))
                prev = peaks["task_rcond_min"]
                peaks["task_rcond_min"] = value if prev is None else min(prev,value)
        return None,peaks,path

    def task_condition(self,name,q,port):
        geometry = self.geometry(name,q)
        plane = np.linalg.svd(geometry["shaft_direction"].reshape(1,3))[2][1:]
        def residual(angles):
            g = self.geometry(name,angles)
            return np.r_[g["tip"],plane@rcm_residual_vector(g["shaft_point"],g["shaft_direction"],port)]
        e = np.eye(len(q))*1e-5
        jac = np.array([(residual(q+d)-residual(q-d))/2e-5 for d in e]).T
        s = np.linalg.svd(jac,compute_uv=False)
        return float(s[-1]/s[0])


def task_targets(step, offset):
    for dx,dz in product(range(-step,step+1,step),repeat=2):
        middle = TASK_CENTER+offset+np.array([dx/1000,0,dz/1000])
        yield np.array([middle+[0,-TASK_SEPARATION/2,0],middle+[0,TASK_SEPARATION/2,0]])


def retry_approach(study, start, goals, ports, clearance, angle, waypoint_step):
    origin = np.array([study.geometry(name,q)["tip"] for name,q in zip(ARMS,start)])
    midpoint = (origin + goals[0]) / 2
    attempts = []
    for offset in APPROACH_OFFSETS_MM:
        waypoint = midpoint.copy()
        waypoint[0] += np.array(offset)/1000
        failure, stats, path = study.connect(start,[waypoint,*goals],ports,
                                            clearance,angle,waypoint_step)
        attempts.append(dict(waypoint_m=waypoint.tolist(),left_midpoint_offset_mm=offset,
                             failure=failure,**stats,path_waypoints_rad=path if failure is None else []))
        if failure is None:
            break
    return attempts


def evaluate(study, pair, targets, clearance, angle, retreat=False, waypoint_step=.018, retry=False):
    ports = np.array(pair["ports_m"])
    start = np.array(pair["start_q_rad"])
    study.set_ports(ports)
    for name,q,p in zip(ARMS,start,ports):
        error,_ = study.kinematics(name,q,p)
        if error:
            return dict(start_failure=name+":"+error,passed=0,samples=[],total=len(targets))
        study.move_meshes(name,q)
    error = study.collision(ARMS)
    if error is None and clearance:
        if study.managers["left"].min_distance_other(study.managers["right"]) < clearance:
            error = "arm_clearance"
    if error:
        return dict(start_failure=error,passed=0,samples=[],total=len(targets))
    rows = []
    end = [study.geometry(n,q)["tip"] for n,q in zip(ARMS,start)]
    for target in targets:
        goals = [target]
        if retreat:
            lifted = target.copy()
            lifted[0,2] += .012
            lifted[1,0] += .012
            goals += [lifted,np.array(end)]
        failure,stats,path = study.connect(start,goals,ports,clearance,angle,waypoint_step)
        row = dict(targets_m=target.tolist(),failure=failure,**stats,
                   path_waypoints_rad=path if failure is None else [])
        if retry:
            row["direct_failure"] = failure
            row["retry_attempts"] = []
            if failure == "left:self_collision" and stats["failed_goal_index"] == 0:
                attempts = retry_approach(study,start,goals,ports,clearance,angle,waypoint_step)
                row["retry_attempts"] = attempts
                if attempts[-1]["failure"] is None:
                    row["direct_failed_collision_pairs"] = row.pop("failed_collision_pairs")
                    row.pop("failed_goal_index")
                    row.pop("failed_q_rad")
                    row.update(attempts[-1])
        rows.append(row)
    return dict(passed=sum(x["failure"] is None for x in rows),total=len(rows),samples=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"outputs/workspace/dual_rcm")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    study = PortStudy()
    right_ports = [study.surface(np.array([1.,y,z])) for y,z in product((.25,.60,1.),(-.25,.20,.65))]
    right_records = []
    for idx,port in enumerate(right_ports):
        q,fail = study.posture_search(port)
        right_records.append(dict(id=idx,port_m=port.tolist(),start_q_rad=[x.tolist() for x in q],failures=dict(fail)))
        print("right",idx,len(q),dict(fail),flush=True)
    (out/"right_candidates.json").write_text(json.dumps(right_records,indent=2),encoding="utf-8")
    pairs = []
    coarse = list(task_targets(40,np.zeros(3)))
    for left in LEFT_RUNS:
        meta = json.loads((ROOT/"outputs/workspace"/left/"left_workspace.json").read_text(encoding="utf-8"))["metadata"]
        for right in right_records:
            for i,q in enumerate(right["start_q_rad"]):
                p = dict(left=left,right=right["id"],right_seed=i,ports_m=[meta["rcm_point_m"],right["port_m"]],
                         start_q_rad=[meta["start_q_rad"],q])
                p["screen"] = evaluate(study,p,coarse,0,2)
                pairs.append(p)
                print(left,right["id"],i,p["screen"]["passed"],p["screen"].get("start_failure"),flush=True)
    top = sorted((p for p in pairs if p["screen"]["passed"]), key=lambda p:-p["screen"]["passed"])[:6]
    # Held-out layouts have a different span and shift from the screening layouts.
    held_out = list(task_targets(20,np.array([.010,0,-.010])))
    for p in top:
        p["validation"] = evaluate(study,p,held_out,.002,1,retreat=True)
        print("validation",p["left"],p["right"],p["right_seed"],p["validation"]["passed"],flush=True)
    def rank(p):
        good = [r for r in p["validation"]["samples"] if r["failure"] is None]
        return (p["validation"]["passed"], min((r["inter_arm_gap_m"] for r in good),default=0),
                min((r["task_rcond_min"] for r in good),default=0))
    winners = sorted(top,key=rank,reverse=True)
    report = dict(scope="Ellipsoid twin, fixed endoscope, paired position targets, offline sampled paths.",
                  screen_gap_m=0.,validation_inter_arm_gap_m=.002,opening_radius_m=PORT_RADIUS,
                  position_and_rcm_error_m=TOL,arm_target_separation_m=TASK_SEPARATION,
                  right_ports=len(right_records),pairs=pairs,
                  ranking=[dict(left=p["left"],right=p["right"],right_seed=p["right_seed"],score=rank(p)) for p in winners],
                  selected=winners[0] if winners and winners[0]["validation"]["passed"] else None)
    (out/"study.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()

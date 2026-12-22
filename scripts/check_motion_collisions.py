"""Audit inter-arm and support contacts on recorded desktop demo commands."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pico_teleop.webxr_server import WebXRState
from pico_teleop.sim.official_urdf_state import official_arm_state_to_json, official_tool_geometry
from pico_teleop.sim.transforms import pose_matrix
from scripts.workspace_collision import load_scene_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    out = parser.parse_args().directory
    state = WebXRState(sim_config="configs/jaka_multi_arm_official.yaml",
                       joint_state="Jaka-sim/dual_robot_joint_state.yaml",rcm_config="configs/rcm_constraints.yaml")
    scene = state.sim_state()
    managers, meshes, names = {}, {}, {}
    for arm in scene["arms"]:
        key = arm["name"]
        managers[key] = trimesh.collision.CollisionManager()
        names[key] = set()
        for part in arm["meshes"]:
            url = part["collision_mesh"] or part["visual_mesh"]
            if not url:
                continue
            if url not in meshes:
                meshes[url] = load_scene_mesh(state,url)
            managers[key].add_object(part["link"],meshes[url],np.asarray(part["transform"]))
            names[key].add(part["link"])
    cfg = state.sim_config_data
    frame_cfg = cfg["frame"]
    support = trimesh.collision.CollisionManager()
    support.add_object("support",trimesh.creation.box(frame_cfg["size"]),
                       pose_matrix(**frame_cfg["origin_in_world"]))
    incident = {}
    samples = 0
    def audit(frame, arm, fraction):
        nonlocal samples
        samples += 1
        for a,b in [*combinations(managers,2),*((n,"support") for n in managers)]:
            other = support if b=="support" else managers[b]
            _,pairs = managers[a].in_collision_other(other,return_names=True)
            for left,right in pairs:
                if b=="support" and left=="Link_0":
                    continue
                label = f"{a}/{left} - {b}/{right}"
                info = incident.setdefault(label,dict(first_frame=frame,first_command_arm=arm,
                                                      first_fraction=fraction,samples=0))
                info.update(last_frame=frame,samples=info["samples"]+1)

    # Match the recorder: each tick applies the left command, then the right.
    prev = {a["name"]:np.array(a["q"]) for a in scene["arms"]}
    audit(0,"initial",0)
    with (out/"per_frame.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            arm = row["arm"]
            q = np.array([float(row[f"q{i}_rad"]) for i in range(1,7)])
            delta = q-prev[arm]
            if np.any(delta):
                count = max(1,int(np.ceil(np.max(abs(delta))/np.deg2rad(1))))
                for fraction in np.arange(1,count+1)/count:
                    moved = official_arm_state_to_json(arm,cfg,state.official_models[arm],prev[arm]+fraction*delta)
                    for p in moved["meshes"]:
                        if p["link"] in names[arm]:
                            managers[arm].set_transform(p["link"],np.asarray(p["transform"]))
                    audit(int(row["frame"]),arm,float(fraction))
            prev[arm] = q
    # For a future right port, does the initial physical shaft even intersect the wall?
    g = official_tool_geometry(cfg,state.official_models["right"],"right",state.q_by_arm["right"])
    belly = cfg["abdomen"]
    transform = np.linalg.inv(pose_matrix(**belly["pose_in_world"]))
    radii = np.array(belly["ellipsoid_radii"])
    p = (transform[:3,:3]@g["shaft_point"]+transform[:3,3])/radii
    v = transform[:3,:3]@(g["shaft_end"]-g["shaft_point"])/radii
    roots = np.roots([v@v,2*p@v,p@p-1])
    hits = [float(x.real) for x in roots if abs(x.imag)<1e-9 and 0<=x.real<=1]
    report = dict(samples=samples,interpolation_deg=1,excluded_support_mount="Link_0",
                  checked="Inter-arm pairs including tools, and each arm against support box. No safety clearance.",
                  excluded="Self collision, abdominal wall contacts and continuous swept volumes.",
                  contacting_pairs=incident,right_initial_shaft_wall_points_m=[
                      (g["shaft_point"]+x*(g["shaft_end"]-g["shaft_point"])).tolist() for x in hits])
    (out/"mesh_audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report))


if __name__=="__main__":
    main()

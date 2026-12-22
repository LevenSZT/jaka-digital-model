"""Send body-local triangles once. The client renders live MuJoCo body transforms."""
from functools import lru_cache
import base64
import gzip
import json
import numpy as np
import mujoco as mj
import trimesh
from scipy.spatial.transform import Rotation

from scripts.dual_lab import model


@lru_cache(maxsize=5)
def scene(key):
    m = model(key)
    groups = []
    for body in range(m.nbody):
        vertices = []
        for i in np.where(m.geom_bodyid == body)[0]:
            g = m.geom(i)
            size = m.geom_size[i]
            kind = m.geom_type[i]
            col = m.geom_rgba[i, :3]
            if kind == mj.mjtGeom.mjGEOM_MESH:
                j = m.geom_dataid[i]
                a, b = m.mesh_vertadr[j], m.mesh_faceadr[j]
                vs = m.mesh_vert[a:a+m.mesh_vertnum[j]]
                tri = vs[m.mesh_face[b:b+m.mesh_facenum[j]]]
                col = [.84,.88,.94] if m.body(body).name.startswith('jaw') else [.18,.72,.87]
            elif kind == mj.mjtGeom.mjGEOM_BOX:
                tri = trimesh.creation.box(size*2).triangles
                col = [.24,.33,.43]
            elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
                tri = trimesh.creation.cylinder(size[0],size[1]*2,sections=32).triangles
                col = [.72,.8,.85] if g.name.startswith('peg') else [.45,.56,.64]
            elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
                tri = trimesh.creation.capsule(radius=size[0],height=2*size[1],count=[8,12]).triangles
            else:
                raise ValueError("Unsupported contact geometry")
            rot = Rotation.from_quat(m.geom_quat[i,[1,2,3,0]]).as_matrix()
            xyz = tri @ rot.T + m.geom_pos[i]
            normal = np.cross(xyz[:,1]-xyz[:,0], xyz[:,2]-xyz[:,0])
            normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-16)
            vertices.append(np.column_stack((xyz.reshape(-1,3), np.repeat(normal,3,axis=0),
                                             np.tile(col,(3*len(normal),1)))))
        if vertices:
            data = np.vstack(vertices).astype('<f4').tobytes()
            groups.append([body,base64.b64encode(data).decode()])
    if key.startswith("arc"):
        for i,col in enumerate(([1.,.65,.24],[.18,.83,.61])):
            disc = m.site("drop_target"+str(i))
            shape = trimesh.creation.annulus(r_min=.0114,r_max=.012,height=.0001,sections=48)
            xyz = shape.triangles + disc.pos
            data = np.column_stack((xyz.reshape(-1,3),np.repeat(shape.face_normals,3,axis=0),
                                    np.tile(col,(3*len(xyz),1)))).astype('<f4')
            groups.append([0,base64.b64encode(data).decode()])
    return gzip.compress(json.dumps(groups).encode(),compresslevel=2)


# Indices 7..20 are the two URDF arms, 21..26 the left tool. Keep physics
# geometry and visual FK separate. The final support follows the simulated wrist.
@lru_cache(maxsize=1)
def rig():
    from pico_teleop.webxr_server import WebXRState
    return WebXRState(sim_config="configs/jaka_multi_arm_official.yaml",
                      joint_state="Jaka-sim/dual_robot_joint_state.yaml",
                      rcm_config="configs/rcm_constraints.yaml")


@lru_cache(maxsize=1)
def arm_scene():
    from pico_teleop.webxr_server import ROOT, JAKA_DESCRIPTION_ROOT
    groups = []
    for i in range(7):
        p = JAKA_DESCRIPTION_ROOT / f"meshes/jaka_zu3_meshes/Link_{i}.STL"
        groups.append(([7+i,14+i],p))
    parts = ["base_link","link_roll_1","link_yaw_2","link_pitch_3","link_yaw_4","jaw_support"]
    groups.extend(([21+i],ROOT / "grip_urdf/meshes" / (name+".STL")) for i,name in enumerate(parts))
    assets = [(idx,base64.b64encode(path.read_bytes()).decode()) for idx,path in groups]
    return gzip.compress(json.dumps(assets).encode(),compresslevel=2)


def attach_arms(lab, frames):
    from pico_teleop.sim.instrument import instrument_geometry
    from pico_teleop.sim.transforms import pose_matrix
    from pico_teleop.sim.urdf_model import compute_urdf_chain
    from bisect import bisect_right
    state = rig()
    if not hasattr(lab, "nodes"):
        lab.nodes = [lab.plan["steps"][0][3][0]]
        lab.knots = [0]
        for _, _, steps in lab.timeline:
            for node, _, dt in steps:
                lab.nodes.append(node)
                lab.knots.append(lab.knots[-1]+int(np.ceil(dt/.001)))
        if lab.knots[-1] != lab.plan["ms"]:
            raise ValueError("Unexpected waypoint clock")
    inv = np.linalg.inv(lab.plan["H"])
    for f in frames:
        # motion_steps places the wrist at the beginning of each 1 ms interval.
        t = max(0, f["ms"]-1)
        j = bisect_right(lab.knots,t)-1
        u = (t-lab.knots[j])/(lab.knots[j+1]-lab.knots[j])
        q0,q1 = (np.array(lab.poses[node][0]) for node in lab.nodes[j:j+2])
        q = q0 + (q1-q0)*u
        f["q"] = q.tolist()
        transforms = []
        for name, angles in (("left",q[:6]), ("right",q[11:])):
            mount = state.sim_config_data["arms"][name]["base_pose_in_world"]
            origin = inv @ pose_matrix(mount["translation"],mount["rpy"])
            links = compute_urdf_chain(state.official_models[name],angles)
            transforms.extend(origin @ links[f"Link_{i}"] for i in range(7))
        settings = dict(state.sim_config_data["arms"]["left"]["instrument"],q=q[6:11])
        chain = instrument_geometry(settings,transforms[6])["chain"]
        transforms.extend(chain[k] for k in ("base_link","link_roll_1","link_yaw_2","link_pitch_3","link_yaw_4"))
        for a in transforms:
            f["transforms"].append([*a[:3,:3].ravel().tolist(),*a[:3,3].tolist()])
        f["transforms"].append(f["transforms"][lab.m.body("wrist").id])


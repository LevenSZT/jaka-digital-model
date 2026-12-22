"""Replay the audited candidate path with two torque-limited CAD jaws and a free ring."""
import argparse
import csv
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pico_teleop.sim.instrument import instrument_geometry
from pico_teleop.sim.official_urdf_state import official_tool_geometry
from pico_teleop.sim.solid_tools import local_tcp, solid_tool_geometry, tool_parts
from pico_teleop.webxr_server import WebXRState
from scripts.check_left_ring_task import WAYPOINT_SECONDS
from scripts.ring_cad_parts import JAWS, cad_parts
from scripts.virtual_needle import build_needle


def numbers(values):
    return " ".join(f"{v:.12g}" for v in np.ravel(values))


def model_for(plan, state, out, friction, torque, dt, stiffness, rolling, mass_kg, moving_right=False, needle_yaw=None):
    cfg = state.sim_config_data
    settings = cfg["arms"]["left"]["instrument"]
    urdf = ET.parse(ROOT / settings["urdf"])
    xml = ET.Element("mujoco")
    add = ET.SubElement
    add(xml, "compiler", angle="radian")
    add(xml, "option", timestep=str(dt), gravity="0 0 -9.81", integrator="implicitfast",
        cone="elliptic", iterations="100")
    add(add(xml, "default"), "geom", friction=f"{friction} 0.0001 0.00001", solref="0.004 1")
    asset = add(xml, "asset")
    world = add(xml, "worldbody")
    ring = np.array(plan["ring_center_m"])
    peg = np.array(plan["peg_base_m"])
    top = plan["platform_top_z_m"]
    radius, tube = plan["ring_major_radius_m"], plan["ring_tube_radius_m"]
    add(world, "geom", name="platform", type="box", pos=numbers([*((ring + peg)[:2]/2), top-.004]),
        size=".065 .0525 .004")
    radial = np.array(cfg["rcm"]["left"]["position"]) - ring
    if needle_yaw is None:
        add_ring_fixture(world,ring,peg,top,radius,tube,plan["peg_height_m"],plan["peg_radius_m"],radial,mass_kg)
    else:
        horizontal = np.r_[radial[:2]/np.linalg.norm(radial[:2]),0.]
        build_needle(world,plan,horizontal,needle_yaw,numbers)
    return finish_model(xml,asset,world,urdf,cfg,out,torque,stiffness,friction,rolling,moving_right)


def add_ring_fixture(world,ring,peg,top,radius,tube,height,peg_radius,radial,mass_kg):
    add = ET.SubElement
    add(world, "geom", name="peg", type="cylinder", pos=numbers(peg + [0, 0, height/2]),
        size=numbers([peg_radius, height/2]))
    for i, angle in enumerate(np.arctan2(radial[1], radial[0]) + np.deg2rad([85,180,275])):
        xy = ring[:2] + radius*np.array([np.cos(angle), np.sin(angle)])
        h = ring[2]-tube-top
        add(world, "geom", name=f"support{i}", type="cylinder", size=numbers([.0025,h/2]),
            pos=numbers([*xy,top+h/2]))
    rb = add(world, "body", name="ring", pos=numbers(ring))
    add(rb, "freejoint")
    rim = radius*np.array([[np.cos(a),np.sin(a),0] for a in np.arange(32)*2*np.pi/32])
    for i, p in enumerate(rim):
        add(rb, "geom", type="capsule", size=str(tube), fromto=numbers([p,rim[(i+1)%32]]),
            mass=str(mass_kg/32), rgba=".95 .48 .09 1")


def finish_model(xml,asset,world,urdf,cfg,out,torque,stiffness,friction,rolling,moving_right):
    add = ET.SubElement
    root = add(world, "body", name="wrist", gravcomp="1")
    add(root, "freejoint", name="wrist_path")
    # The prescribed flange supplies both pose and twist to the contact solver.
    add(root, "inertial", pos="0 0 0", mass="1", diaginertia=".01 .01 .01")
    actuator = add(xml, "actuator")
    details = {}
    for name in JAWS:
        joint = next(j for j in urdf.findall("joint") if j.find("child").get("link")==name)
        origin = joint.find("origin")
        if np.any(np.fromstring(origin.get("rpy"), sep=" ")):
            raise ValueError("Nonzero hinge origin rotation requires conversion")
        body = add(root, "body", name=name, pos=origin.get("xyz"))
        limit = joint.find("limit")
        bounds = limit.get("lower")+" "+limit.get("upper")
        add(body, "joint", name=name, axis=joint.find("axis").get("xyz"), range=bounds,
            damping=".00015", armature=".000001")
        parts, digest = cad_parts(name, out)
        details[name] = {"parts":len(parts),"stl_sha256":digest}
        for i, vertices in enumerate(parts):
            key = f"{name}_{i}"
            add(asset, "mesh", name=key, vertex=numbers(vertices))
            attrs = dict(condim="6", friction=f"{friction} {rolling} {rolling}") if rolling else {}
            add(body, "geom", type="mesh", mesh=key, density="7800", **attrs)
        add(actuator, "position", joint=name, kp=str(stiffness), ctrlrange=bounds,
            forcerange=numbers([-torque,torque]))
    add(add(xml,"contact"), "exclude", body1=JAWS[0], body2=JAWS[1])
    if moving_right:
        tool = add(world, "body", name="right_tool", mocap="true")
        spec = cfg["arms"]["right"]["solid_tool"]
        add(tool, "site", name="right_tip", pos=numbers(local_tcp(spec)), size=".0005")
        for part in tool_parts(spec)[0]:
            key = "right_"+part["name"]
            vertices = np.unique(part["triangles"].reshape(-1,3), axis=0)
            add(asset, "mesh", name=key, vertex=numbers(vertices))
            add(tool, "geom", name=key, type="mesh", mesh=key, pos=numbers(part["xyz"]),
                rgba=".16 .65 .75 1")
    return mj.MjModel.from_xml_string(ET.tostring(xml,encoding="unicode")), details


def wrist_pose(state, q):
    cfg = state.sim_config_data
    settings = cfg["arms"]["left"]["instrument"]
    flange = official_tool_geometry(cfg,state.official_models["left"],"left",q[:6])["link6"]
    tool = instrument_geometry(dict(settings,q=q[6:]),flange)
    return tool["chain"]["link_pitch_5"]


def right_base_pose(state, q):
    spec = state.sim_config_data["arms"]["right"]["solid_tool"]
    flange = official_tool_geometry(state.sim_config_data,state.official_models["right"],"right",q)["link6"]
    return solid_tool_geometry(spec,flange)["base"]


def motion_steps(model, data, pose, target, command, close, duration, right_motion=None, *, ramp_start=False):
    wrist_joint = model.joint("wrist_path").id
    wp = model.jnt_qposadr[wrist_joint]
    wv = model.jnt_dofadr[wrist_joint]
    dt = model.opt.timestep
    steps = max(1, int(np.ceil(duration/dt)))
    fractions = np.arange(steps)/steps
    if ramp_start:
        fractions = fractions**2
    quats = Slerp([0,1],Rotation.from_matrix([pose[:3,:3],target[:3,:3]]))(fractions).as_quat()[:,[3,0,1,2]]
    pos = pose[:3,3] + fractions[:,None]*(target[:3,3]-pose[:3,3])
    twist = np.r_[target[:3,3]-pose[:3,3],
                  Rotation.from_matrix(pose[:3,:3].T @ target[:3,:3]).as_rotvec()] / (steps*dt)
    if right_motion is not None:
        start, end = right_motion
        mocap = model.body_mocapid[model.body("right_tool").id]
        right_quat = Slerp([0,1],Rotation.from_matrix([start[:3,:3],end[:3,:3]]))(fractions).as_quat()
    for k, (xyz, quat) in enumerate(zip(pos,quats), 1):
        if right_motion is not None:
            data.mocap_pos[mocap] = start[:3,3] + fractions[k-1]*(end[:3,3]-start[:3,3])
            data.mocap_quat[mocap] = right_quat[k-1,[3,0,1,2]]
        data.qpos[wp:wp+7] = np.r_[xyz,quat]
        data.qvel[wv:wv+6] = twist * ((2*k-1)/steps) if ramp_start else twist
        data.ctrl[:] = command + (k/steps)*(close-command)
        mj.mj_step(model,data)
        yield k == steps


def peg_inside_ring(plan, center, normal):
    peg = np.array(plan["peg_base_m"])
    if abs(normal[2]) < 1e-6:
        return False
    z = center[2]-np.dot(normal[:2],peg[:2]-center[:2])/normal[2]
    hole = plan["ring_major_radius_m"]-plan["ring_tube_radius_m"]
    return bool(peg[2]<z<peg[2]+plan["peg_height_m"] and
                np.linalg.norm(np.r_[peg[:2],z]-center)+plan["peg_radius_m"]/abs(normal[2])<hole)


def simulate(plan, result, state, out, args):
    cache = ROOT / "outputs/workspace/ring_physics"
    cache.mkdir(parents=True, exist_ok=True)
    moving_right = any("right_path_rad" in s for s in result["stages"])
    model, details = model_for(plan,state,cache,args.friction,args.torque_nm,args.dt,args.kp,args.rolling_m,args.mass_g/1000,moving_right)
    data = mj.MjData(model)
    pose = wrist_pose(state,result["start_q_rad"])
    command = 0.
    ring_id = model.body("ring").id
    jaws = {model.body(n).id for n in JAWS}
    right_pose = right_base_pose(state,result["right_park_q_rad"]) if moving_right else None
    right_body = model.body("right_tool").id if moving_right else None
    right_contacts = set()
    records, rows = {}, []
    frames = []
    if args.record_gif:
        from PIL import Image, ImageDraw
        model.vis.map.znear = .0005
        model.vis.headlight.ambient[:] = .55
        model.vis.headlight.diffuse[:] = .85
        camera = mj.MjvCamera()
        camera.lookat[:] = (np.array(plan["ring_center_m"]) + plan["peg_base_m"]) / 2
        camera.lookat[2] += .018
        camera.distance, camera.azimuth, camera.elevation = .21, 60, -30
        if moving_right:
            tip = official_tool_geometry(state.sim_config_data,state.official_models["right"],
                                         "right",result["right_park_q_rad"])["tip"]
            camera.distance += float(np.linalg.norm(tip-camera.lookat))
            camera.lookat[:] = .7*camera.lookat + .3*tip
        renderer = mj.Renderer(model, height=320, width=480)
    def move(stage, target, close, duration, right_target=None):
        nonlocal pose, command, right_pose
        if right_target is None:
            right_target = right_pose
        right_motion = (right_pose,right_target) if moving_right else None
        stats = records.setdefault(stage,dict(steps=0,bilateral_steps=0,max_penetration_m=0.,
                                                peak_jaw_normal_force_n=0.))
        for last in motion_steps(model,data,pose,target,command,close,duration,right_motion):
            if args.record_gif and data.time >= len(frames)/20:
                renderer.update_scene(data, camera=camera)
                frame = Image.fromarray(renderer.render())
                ImageDraw.Draw(frame).text((8,8), f"{data.time:.2f} s   {stage}", fill="white")
                frames.append(frame)
            touching = set()
            fixture = set()
            for idx, contact in enumerate(data.contact):
                g1,g2 = contact.geom
                b1,b2 = model.geom_bodyid[[g1,g2]]
                if moving_right and right_body in (b1,b2) and contact.dist <= 0:
                    right_contacts.add(model.body(b2 if b1==right_body else b1).name)
                if ring_id not in (b1,b2):
                    continue
                other = g2 if b1==ring_id else g1
                force = np.zeros(6)
                mj.mj_contactForce(model,data,idx,force)
                if force[0] <= 0:
                    continue
                stats["max_penetration_m"] = max(stats["max_penetration_m"],-float(contact.dist))
                body = model.geom_bodyid[other]
                if body in jaws:
                    touching.add(body)
                    stats["peak_jaw_normal_force_n"] = max(stats["peak_jaw_normal_force_n"],float(force[0]))
                else:
                    fixture.add(model.geom(other).name)
            stats["bilateral_steps"] += int(touching==jaws)
            stats["steps"] += 1
            # Free joint is first in the model. Its state is read only.
            center = data.qpos[:3].copy()
            axis = Rotation.from_quat(data.qpos[[4,5,6,3]]).as_matrix()[:,2]
            stats.update(end_center_m=center.tolist(),end_normal=axis.tolist(),
                         end_fixture_contacts=sorted(fixture),end_jaw_contacts=len(touching),
                         end_speed_m_s=float(np.linalg.norm(data.qvel[:3])))
            if stats["steps"] % 10 == 1 or last:
                entry = [float(data.time),stage,*center,len(touching),*data.actuator_force]
                if moving_right:
                    entry.extend(data.site("right_tip").xpos.copy())
                rows.append(entry)
        pose, command, right_pose = target, close, right_target
    max_angle = model.actuator_ctrlrange[0,1]
    move("initial_settle",pose,0,.4)
    for stage in result["stages"]:
        name = stage["stage"]
        if name in ("geometric_grasp","release"):
            goal = max_angle if name=="geometric_grasp" and not args.keep_open else 0.
            move(name,pose,goal,.5)
            move(name,pose,goal,.2)
        else:
            points = stage["path_waypoints_rad"]
            if moving_right and len(stage["right_path_rad"]) != len(points):
                raise ValueError(f"Unmatched bilateral waypoints at {name}")
            for i, q in enumerate(points[1:], 1):
                right_target = right_base_pose(state,stage["right_path_rad"][i]) if moving_right else None
                move(name,wrist_pose(state,q),command,stage.get("waypoint_seconds",WAYPOINT_SECONDS),right_target)
    move("settle",pose,command,1.)
    if args.record_gif:
        renderer.close()
        frames[0].save(out/"ring_replay.gif", save_all=True, append_images=frames[1:],
                       duration=50, loop=0)
    peg = np.array(plan["peg_base_m"])
    start = np.array(plan["ring_center_m"])
    final = records["settle"]
    c = np.array(final["end_center_m"])
    n = np.array(final["end_normal"])
    threaded = peg_inside_ring(plan,c,n)
    lift = float(records["lift"]["end_center_m"][2]-start[2])
    carry = ("lift", "transfer", "lower_to_peg")
    checks = dict(grasp=records["geometric_grasp"]["end_jaw_contacts"]==2,
                  retained_contact=all(records[s]["bilateral_steps"] >= .95*records[s]["steps"] for s in carry),
                  lift=lift>.025, transfer=np.linalg.norm(np.array(records["transfer"]["end_center_m"])-np.r_[peg[:2],start[2]+.035])<.01,
                  released=records["release"]["end_jaw_contacts"]==0,
                  settled_on_peg=bool(threaded and "platform" in final["end_fixture_contacts"] and
                                      final["end_speed_m_s"]<.001 and final["end_jaw_contacts"]==0))
    if moving_right:
        checks["right_tool_clear"] = not right_contacts
    with (out/"trajectory.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        fields = ["time_s","stage","x_m","y_m","z_m","jaws_touching","c3_torque_nm","c6_torque_nm"]
        if moving_right:
            fields.extend(["right_tip_x_m","right_tip_y_m","right_tip_z_m"])
        writer.writerow(fields)
        writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    times = [r[0] for r in rows]
    axes[0].plot(times, [(r[4]-start[2])*1000 for r in rows], label="Height above pickup")
    axes[0].plot(times, [1000*np.linalg.norm(np.asarray(r[2:4])-peg[:2]) for r in rows],
                 label="Horizontal distance to peg")
    axes[0].set_ylabel("Distance (mm)")
    axes[0].legend()
    axes[1].step(times, [r[5] for r in rows], where="post")
    axes[1].set(xlabel="Simulation time (s)", ylabel="Jaws contacting ring", yticks=[0,1,2])
    fig.savefig(out/"trajectory.png", dpi=150)
    plt.close(fig)
    return dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},lift_m=lift,
                stages=records,rcm_m=result["rcm_m"],cad=details,mujoco=mj.__version__,
                parameters=dict(dt_s=args.dt,friction=args.friction,torque_limit_nm=args.torque_nm,
                                ring_mass_kg=args.mass_g/1000,hinge_kp_nm_rad=args.kp,keep_open=args.keep_open,
                                jaw_rolling_torsion_m=args.rolling_m),
                moving_right_tool=moving_right,right_contact_bodies=sorted(right_contacts),
                scope="Local free-ring contact replay; prescribed tool paths, assumed torque, friction and inertias. Whole-scene path audited separately.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,default=ROOT/"outputs/workspace/ring_task/ring_task.json")
    parser.add_argument("--result",default="left_path_candidate",help="Name of a passing result in the plan.")
    parser.add_argument("--output-dir",type=Path,default=ROOT/"outputs/workspace/ring_physics")
    parser.add_argument("--friction",type=float,default=.6)
    parser.add_argument("--torque-nm",type=float,default=.004)
    parser.add_argument("--kp",type=float,default=.035,help="Assumed jaw servo stiffness (N m/rad).")
    parser.add_argument("--rolling-m",type=float,default=0,help="Assumed length coefficient for rolling and torsion at jaw contacts.")
    parser.add_argument("--dt",type=float,default=.001)
    parser.add_argument("--mass-g",type=float,default=2.,help="Total free ring mass in grams.")
    parser.add_argument("--record-gif",action="store_true",help="Record the contact replay at 20 fps.")
    parser.add_argument("--keep-open",action="store_true",help="Negative control: replay without closing the jaws.")
    args=parser.parse_args()
    params = [args.friction,args.torque_nm,args.dt,args.kp,args.mass_g]
    if not np.isfinite(params).all() or min(params)<=0 or not np.isfinite(args.rolling_m) or args.rolling_m<0:
        parser.error("Parameters must be finite and positive")
    plan=json.loads(args.plan.read_text(encoding="utf-8"))
    result=next((r for r in plan["results"] if r["name"]==args.result and r["passed"]),None)
    if result is None:
        parser.error(f"No passing result named {args.result!r} in the plan")
    state=WebXRState(sim_config="configs/jaka_multi_arm_official.yaml",joint_state="Jaka-sim/dual_robot_joint_state.yaml",rcm_config="configs/rcm_constraints.yaml")
    args.output_dir.mkdir(parents=True,exist_ok=True)
    report=simulate(plan,result,state,args.output_dir,args)
    (args.output_dir/"physics.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report["checks"],"lift_m",report["lift_m"])

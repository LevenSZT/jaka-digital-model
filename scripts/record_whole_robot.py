"""Record the desktop bilateral demo and audit the actual sampled arm configurations."""
import csv
import argparse
import json
import math
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pico_teleop.webxr_server import WebXRState, JAKA_DESCRIPTION_ROOT
from pico_teleop.sim.official_urdf_state import official_tool_geometry
from pico_teleop.sim.rcm import rcm_residual_vector

FPS, SECONDS, AMPLITUDE = 12, 30, .055
LENGTH = .4  # metres per radian for comparing position and orientation in pose SVD
OUT = ROOT / "outputs/motion_audit_guarded"
W, H = 864, 624


def vector(x):
    return " ".join(str(float(i)) for i in x)


def demo_target(origin, name, t, amplitude=AMPLITUDE):
    # targetFor() in webxr/desktop.html at a fixed 12 Hz (no wall-clock jitter).
    slow = 2*math.pi*t/SECONDS
    phase, side = (0., -1.) if name=="left" else (math.pi, 1.)
    ramp = max(0., min(1., min(t/SECONDS,1-t/SECONDS)/.05))
    return origin + amplitude*ramp**2*(3-2*ramp)*np.array([.55*math.sin(slow+phase),
        side*.85*math.sin(2*slow+phase), .45*math.cos(slow)])


def metrics(state, arm, port, prev, target, ik, frame):
    name = arm["name"]
    q = np.array(arm["q"])
    model = state.official_models[name]
    config = state.sim_config_data
    g = official_tool_geometry(config, model, name, q)
    R = Rotation.from_matrix(g["link6"][:3,:3])
    d = g["shaft_direction"]
    # At the current shaft, the RCM imposes two transverse constraints.
    plane = np.linalg.svd(d.reshape(1,3))[2][1:]
    J, task = [], []
    for i in range(len(q)):
        dq = np.zeros_like(q)
        dq[i] = 1e-5
        lo, hi = [official_tool_geometry(config,model,name,q+offset) for offset in (-dq,dq)]
        dp = hi["tip"]-lo["tip"]
        rot = (Rotation.from_matrix(hi["link6"][:3,:3])*Rotation.from_matrix(lo["link6"][:3,:3]).inv()).as_rotvec()
        def err(a):
            return rcm_residual_vector(a["shaft_point"],a["shaft_direction"],port)
        J.append(np.r_[hi["link6"][:3,3]-lo["link6"][:3,3], LENGTH*rot]/2e-5)
        task.append(np.r_[dp,.35*plane@(err(hi)-err(lo))]/2e-5)
    old_q, old_tip, old_R = prev.get(name,(q,g["tip"],R))
    delta = q-old_q
    lim = np.asarray(model.joint_limits["velocity"])
    vl = np.divide(np.abs(delta)*FPS,lim,out=np.zeros_like(q),where=lim>0)
    joint = int(np.argmax(abs(delta)))
    row = dict(frame=frame,time_s=frame/FPS,arm=name,peak_joint=joint+1,
               joint_step_deg=float(np.rad2deg(abs(delta[joint]))),
               velocity_limit_ratio=float(max(vl)),
               tcp_step_mm=float(1000*np.linalg.norm(g["tip"]-old_tip)),
               rotation_step_deg=float(np.degrees((R*old_R.inv()).magnitude())),
               target_error_mm=float(1000*np.linalg.norm(target-g["tip"])),
               rcm_error_mm=float(1000*np.linalg.norm(rcm_residual_vector(g["shaft_point"],d,port))),
               ik_success=ik.get("success",""),ik_iterations=ik.get("iterations",""),
               accepted=ik.get("accepted",""), step_fraction=ik.get("step_fraction",""),
               reason=ik.get("reason") or "",retry_reasons="|".join(ik.get("retry_reasons",[])))
    for label, jac in (("pose",J),("task",task)):
        s = np.linalg.svd(np.asarray(jac).T,compute_uv=False)
        row[label+"_rcond"] = float(s[-1]/s[0])
        row[label+"_sigma_min"] = float(s[-1])
    # Independent geometric flange Jacobian. A revolute joint's own rotation
    # preserves its local hinge axis and origin.
    transforms = {p["link"]:np.asarray(p["transform"]) for p in arm["meshes"]}
    columns = []
    for joint_def in model.actuated_joints:
        child = transforms[joint_def.child]
        axis = child[:3,:3] @ (joint_def.axis/np.linalg.norm(joint_def.axis))
        columns.append(np.r_[np.cross(axis,g["link6"][:3,3]-child[:3,3]), LENGTH*axis])
    geometric = np.array(columns).T
    if not np.allclose(geometric, np.asarray(J).T, atol=1e-7,rtol=1e-6):
        raise ValueError("Flange Jacobians disagree for "+name)
    row["pose_det"] = float(np.linalg.det(geometric))
    row.update({f"q{i+1}_rad":float(x) for i,x in enumerate(q)})
    row.update({f"tip_{axis}_m":float(v) for axis,v in zip("xyz",g["tip"])})
    row["jump"] = row["joint_step_deg"]>5 or row["tcp_step_mm"]>10 or row["rotation_step_deg"]>10
    prev[name] = (q,g["tip"],R)
    return row


def make_scene(state, snap):
    root = ET.Element("mujoco")
    add = ET.SubElement
    add(add(root,"visual"),"global",offwidth=str(W),offheight=str(H))
    asset,world = add(root,"asset"),add(root,"worldbody")
    add(world,"light",pos="-1 -2 3",dir=".2 .4 -1",directional="true")
    add(world,"geom",type="plane",size="2 2 .1",pos="0 0 -.805",rgba=".22 .27 .29 1")
    for part in (snap["scene_reference"]["pedestal"],snap["frame"]):
        add(world,"geom",type="box",pos=vector(part["center"]),size=vector(np.array(part["size"])/2),rgba=".38 .45 .48 1")
    abdomen = snap["abdomen"]
    add(world,"geom",type="ellipsoid",pos=vector(abdomen["center"]),size=vector(abdomen["radii"]),rgba=".92 .78 .46 .20")
    for name in ("left","right"):
        add(world,"geom",type="sphere",size=".009",pos=vector(snap["rcm"][name]["position"]),rgba=".95 .20 .75 1")
    assets,mesh_names,parts = {},{},[]
    for arm in snap["arms"]:
        for index,p in enumerate(arm["meshes"]):
            url = p["visual_mesh"]
            if not url:
                continue
            if url not in mesh_names:
                mesh = f"mesh{len(mesh_names)}"
                file = mesh+".stl"
                if url in state.solid_tool_assets:
                    content = state.solid_tool_assets[url]
                elif url.startswith("/assets/grip_urdf/"):
                    content = (ROOT/"grip_urdf"/url.removeprefix("/assets/grip_urdf/")).read_bytes()
                else:
                    content = (JAKA_DESCRIPTION_ROOT/url.removeprefix("/assets/jaka_description/")).read_bytes()
                assets[file] = content
                add(asset,"mesh",name=mesh,file=file)
                mesh_names[url] = mesh
            body = add(world,"body",name=f"part{len(parts)}",mocap="true")
            color = p.get("color",arm["color"])
            add(body,"geom",type="mesh",mesh=mesh_names[url],rgba=vector([*color[:3],1]),contype="0",conaffinity="0")
            parts.append((arm["name"],index))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"),assets=assets)
    return model,mujoco.MjData(model),parts


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amplitude-mm", type=float,default=AMPLITUDE*1000)
    parser.add_argument("--output-dir",type=Path)
    args = parser.parse_args()
    amplitude = args.amplitude_mm/1000
    if not np.isfinite(amplitude) or amplitude<=0:
        parser.error("amplitude must be positive and finite")
    OUT = args.output_dir or (OUT if args.amplitude_mm==55 else
                               OUT.with_name(f"motion_audit_guarded_{args.amplitude_mm:g}mm"))
    OUT.mkdir(exist_ok=True,parents=True)
    state = WebXRState(sim_config="configs/jaka_multi_arm_official.yaml",
                       joint_state="Jaka-sim/dual_robot_joint_state.yaml",rcm_config="configs/rcm_constraints.yaml")
    snap = state.set_runtime_rcm_from_current()
    ports = {k:np.array(v["position"]) for k,v in snap["rcm"].items()}
    origins = {a["name"]:np.array(a["tip"]) for a in snap["arms"]}
    model,data,parts = make_scene(state,snap)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [-.30,0,-.13]
    camera.distance,camera.azimuth,camera.elevation = 2.40,14,-14
    font_file = Path("C:/Windows/Fonts/msyh.ttc")
    font = ImageFont.truetype(str(font_file),19)
    title = ImageFont.truetype(str(font_file),27)
    writer = imageio_ffmpeg.write_frames(str(OUT/"whole_robot.mp4"),(1200,H),fps=FPS,codec="libx264",quality=8,macro_block_size=1)
    writer.send(None)
    rows,prev = [],{}
    try:
        with mujoco.Renderer(model,H,W) as renderer:
            for frame in range(SECONDS*FPS+1):
                t = frame/FPS
                targets,ik = dict(origins),{}
                if frame:
                    for name in ("left","right"):
                        targets[name] = demo_target(origins[name],name,t,amplitude)
                        snap = state.solve_control(name,targets[name].tolist(),sample_time=t)
                        ik[name] = snap["ik"]
                arms = {a["name"]:a for a in snap["arms"]}
                measures = {}
                for name,a in arms.items():
                    row = metrics(state,a,ports[name],prev,targets[name],ik.get(name,{}),frame)
                    rows.append(row)
                    measures[name] = row
                transforms = np.array([arms[n]["meshes"][i]["transform"] for n,i in parts])
                data.mocap_pos[:] = transforms[:,:3,3]
                data.mocap_quat[:] = Rotation.from_matrix(transforms[:,:3,:3]).as_quat()[:,[3,0,1,2]]
                mujoco.mj_forward(model,data)
                renderer.update_scene(data,camera=camera)
                img = Image.new("RGB",(1200,H),"#13242e")
                img.paste(Image.fromarray(renderer.render()),(0,0))
                draw = ImageDraw.Draw(img)
                draw.text((885,25),"整机运动审计",font=title,fill="white")
                draw.text((885,73),f"{t:05.2f} s   /   30 s",font=font,fill="white")
                for j,(name,label,color) in enumerate([("left","左臂","#ff9994"),("right","右臂","#91b5ff")]):
                    r = measures[name]
                    y = 135+j*160
                    draw.text((885,y),label+("   ·   步幅超阈" if r["jump"] else ""),font=title,fill=color)
                    for k,s in enumerate([f"最大关节步幅   {r['joint_step_deg']:.2f}°",
                        f"工具尖位移   {r['tcp_step_mm']:.2f} mm",f"位姿雅可比 σmin/σmax   {r['pose_rcond']:.2g}"]):
                        draw.text((885,y+43+k*30),s,font=font,fill="#f0f2f1")
                draw.text((885,478),"绿色   mini 内窥镜臂（固定）",font=font,fill="#86ddb0")
                draw.text((885,520),"粉色   固定 RCM",font=font,fill="#e8a7da")
                draw.text((885,566),"采样 12 Hz · 原始控制输出",font=font,fill="#c7d2d4")
                writer.send(np.asarray(img).tobytes())
                if frame==FPS*5:
                    img.save(OUT/"preview.jpg",quality=93)
    finally:
        writer.close()
    with (OUT/"per_frame.csv").open("w",newline="",encoding="utf-8-sig") as f:
        csvout = csv.DictWriter(f,fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)
    report = dict(fps=FPS,intervals=SECONDS*FPS,frames=SECONDS*FPS+1,amplitude_m=amplitude,
                  runtime_rcm_m={k:v.tolist() for k,v in ports.items()},pose_rotation_scale_m=LENGTH,
                  task="tip position and 2 transverse shaft residuals, weight 0.35, fixed instrument wrist",
                  jump_thresholds=dict(joint_deg=5,tcp_mm=10,rotation_deg=10),
                  near_rcond=.01,rank_loss_rcond=1e-8,arms={})
    for name in origins:
        series = [r for r in rows if r["arm"]==name]
        peaks = {}
        for field in ("joint_step_deg","tcp_step_mm","rotation_step_deg","velocity_limit_ratio","target_error_mm","rcm_error_mm","pose_rcond","task_rcond"):
            extremum = min if field.endswith("rcond") else max
            at = extremum(series,key=lambda r:r[field])
            peaks[field] = dict(value=at[field],time_s=at["time_s"],frame=at["frame"])
        report["arms"][name] = dict(extrema=peaks,jump_frames=[r["frame"] for r in series if r["jump"]],
            flange_det_sign_changes=[[a["frame"],b["frame"]] for a,b in zip(series,series[1:])
                                     if a["pose_det"]*b["pose_det"] < 0],
            tracked_within_3mm=sum(r["target_error_mm"]<=3 for r in series[1:]),
            tcp_travel_mm=sum(r["tcp_step_mm"] for r in series),
            rejected=sum(r["accepted"] is False for r in series),
            substeps=sum(r["accepted"] is True and r["step_fraction"]<1 for r in series),
            pose_near_frames=sum(r["pose_rcond"]<.01 for r in series),
            task_near_frames=sum(r["task_rcond"]<.01 for r in series))
    (OUT/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(report["arms"],indent=2))


if __name__=="__main__":
    main()

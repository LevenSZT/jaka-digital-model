"""Operator-stepped MuJoCo ring exercise, independent of the desktop arm snapshot."""
import base64
import io
import hashlib
import json

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from scripts.check_left_ring_physics import ROOT, JAWS, model_for, motion_steps, peg_inside_ring, wrist_pose, right_base_pose
from scripts.check_left_ring_task import WAYPOINT_SECONDS
from scripts.virtual_needle import MASS_KG, TARGET_RADIUS, TUBE, RADIUS, ANGLE_DEG, YAWS
from pico_teleop.webxr_server import WebXRState


class DesktopRing:
    def __init__(self, layout="nominal", needle_yaw=None, *, baseline_file=None, preparation=None, observe_step=None,
                 object_placement=(0., 0., 0.)):
        if needle_yaw is not None and needle_yaw not in YAWS:
            raise ValueError("Unknown virtual needle orientation")
        self.object_name = "ring" if needle_yaw is None else "needle"
        self.observe_step = observe_step
        self.object_placement = np.asarray(object_placement, dtype=float)
        if self.object_placement.shape != (3,) or not np.isfinite(self.object_placement).all():
            raise ValueError("Object placement requires finite world X/Y offsets in mm and yaw in degrees")
        self.state = WebXRState(sim_config="configs/jaka_multi_arm_official.yaml",
                                joint_state="Jaka-sim/dual_robot_joint_state.yaml",
                                rcm_config="configs/rcm_constraints.yaml")
        baseline = json.loads((baseline_file or ROOT/"configs/desktop_ring_baseline.json").read_text(encoding="utf-8"))
        layouts = baseline["layouts"]
        if needle_yaw is not None:
            layouts = {**layouts,**baseline.get("needle_layouts",{})}
        source = layouts[layout]
        raw = (ROOT/source).read_bytes()
        self.plan = json.loads(raw)
        path = next((p for p in self.plan["results"] if p["name"]=="moving_right_ring" and p["passed"]), None)
        selection = json.loads((ROOT/baseline["selection"]).read_bytes())
        if (path is None or self.plan["layout"] != layout or self.plan["start_candidate"] != baseline["start_candidate"]
                or not np.array_equal([path["rcm_m"],path["right_rcm_m"]],selection["ports_m"])):
            raise ValueError("Desktop ring baseline mismatch")
        self.baseline = dict(label=baseline["label"], layout=layout, frame=baseline["frame"], units=baseline["units"],
                             ports_m=selection["ports_m"], candidate=self.plan["start_candidate"],
                             left_arm_start_rad=path["start_q_rad"][:6], wrist_start_rad=path["start_q_rad"][6:],
                             right_arm_start_rad=path["right_park_q_rad"], source=source,
                             sha256=hashlib.sha256(raw).hexdigest())
        self.baseline["task"] = self.object_name
        if needle_yaw is not None:
            self.baseline.update(needle_yaw_deg=needle_yaw, radius_m=RADIUS, tube_radius_m=TUBE,
                                 mass_kg=MASS_KG, arc_deg=ANGLE_DEG,target_radius_m=TARGET_RADIUS,
                                 release_height_m=self.plan["release_height_m"], model="free blunt virtual arc")
        self.start = wrist_pose(self.state, path["start_q_rad"])
        self.right_start = right_base_pose(self.state,path["right_park_q_rad"])
        self.preparation = preparation
        if preparation is not None:
            target = np.r_[path["start_q_rad"][:6], path["right_park_q_rad"], path["start_q_rad"][6:]]
            start = np.asarray(preparation["start_rad"])
            if (not preparation["passed"] or preparation["origin"] != "archived_task_center"
                    or not np.array_equal(preparation["end_rad"], target)
                    or not np.array_equal(start[:6], target[:6]) or not np.array_equal(start[12:], target[12:])):
                raise ValueError("Preparation and task endpoints do not match")
        self.moves = []
        for stage in path["stages"]:
            if "path_waypoints_rad" in stage:
                pairs = zip(stage["path_waypoints_rad"][1:],stage["right_path_rad"][1:],strict=True)
                poses = [(wrist_pose(self.state,l),right_base_pose(self.state,r)) for l,r in pairs]
                self.moves.append((stage["stage"],poses,stage.get("waypoint_seconds",WAYPOINT_SECONDS)))
        cache = ROOT/"outputs/workspace/ring_physics"
        cache.mkdir(exist_ok=True, parents=True)
        self.model, _ = model_for(self.plan,self.state,cache,friction=.6,torque=.02,dt=.001,
                                  stiffness=.25,rolling=.002,mass_kg=.002,moving_right=True,needle_yaw=needle_yaw)
        self.model.vis.map.znear = .0005
        self.model.vis.headlight.ambient[:] = .55
        self.model.vis.headlight.diffuse[:] = .85
        self.revision = 0
        self.reset()

    def reset(self):
        self.data = mj.MjData(self.model)
        if np.any(self.object_placement):
            body = self.model.body(self.object_name).id
            adr = self.model.jnt_qposadr[self.model.body_jntadr[body]]
            self.data.qpos[adr:adr+2] += self.object_placement[:2]/1000
            angle = np.deg2rad(self.object_placement[2])/2
            self.data.qpos[adr+3:adr+7] = [np.cos(angle), 0., 0., np.sin(angle)]
        self.index = 0
        self.pose = self.start
        self.right_pose = (self.right_start if self.preparation is None else
                           right_base_pose(self.state, self.preparation["start_rad"][6:12]))
        self.command = 0.
        self.last = "start"
        self.grasp_local = None
        self.max_slip_mm = 0.
        self.carry_steps = self.two_jaw_steps = 0
        self.right_contact_steps = 0
        self.move(self.pose,0,.4)
        if self.preparation is not None:
            self.last = "preparation"
            self.run_preparation()
            self.last = "start"
        self.right_origin = self.data.site("right_tip").xpos.copy()
        self.initial_com = self.data.body(self.object_name).xipos.copy()
        self.history = []

    def run_preparation(self):
        start = np.asarray(self.preparation["start_rad"][6:12])
        delta = np.asarray(self.preparation["end_rad"][6:12]) - start
        dt = self.model.opt.timestep
        steps = int(np.ceil(self.preparation["timing"]["duration_s"]/dt))
        for k in range(1, steps+1):
            u = k / steps
            blend = u**3 * (10 - 15*u + 6*u*u)
            target = right_base_pose(self.state, start + blend*delta)
            self.move(self.pose, 0, dt, target)
        self.preparation_seconds = steps * dt

    def move(self, pose, close, duration, right=None, *, ramp_start=False):
        right = self.right_pose if right is None else right
        for _ in motion_steps(self.model,self.data,self.pose,pose,self.command,close,duration,(self.right_pose,right),
                              ramp_start=ramp_start):
            if self.object_name=="needle":
                self.measure_needle_step()
            if self.observe_step is not None:
                self.observe_step(self)
        self.pose, self.command = pose, close
        self.right_pose = right

    def local_center(self):
        wrist = self.data.body("wrist")
        return wrist.xmat.reshape(3,3).T @ (self.data.body(self.object_name).xipos-wrist.xpos)

    def measure_needle_step(self):
        carry = self.last in ("lift","transfer","lower_to_peg")
        touching = set()
        right_contact = False
        for i,c in enumerate(self.data.contact):
            bodies = self.model.geom_bodyid[c.geom]
            if c.dist > 0:
                continue
            if self.model.body("right_tool").id in bodies:
                right_contact = True
            if carry and self.model.body("needle").id in bodies:
                force = np.zeros(6)
                mj.mj_contactForce(self.model,self.data,i,force)
                if force[0]>0:
                    touching.update(self.model.body(b).name for b in bodies)
        self.right_contact_steps += int(right_contact)
        if carry:
            self.carry_steps += 1
            self.two_jaw_steps += int(all(j in touching for j in JAWS))
            if self.grasp_local is not None:
                slip = 1000*np.linalg.norm(self.local_center()-self.grasp_local)
                self.max_slip_mm = max(self.max_slip_mm,float(slip))

    def apply(self, action):
        if action == "reset":
            self.reset()
        elif action == "next" and self.index < len(self.moves):
            self.last, poses, duration = self.moves[self.index]
            for i,(pose,right) in enumerate(poses):
                ramp = self.preparation is not None and self.index == 0 and i == 0
                self.move(pose,self.command,2*duration if ramp else duration,right,ramp_start=ramp)
            self.index += 1
        elif action in ("open","close"):
            self.last = action
            goal = self.model.actuator_ctrlrange[0,1] if action=="close" else 0.
            self.move(self.pose,goal,.5)
            self.move(self.pose,goal,.2)
            if self.object_name=="needle":
                self.grasp_local = self.local_center() if action=="close" else None
        elif action == "settle":
            self.move(self.pose,self.command,1.)
            self.last = action
        else:
            raise ValueError("当前没有可执行的动作")
        self.revision += 1
        if action != "reset":
            self.history.append(self.metrics())

    def snapshot(self):
        camera = mj.MjvCamera()
        camera.lookat[:] = (np.array(self.plan["ring_center_m"])+self.plan["peg_base_m"])/2
        camera.lookat[2] += .018
        camera.distance, camera.azimuth, camera.elevation = .21+np.linalg.norm(self.right_origin-camera.lookat),60,-30
        camera.lookat[:] = .7*camera.lookat + .3*self.right_origin
        with mj.Renderer(self.model,height=400,width=600) as renderer:
            renderer.update_scene(self.data,camera=camera)
            buffer = io.BytesIO()
            Image.fromarray(renderer.render()).save(buffer,format="JPEG",quality=88)
        return dict(**self.metrics(), baseline=self.baseline, history=self.history,
                    image=base64.b64encode(buffer.getvalue()).decode("ascii"))

    def metrics(self):
        data, model = self.data,self.model
        center = data.qpos[:3]
        normal = Rotation.from_quat(data.qpos[[4,5,6,3]]).as_matrix()[:,2]
        ring_id = model.body(self.object_name).id
        contacts = set()
        for i, contact in enumerate(data.contact):
            a,b = contact.geom
            if ring_id not in model.geom_bodyid[[a,b]]:
                continue
            force = np.zeros(6)
            mj.mj_contactForce(model,data,i,force)
            if force[0] > 0:
                other = b if model.geom_bodyid[a]==ring_id else a
                contacts.add(model.body(model.geom_bodyid[other]).name or "")
                contacts.add(model.geom(other).name or "")
        jaws = len(contacts.intersection(JAWS))
        stable = self.last=="settle" and jaws==0 and "platform" in contacts and np.linalg.norm(data.qvel[:3])<.001
        if self.object_name=="needle":
            com = data.body("needle").xipos
            error = 1000*np.linalg.norm(com[:2]-data.site("drop_target").xpos[:2])
            lifted = any(r["last"]=="lift" and r["lift_mm"]>25 and r["jaws"]==2 for r in self.history)
            carried = any(r["last"]=="transfer" and r["jaws"]==2 for r in self.history)
            retained = self.two_jaw_steps/max(1,self.carry_steps)
            angular_speed = float(np.linalg.norm(data.qvel[3:6]))
            passed = bool(stable and angular_speed < .1 and error<=1000*TARGET_RADIUS and lifted and carried and retained>=.95
                          and self.right_contact_steps==0 and self.index==len(self.moves))
            obj = dict(placed=passed,needle_center_m=com.tolist(),needle_quat_wxyz=data.qpos[3:7].tolist(),
                       target_error_mm=error,max_carry_slip_mm=self.max_slip_mm,
                       bilateral_carry_fraction=retained,right_contact_steps=self.right_contact_steps,
                       end_angular_speed_rad_s=angular_speed,
                       lift_mm=1000*(com[2]-self.initial_com[2]))
        else:
            obj = dict(seated=bool(stable and peg_inside_ring(self.plan,center,normal)),ring_center_m=center.tolist(),
                       lift_mm=1000*(center[2]-self.plan["ring_center_m"][2]))
        return dict(revision=self.revision,last=self.last,phase=self.index,total=len(self.moves),
                    next=self.moves[self.index][0] if self.index<len(self.moves) else None,
                    time_s=float(data.time),jaws=jaws,**obj,
                    right_insertion_mm=1000*float((data.site("right_tip").xpos-self.right_origin)@self.right_start[:3,2]))

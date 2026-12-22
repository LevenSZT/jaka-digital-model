"""Run four independent continuous tabletop trials and record one synchronized demonstration."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pico_teleop.sim.official_urdf_state import official_arm_state_to_json
from scripts.check_prepared_ring import inputs, run
from scripts.compare_desktop_ports import write
from scripts.record_whole_robot import make_scene


class Recorder:
    def __init__(self, folder, stack):
        self.folder, self.stack = folder, stack
        self.frames = 0
        self.phase = None

    def initialize(self, scene):
        snap = scene.state.sim_state()
        for arm, port in zip(("left", "right"), scene.baseline["ports_m"]):
            snap["rcm"][arm]["position"] = port
        self.model, self.data, self.parts = make_scene(scene.state, snap)
        self.arms = {a["name"]:a for a in snap["arms"]}
        self.wide = self.stack.enter_context(mj.Renderer(self.model, 360, 480))
        self.detail = self.stack.enter_context(mj.Renderer(scene.model, 360, 480))
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = [-.35,0,-.14]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 2., 14,-14
        self.close = mj.MjvCamera()
        self.close.lookat[:] = (np.array(scene.plan["ring_center_m"])+scene.plan["peg_base_m"])/2
        self.close.distance, self.close.azimuth, self.close.elevation = .24, 58,-33
        self.writer = imageio_ffmpeg.write_frames(str(self.folder/"transfer.mp4"), (960,416),
                                                  fps=12, codec="libx264", quality=8, macro_block_size=1)
        self.writer.send(None)
        self.stack.callback(self.writer.close)
        self.font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",18)
        self.path, = scene.plan["results"]
        self.stages = {s["stage"]:s for s in self.path["stages"] if "path_waypoints_rad" in s}
        self.qr = np.array(scene.preparation["start_rad"][6:12])
        self.ql = np.array(self.path["start_q_rad"])

    def __call__(self, scene):
        time = scene.data.time
        if self.phase != scene.last:
            self.phase, self.begin = scene.last, time-scene.model.opt.timestep
        if time+1e-9 < self.frames/12:
            return
        if not self.frames:
            self.initialize(scene)
        dt = scene.model.opt.timestep
        elapsed = time-self.begin
        if self.phase == "preparation":
            duration = np.ceil(scene.preparation["timing"]["duration_s"]/dt)*dt
            u = min(1.,elapsed/duration)
            start = np.array(scene.preparation["start_rad"][6:12])
            self.qr = start + u**3*(10-15*u+6*u*u)*(np.array(self.path["right_park_q_rad"])-start)
        stage = self.stages.get(self.phase)
        if stage:
            points = np.array(stage["path_waypoints_rad"])
            right = np.array(stage["right_path_rad"])
            sec = stage["waypoint_seconds"]
            duration = np.ceil(sec/dt)*dt
            first = np.ceil(2*sec/dt)*dt if self.phase=="approach" else duration
            fraction = ((elapsed/first)**2 if self.phase=="approach" else elapsed/first) if elapsed<first else 1+(elapsed-first)/duration
            i = min(int(fraction),len(points)-2)
            t = np.clip(fraction-i,0,1)
            self.ql, self.qr = points[i]+t*(points[i+1]-points[i]), right[i]+t*(right[i+1]-right[i])
        elif self.phase not in ("preparation","start"):
            # At a stationary action, use the last completed move's exact endpoint.
            previous = self.stages[scene.moves[scene.index-1][0]]
            self.ql, self.qr = np.array(previous["path_waypoints_rad"][-1]), np.array(previous["right_path_rad"][-1])
        cfg = scene.state.sim_config_data
        old = cfg["arms"]["left"]["instrument"]["q"]
        try:
            cfg["arms"]["left"]["instrument"]["q"] = self.ql[6:].tolist()
            for name,q in (("left",self.ql[:6]),("right",self.qr)):
                self.arms[name] = official_arm_state_to_json(name,cfg,scene.state.official_models[name],q)
        finally:
            cfg["arms"]["left"]["instrument"]["q"] = old
        matrices = np.array([self.arms[n]["meshes"][i]["transform"] for n,i in self.parts])
        self.data.mocap_pos[:] = matrices[:,:3,3]
        self.data.mocap_quat[:] = Rotation.from_matrix(matrices[:,:3,:3]).as_quat()[:,[3,0,1,2]]
        mj.mj_forward(self.model,self.data)
        img = Image.new("RGB",(960,416),"#202d38")
        for x, view, data, cam in ((0,self.wide,self.data,self.cam),(480,self.detail,scene.data,self.close)):
            view.update_scene(data,camera=cam)
            img.paste(Image.fromarray(view.render()),(x,40))
        draw = ImageDraw.Draw(img)
        draw.text((12,8),f"双臂规划轨迹   |   入口 7    {time:.2f} s",font=self.font,fill="white")
        draw.text((492,8),f"自由环接触回放   |   {self.phase}",font=self.font,fill="white")
        self.writer.send(img.tobytes())
        self.frames += 1


def main():
    folder, prep, case, baseline = inputs()
    folder = folder/"four_tasks"
    folder.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        movie = Recorder(folder,stack)
        results = [run(prep,case,baseline,observe_step=movie)]
    results.extend(run(prep,case,baseline,yaw) for yaw in (0,-20,20))
    write(folder/"comparison.json", dict(preparation=prep["origin"], seed_offset_rad=.4,
          layout="long_transfer", frames=movie.frames, fps=12, trials=results))
    table = ["| 工况 | 通过 | 提起 mm | 搬运双瓣接触占比 | 落点误差 mm | 右尖最大阶段末误差 mm |",
             "|---|---|---:|---:|---:|---:|"]
    for r in results:
        end = r["history"][-1]
        lift = next(s["lift_mm"] for s in r["history"] if s["last"]=="lift")
        arc = r["yaw_deg"] is not None
        label = f'弧形工件 {r["yaw_deg"]:+d}°' if arc else '套环'
        contact = f'{end["bilateral_carry_fraction"]:.1%}' if arc else '仅阶段末检查'
        error = f'{end["target_error_mm"]:.2f}' if arc else '套柱判据'
        table.append(f'| {label} | {r["passed"]} | {lift:.2f} | {contact} | {error} | {max(r["marker_errors_mm"].values()):.3f} |')
    (folder/"results.md").write_text("\n".join(table)+"\n",encoding="utf-8")
    if not all(r["passed"] for r in results):
        raise RuntimeError("One or more prepared tasks failed; inspect comparison.json")


if __name__ == "__main__":
    main()

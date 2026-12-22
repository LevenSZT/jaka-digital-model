"""Compare virtual supports using identical motion and matched no-motion holds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.check_prepared_ring import inputs, run
from scripts.compare_desktop_ports import write
from scripts.desktop_ring import DesktopRing
from scripts.check_left_ring_physics import JAWS


class Contacts:
    def __init__(self):
        self.steps = 0
        self.support_steps = 0
        self.jaw_fixture_steps = 0
        self.platform_steps = 0

    def __call__(self, scene):
        if not self.steps:
            model = scene.model
            self.support = {i for i in range(model.ngeom) if model.geom(i).name.startswith("needle_support")}
            self.fixture = self.support | {model.geom("platform").id}
            self.jaws = {i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name in JAWS}
            self.arc = {i for i in range(model.ngeom) if model.geom_bodyid[i] == model.body("needle").id}
        supported = hit = on_table = False
        for i, contact in enumerate(scene.data.contact):
            if contact.dist > 0:
                continue
            force = np.zeros(6)
            mj.mj_contactForce(scene.model, scene.data, i, force)
            if force[0] <= 0:
                continue
            pair = set(contact.geom)
            supported |= bool(pair & self.support and pair & self.arc)
            hit |= bool(pair & self.fixture and pair & self.jaws)
            on_table |= bool(scene.model.geom("platform").id in pair and pair & self.arc)
        self.steps += 1
        self.support_steps += supported
        self.jaw_fixture_steps += hit
        self.platform_steps += on_table


def evaluate(job):
    row, radius, inner, prep, case, folder = job
    before = row["replay"]
    yaw = row["yaw_deg"]
    label = row["label"]
    placement = before["placement_xy_mm_yaw_deg"]
    source = ROOT/before["baseline_file"]
    baseline = json.loads(source.read_bytes())
    plan = json.loads((ROOT/baseline["layouts"]["long_transfer"]).read_bytes())
    dest = folder/f"yaw_{yaw}_{label.replace(' ','_')}_{radius:g}mm"
    plan["arc_support_radius_m"] = radius/1000
    plan["arc_support_inner_angle_deg"] = inner
    write(dest/"plan.json",plan)
    baseline["layouts"]["long_transfer"] = (dest/"plan.json").relative_to(ROOT).as_posix()
    manifest = dest/"baseline.json"
    write(manifest,baseline)
    scene = DesktopRing("long_transfer",yaw,baseline_file=manifest,preparation=prep,object_placement=placement)
    duration = next(h["time_s"] for h in before["history"] if h["last"]=="grasp_pose")-scene.data.time
    # Round to the original number of physics ticks before asking move() to take a ceiling.
    dt = scene.model.opt.timestep
    ticks = round(duration/dt)
    initial = scene.data.qpos[:3].copy()
    requested = scene.model.qpos0[:3].copy()
    requested[:2] += np.array(placement[:2])/1000
    monitor = Contacts()
    scene.observe_step = monitor
    scene.move(scene.pose,0,(ticks-.25)*dt)
    assert ticks == monitor.steps
    drift = float(1000*np.linalg.norm(scene.data.qpos[:3]-requested))
    stable = monitor.support_steps == ticks and not monitor.platform_steps and drift <= 1
    trace = Contacts()
    live = run(prep,case,manifest,yaw,observe_step=trace,object_placement=placement)
    return dict(label=label,yaw_deg=yaw,support_radius_mm=radius,inner_angle_deg=inner,reference_path=before["baseline_file"],
                wait_s=ticks*dt, supported_ticks=monitor.support_steps, ticks=ticks,
                wait_platform_ticks=monitor.platform_steps, final_position_error_mm=drift,
                preparation_position_error_mm=float(1000*np.linalg.norm(initial-requested)),
                stable_on_support=stable, task_passed=live["passed"], jaw_fixture_ticks=trace.jaw_fixture_steps,
                accepted=bool(stable and live["passed"] and not trace.jaw_fixture_steps), replay=live)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outward",action="store_true",help="Move the inner supports farther from the grasp point.")
    outward = parser.parse_args().outward
    folder,prep,case,_ = inputs()
    rows=json.loads((folder/"pickup_correction/comparison.json").read_bytes())["results"]
    out=folder/"arc_support_upgrade"
    if outward:
        out = out/"outward"
    jobs=[(r,radius,55 if outward else 35,prep,case,out) for r in rows if r["yaw_deg"] is not None and r["replay"]
          for radius in ((3.2,) if outward else (1.6,3.2))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(evaluate,jobs))
    write(out/"comparison.json",dict(stability_rule="Continuous load-bearing support during hold, zero platform contact and final origin within 1 mm of placement",
         acceptance="Stable hold, successful task and no force-bearing jaw-to-fixture contact during replay",results=results))


if __name__=="__main__":
    main()

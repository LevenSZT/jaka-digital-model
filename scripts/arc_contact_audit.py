"""Compare virtual arc planning geometry and matched moving/stationary contact traces."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.check_left_ring_physics import model_for, JAWS
from scripts.check_prepared_ring import inputs
from scripts.compare_desktop_ports import write
from scripts.desktop_ring import DesktopRing


def install_geometry(task, *, plan, state, yaw, measured, anchor):
    model, _ = model_for(plan,state,ROOT/"outputs/workspace/ring_physics",.6,.02,.001,.25,.002,.002,
                         moving_right=True,needle_yaw=yaw)
    arc_id = model.body("needle").id
    parts = []
    fixture = trimesh.collision.CollisionManager()
    for i in range(model.ngeom):
        geom = model.geom(i)
        transform = np.eye(4)
        transform[:3,:3] = Rotation.from_quat(geom.quat[[1,2,3,0]]).as_matrix()
        transform[:3,3] = geom.pos
        if model.geom_bodyid[i] == arc_id:
            mesh = trimesh.creation.capsule(height=2*geom.size[1],radius=geom.size[0],count=[12,16])
            mesh.apply_translation(-mesh.bounds.mean(axis=0))
            mesh.apply_transform(transform)
            parts.append(mesh)
        elif geom.name == "platform":
            fixture.add_object("platform",trimesh.creation.box(2*geom.size),transform)
        elif geom.name.startswith("needle_support"):
            fixture.add_object("support_"+geom.name,trimesh.creation.cylinder(
                radius=geom.size[0],height=2*geom.size[1],sections=48),transform)
    if len(parts)!=32:
        raise ValueError("Unexpected number of arc segments")
    obj = trimesh.util.concatenate(parts)
    measured = np.asarray(measured)
    obj.apply_transform(trimesh.transformations.quaternion_matrix(measured[3:7]))
    obj.apply_translation(measured[:3]-anchor)
    task.ring = anchor.copy()
    task.fixture = fixture
    task.object = trimesh.collision.CollisionManager()
    task.object.add_object("ring",obj)


def diagnostic(job):
    old, prep, out = job
    yaw = old["yaw_deg"]
    baseline = ROOT/old["replay"]["baseline_file"]
    placement = old["replay"]["placement_xy_mm_yaw_deg"]
    records = []
    for mode in ("moving","stationary"):
        scene = DesktopRing("long_transfer",yaw,baseline_file=baseline,preparation=prep,object_placement=placement)
        t0 = scene.data.time
        np.testing.assert_allclose(scene.data.qpos[:7],old["replay"]["pose_after_preparation"],atol=1e-7)
        body = scene.model.body("needle").id
        contact_ids = {i for i in range(scene.model.ngeom) if scene.model.geom_bodyid[i]==body}
        supports = {i for i in range(scene.model.ngeom) if scene.model.geom(i).name.startswith("needle_support")}
        jaws = {i for i in range(scene.model.ngeom) if scene.model.body(scene.model.geom_bodyid[i]).name in JAWS}
        samples = []
        def observe(s):
            touch = set()
            for i,c in enumerate(s.data.contact):
                a,b = map(int,c.geom)
                if a not in contact_ids and b not in contact_ids:
                    continue
                force = np.zeros(6)
                mj.mj_contactForce(s.model,s.data,i,force)
                if c.dist<=0 and force[0]>0:
                    touch.add(b if a in contact_ids else a)
            samples.append([s.data.time-t0,bool(touch & supports),bool(touch & jaws),*s.data.qpos[:7].tolist()])
        observe(scene)
        scene.observe_step = observe
        if mode=="moving":
            scene.apply("next")
            steps = len(samples)-1
        else:
            # Use an integer count to match the moving trial's exact physical duration.
            for _ in range(steps):
                scene.move(scene.pose,scene.command,scene.model.opt.timestep)
        if len(samples)!=steps+1:
            raise ValueError("Unmatched contact trace length")
        filename = f"{yaw}_{old['label'].replace(' ','_')}_{mode}.json.gz"
        with gzip.open(out/filename,"wt",encoding="utf-8") as stream:
            json.dump(dict(columns=["elapsed_s","support","jaw","x","y","z","qw","qx","qy","qz"],samples=samples),stream)
        records.append(dict(mode=mode,trace=filename,seconds=samples[-1][0],initial_support=samples[0][1],
                            first_loss_s=next((b[0] for a,b in zip(samples,samples[1:]) if a[1] and not b[1]),None),
                            first_jaw_s=next((a[0] for a in samples if a[2]),None),
                            end_dz_mm=1000*(samples[-1][5]-samples[0][5])))
    return dict(label=old["label"],yaw_deg=yaw,records=records)


def main():
    from scripts.check_pickup_correction import evaluate
    folder,prep,case,baseline = inputs()
    previous = json.loads((folder/"pickup_correction/comparison.json").read_bytes())["results"]
    originals = json.loads((folder/"placement/comparison.json").read_bytes())["trials"]
    by_key = {(r["yaw_deg"],r["label"]):r for r in originals}
    out = folder/"arc_contact_audit"
    out.mkdir(exist_ok=True)
    jobs, controls = [], []
    for r in previous:
        y, label = r["yaw_deg"], r["label"]
        if y is None or label=="center":
            continue
        if r["geometry_failure"]:
            jobs.append((by_key[y,label],by_key[y,"center"]["pose_after_preparation"],prep,case,baseline,out))
        else:
            controls.append((r,prep,out))
    with ProcessPoolExecutor(max_workers=4) as pool:
        traces = list(pool.map(diagnostic,controls))
        write(out/"contact_comparison.json",traces)
        results = list(pool.map(partial(evaluate,arc_geometry=True),jobs))
    write(out/"geometry_comparison.json",results)


if __name__=="__main__":
    main()

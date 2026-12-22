"""Offline unpinned cloth drop test on the stock lab plate (illustrative material).
Usage: .venv/Scripts/python.exe -B scripts/check_flexible_patch.py --out <new_folder>
"""
from pathlib import Path
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
import zipfile

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.dual_lab import PACK, library


def scene(supported, dt):
    if dt not in (.0001, .00005):
        raise ValueError("Unsupported integration step")
    library()
    with zipfile.ZipFile(PACK) as pack:
        original = ET.fromstring(pack.read("rings.xml"))
    root = ET.Element("mujoco")
    ET.SubElement(root, "option", timestep=str(dt), integrator="implicitfast",
                  gravity="0 0 -9.81", iterations="100")
    world = ET.SubElement(root, "worldbody")
    for g in original.findall("worldbody/geom"):
        # Explicit compliance on both sides. Stock rigid geom defaults are
        # too soft when combined with this sub-mm flex contact model.
        g.set("solref", ".0005 1")
        g.set("solimp", ".95 .99 .0005")
        world.append(g)
    peg = world.find("geom[@name='support00']")
    center = np.fromstring(peg.get("pos"), sep=" ") if supported else np.array([-.780,-.005,-.371])
    center[2] = -.356
    cloth = ET.SubElement(world, "flexcomp", name="patch", type="grid", dim="2",
                          count="11 11 1", spacing=".003 .003 .003", radius=".0004",
                          mass=".0004", pos=" ".join(map(str, center)))
    ET.SubElement(cloth, "contact", selfcollide="auto", solref=".0005 1",
                  solimp=".95 .99 .0005", friction=".65 .005 .0001")
    ET.SubElement(cloth, "edge", damping=".001")
    ET.SubElement(cloth, "elasticity", young="10000", poisson=".3", damping=".001",
                  thickness=".0005", elastic2d="both")
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if m.neq or m.nflex != 1 or m.nflexvert != 121 or m.nu:
        raise ValueError("Unexpected flex model")
    return m, center


def drop(supported, dt=.0001, duration=.16):
    m, center = scene(supported, dt)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    frames = [d.flexvert_xpos.copy()]
    hits = set()
    minimum = np.inf
    steps = round(duration/dt)
    for i in range(1, steps+1):
        mj.mj_step(m, d)
        if (abs(d.time-i*dt) > 1e-8 or not np.isfinite(d.qpos).all()
                or any(x.number for x in d.warning)):
            raise RuntimeError(f"unstable at step {i}")
        if d.ncon:
            minimum = min(minimum, d.contact.dist.min())
            for j in np.unique(d.contact.geom):
                if j >= 0:
                    hits.add(m.geom(j).name)
        if i % round(.002/dt) == 0:
            mj.mj_forward(m, d)
            frames.append(d.flexvert_xpos.copy())
    xyz = np.array(frames)
    # Convert to mm relative to the point on the board under the release.
    xyz = (xyz - [center[0],center[1],-.38])*1000
    z = xyz[:,:,2]
    edge = m.flex_edge
    lengths = np.linalg.norm(xyz[:,edge[:,0]]-xyz[:,edge[:,1]], axis=2)
    expected = "support00" if supported else "platform"
    passed = (expected in hits and z.min() >= 0 and minimum >= -.0004 and
              (np.ptp(z[-1]) > 2. if supported else np.ptp(z[-1]) < 1.))
    stats = dict(passed=bool(passed), supported=supported, step_s=dt, time_s=d.time,
                 frames=len(frames), interval_ms=2, contacts=sorted(hits),
                 final_z_range_mm=[z[-1].min(),z[-1].max()],
                 final_height_span_mm=np.ptp(z[-1]),max_height_span_mm=np.ptp(z,axis=1).max(),
                 lowest_vertex_mm=z.min(),peak_edge_strain=abs(lengths/lengths[0]-1).max(),
                 max_overlap_mm=max(0.,-1000*minimum), final_speed_m_s=abs(d.qvel).max())
    return stats, xyz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(out)
    report = {}
    for name, support, dt in [("flat",False,.0001), ("support",True,.0001),
                              ("refined",True,.00005)]:
        stats, xyz = drop(support,dt)
        report[name] = stats
        print(name,stats,flush=True)
        np.save(out/(name+".npy"), xyz)
    z1 = np.load("support.npy")[:,:,2]
    z2 = np.load("refined.npy")[:,:,2]
    report["max_mean_z_change_mm"] = abs(z1.mean(axis=1)-z2.mean(axis=1)).max()
    report["max_vertex_z_change_mm"] = abs(z1-z2).max()
    report["mujoco"] = mj.__version__
    (out/"summary.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")
    if not all(report[k]["passed"] for k in ("flat","support","refined")):
        raise SystemExit(1)
    export_replay(out)


def export_replay(out):
    data = {"summary": json.loads((out/"summary.json").read_text(encoding="utf8"))}
    for name in ("flat", "support", "refined"):
        data[name] = np.round(np.load(out/(name+".npy")), 4).tolist()
    (out/"patch.json").write_text(json.dumps(data, allow_nan=False, separators=(",",":")), encoding="utf8")


if __name__ == "__main__":
    main()

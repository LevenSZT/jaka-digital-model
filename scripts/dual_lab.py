"""Portable, local-only four-post and blunt-arc simulation.

The pack contains verified input paths and geometry, not recorded output frames.
Only the tools have prescribed motion. Free objects always evolve in MuJoCo.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import zipfile

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.check_left_ring_physics import ROOT, JAWS, motion_steps, peg_inside_ring

PACK = ROOT / "configs/dual_lab.zip"
DIGEST = "8c731a29fbb970a3b849327b032ffbc0f1326e32969ad476b3f1346278b64629"
DEFAULT = "C7-BA01"


@lru_cache(maxsize=1)
def library():
    if hashlib.sha256(PACK.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("实验数据包校验失败")
    with zipfile.ZipFile(PACK) as archive:
        data = json.loads(archive.read("plans.json"))
    for name, digest in data["inputs"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError("模型输入发生变化，需要重新核验轨迹 " + name)
    return data


ROW_KEYS = {"rings_"+str(i): i for i in range(-5, 6) if i}


def object_key(delta):
    """Board translation is in H. Only local object offsets affect XML."""
    if len(delta) == 15 and any(delta[3:]):
        return "objects_" + "_".join(map(str, delta[2:]))
    return "rings" if not delta[2] else "rings_"+str(delta[2])


def object_offsets(key):
    if key in ROW_KEYS:
        return (ROW_KEYS[key],)+(0,)*12
    if not key.startswith("objects_") or len(key) > 46:
        return None
    fields = key.split("_")[1:]
    if len(fields) != 13 or any(i not in {str(x) for x in range(-5,6)} for i in fields):
        return None
    return tuple(map(int, fields))


@lru_cache(maxsize=6)
def model(key):
    local = object_offsets(key)
    base = "rings" if local else key
    with zipfile.ZipFile(PACK) as archive:
        xml = archive.read(base + ".xml")
    if hashlib.sha256(xml).hexdigest() != library()["xmls"][base]:
        raise ValueError("场景校验失败")
    if local:
        import xml.etree.ElementTree as ET
        doc = ET.fromstring(xml)
        def move(name, xy, kind="geom"):
            node = doc.find(f"./worldbody/{kind}[@name='{name}']")
            xyz = np.fromstring(node.get("pos"), sep=" ")
            xyz[:2] += np.asarray(xy)*.001
            node.set("pos", " ".join(map(str, xyz)))
        for i, post in enumerate("ABCD"):
            move("peg"+post, [local[1+2*i], local[0]+local[2+2*i]])
        for i in range(2):
            xy = local[9+2*i:11+2*i]
            move(f"ring{i}", xy, "body")
            for j in range(3):
                move(f"support{j}{i}", xy)
        xml = ET.tostring(doc, encoding="utf-8")
    m = mj.MjModel.from_xml_string(xml.decode())
    m.actuator_ctrlrange[:, 0] += .005
    m.actuator_ctrlrange[:, 1] -= .005
    if m.nu != 2 or m.neq or m.opt.timestep != .001:
        raise ValueError("非预期的模型自由度或时钟")
    return m


class Lab:
    def __init__(self, key=DEFAULT, layout_mm=None):
        db = library()
        if key not in db["plans"]:
            raise ValueError("未验证的路线")
        self.key = key
        self.plan = p = db["plans"][key]
        self.poses = db["poses"]
        if layout_mm is not None:
            from scripts.lab_layout import offsets, replan
            delta = offsets(layout_mm)
            if any(delta):
                (self.plan, self.poses) = replan(key, delta)
                p = self.plan
        self.arc = p["task"] == "arc"
        self.m = m = model(p["xml"])
        self.d = mj.MjData(m)
        self.rings = [m.body("ring"+str(i)).id for i in range(2)]
        self.jaws = {m.body(n).id for n in JAWS}
        self.jid = [m.jnt_qposadr[m.joint(n).id] for n in JAWS]
        self.tool = m.body("right_tool").id
        self.platform = m.geom("platform").id
        self.jaw_geoms = np.flatnonzero(np.isin(m.geom_bodyid, list(self.jaws)))
        self.obstacles = np.flatnonzero(m.geom_bodyid == 0)
        self.nearest = None
        self.wrong = [set() if self.arc else {m.geom("peg"+x).id for x in "ABCD" if x != dest}
                      for dest in p["targets"]]
        self.targets = np.array([m.site("drop_target"+str(i)).pos[:2] if self.arc else lane["peg"][:2]
                                 for i, lane in enumerate(p["lanes"])])
        self.timeline = self._compile()
        self.index = self.ms = self.revision = 0
        self.done = False
        self.history = []
        self.issues = set()
        self.first_incident = {}
        self.active = None
        self.trace = []
        self.two = [0, 0]
        self.total = [0, 0]
        self.rest = [False, False]
        self.contacts = [0, 0]
        self.lift = [0., 0.]
        self.last_touch = [-1, -1]
        self.stable = [False, False]
        self.ctrl = 0.
        self.node = p["steps"][0][3][0]
        self.result = None
        # Render the initial state on a separate data instance without advancing time.
        self.preview = mj.MjData(m)
        _, left, right = self.poses[self.node]
        for _ in motion_steps(m, self.preview, np.array(left), np.array(left), 0., 0., .001,
                              (np.array(right), np.array(right))):
            pass

    def _compile(self):
        p = self.plan
        node = p["steps"][0][3][0]
        ctrl = 0.
        seq = [(int(p["order"][0]), "start", [(node, ctrl, .4)])]
        for lane, name, dt, nodes in p["steps"]:
            if name == "settle":
                seq.append((lane, name, [(node, 0., 1.)]))
                ctrl = 0.
                continue
            np.testing.assert_allclose(self.poses[node][0], self.poses[nodes[0]][0], atol=1e-9, rtol=0)
            if name == "lift":
                ctrl = float(self.m.actuator_ctrlrange[0, 1])
                seq.append((lane, "close", [(node, ctrl, .5), (node, ctrl, .2)]))
            if name == "retreat":
                ctrl = .005
                opening = [(node, .015, .2), (node, ctrl, .1)]
                if self.arc:
                    opening.extend([(nodes[1], ctrl, dt), (nodes[1], ctrl, .08)])
                    nodes = nodes[1:]
                else:
                    opening.append((node, ctrl, .2))
                seq.append((lane, "open", opening))
            seq.append((lane, name, [(k, ctrl, dt) for k in nodes[1:]]))
            node = nodes[-1]
        np.testing.assert_array_equal(self.poses[node][0], p["root"])
        return seq

    def _contact(self, lane, name):
        m, d = self.m, self.d
        touch, rest = [set(), set()], [False, False]
        force = np.zeros(6)
        for k, c in enumerate(d.contact):
            if c.dist > 0:
                continue
            ids = set(m.geom_bodyid[c.geom])
            js = ids & self.jaws
            if self.tool in ids:
                self.issues.add("right_contact")
            if all(r in ids for r in self.rings):
                self.issues.add("object_contact")
            if js and self.rings[lane] not in ids:
                self.issues.add("jaw_non_target")
            for h, rid in enumerate(self.rings):
                if rid not in ids:
                    continue
                if self.wrong[h].intersection(c.geom):
                    self.issues.add("wrong_peg")
                if js or self.platform in c.geom:
                    mj.mj_contactForce(m, d, k, force)
                    if force[0] > 0:
                        touch[h].update(js)
                        rest[h] |= self.platform in c.geom
        for issue in self.issues:
            if issue not in self.first_incident:
                self.first_incident[issue] = {"ms": self.ms, "lane": lane, "phase": name}
        self.rest, self.contacts = rest, list(map(len, touch))
        if self.contacts[lane]:
            self.last_touch[lane] = self.ms
        if name in ("lift", "transfer", "lower_to_peg"):
            self.total[lane] += 1
            self.two[lane] += self.contacts[lane] == 2
        self.trace.append([*d.body(self.rings[0]).xipos, *d.body(self.rings[1]).xipos,
                           *self.contacts, *d.qpos[self.jid], d.time])

    def _seated(self, i):
        rid = self.rings[i]
        b = self.d.body(rid)
        off = self.m.jnt_dofadr[self.m.body_jntadr[rid]]
        v = self.d.qvel[off:off+6]
        if self.arc:
            placed = np.linalg.norm(b.xipos[:2]-self.targets[i]) <= .012
        else:
            spec = dict(peg_base_m=self.plan["lanes"][i]["peg"], peg_height_m=.036,
                        ring_major_radius_m=.015, ring_tube_radius_m=.002, peg_radius_m=.004)
            placed = peg_inside_ring(spec, b.xipos, b.xmat.reshape(3, 3)[:, 2])
        return bool(placed and self.rest[i] and not self.contacts[i] and
                    np.linalg.norm(v[:3]) < .001 and np.linalg.norm(v[3:]) < .1)

    def _phase(self):
        lane, name, moves = self.timeline[self.index]
        for node, ctrl, dt in moves:
            _, l, r = self.poses[self.node]
            _, a, b = self.poses[node]
            for _ in motion_steps(self.m, self.d, np.array(l), np.array(a), self.ctrl,
                                  ctrl, dt, (np.array(r), np.array(b))):
                self.ms += 1
                self._contact(lane, name)
                yield
            self.node, self.ctrl = node, ctrl
        if name == "start":
            self.origin = self.d.xmat[self.rings].reshape(-1, 3, 3).copy()
        if name == "lift":
            self.lift[lane] = float((self.d.body(self.rings[lane]).xipos[2] -
                                     self.plan["lanes"][lane]["ring"][2])*1000)
        if name == "settle":
            self.stable[lane] = self._seated(lane)
        self.history.append(dict(lane=lane, phase=name, ms=self.ms, contacts=self.contacts[lane],
                                 since_touch=self.ms-self.last_touch[lane]))
        self.index += 1
        if self.index == len(self.timeline):
            self.done = True
            self.result = self._assess()

    def _assess(self):
        x = np.array(self.trace)
        err = np.linalg.norm(self.d.xipos[self.rings, :2]-self.targets, axis=1)*1000
        digest = hashlib.sha256(np.rint(x[:, :8]*1e9).astype("<i8").tobytes()).hexdigest()
        checks = dict(clock=self.ms == self.plan["ms"] and np.allclose(np.diff(x[:, -1]), .001),
                      finite=np.isfinite(x).all() and np.isfinite(self.d.qpos).all(),
                      jaw_range=x[:, 8:10].min() >= 0 and x[:, 8:10].max() <= np.deg2rad(25),
                      expected_contacts=not self.issues, lift=min(self.lift) > 25,
                      grasp=all(h["contacts"] == (0 if h["phase"] == "open" else 2)
                                for h in self.history if h["phase"] in ("close","lift","transfer","open")),
                      hold=min(self.retained()) >= .95,
                      released=all(self.stable) and all(self._seated(i) for i in (0,1)),
                      continuous=all(np.linalg.norm(np.diff(x[:, j:j+3],axis=0),axis=1).max()<.001 for j in (0,3)),
                      )
        if "preflight" in self.plan:
            checks["geometry"] = True
            if any(abs(v) > 1e-9 for xy in self.plan.get("release_bias_mm", []) for v in xy):
                checks["landing"] = err.max() <= 1.5
        else:
            checks["reference"] = digest == self.plan["trace_hash"]
        yaw = []
        if self.arc:
            rot = self.d.xmat[self.rings].reshape(-1,3,3) @ self.origin.transpose(0,2,1)
            yaw = Rotation.from_matrix(rot).as_euler("zyx", degrees=True)[:,0].tolist()
            checks.update(heading=max(map(abs,yaw))<=5, center=err.max()<=3,
                          clearance=all(h["since_touch"]>=80 for h in self.history if h["phase"]=="open"))
        return dict(passed=all(checks.values()), checks={k:bool(v) for k,v in checks.items()},
                    issues=sorted(self.issues), first_incident=self.first_incident,
                    errors=err.tolist(), yaw=yaw, trace_hash=digest)

    def retained(self):
        return [a/b if b else None for a,b in zip(self.two,self.total)]

    def clearance(self, d):
        """At a display sample find the nearest jaw to a fixed fixture within 5 mm.

        Cull using a lower bound from each jaw mesh bounding sphere to the
        fixture's world AABB, then query MuJoCo's actual convex pieces.
        """
        m, js, ids = self.m, self.jaw_geoms, self.obstacles
        boxes = m.geom_aabb[ids]
        rot = d.geom_xmat[ids].reshape(-1, 3, 3)
        center = d.geom_xpos[ids] + (rot @ boxes[:, :3, None])[..., 0]
        half = (abs(rot) @ boxes[:, 3:, None])[..., 0]
        outside = np.maximum(abs(d.geom_xpos[js, None] - center) - half, 0.)
        lower = np.linalg.norm(outside, axis=2) - m.geom_rbound[js, None]
        i, j = np.where(lower < .005)
        limit, record = .005, None
        segment = np.empty(6)
        for k in np.argsort(lower[i, j]):
            if lower[i[k], j[k]] >= max(0., limit):
                break
            a, b = int(js[i[k]]), int(ids[j[k]])
            dist = mj.mj_geomDistance(m, d, a, b, .005, segment)
            if dist < limit:
                limit = dist
                record = dict(mm=1000*dist, jaw=m.body(m.geom_bodyid[a]).name,
                              fixture=m.geom(b).name, xyz=segment[3:].tolist(), ms=self.ms)
        if record and (self.nearest is None or record["mm"] < self.nearest["mm"]):
            self.nearest = record
        return record

    def frame(self, lane, phase):
        d = self.d if self.ms else self.preview
        orientation = None
        if self.arc and hasattr(self, "origin"):
            rel = d.xmat[self.rings].reshape(-1,3,3) @ self.origin.transpose(0,2,1)
            orientation = dict(yaw_deg=Rotation.from_matrix(rel).as_euler("zyx", degrees=True)[:,0].tolist(),
                               tilt_deg=np.rad2deg(np.arccos(np.clip(rel[:,2,2], -1, 1))).tolist())
        return dict(ms=self.ms, lane=lane, phase=phase, contacts=self.contacts, lift=self.lift.copy(),
                    orientation=orientation,
                    clearance=self.clearance(d) if not self.arc else None,
                    retained=self.retained(), xyz=d.xipos[self.rings].tolist(),
                    transforms=np.column_stack([d.xmat,d.xpos]).tolist())

    def step(self, chunk=False):
        if self.done:
            raise ValueError("本次实验已结束")
        i, name, _ = self.timeline[self.index]
        if self.active is None:
            self.active = self._phase()
        frames = []
        start = self.ms
        end = sum(round(dt*1000) for _,_,dt in self.timeline[self.index][2])
        phase_start = self.history[-1]['ms'] if self.history else 0
        for _ in self.active:
            if self.ms % 40 == 0:
                frames.append(self.frame(i, name))
            if chunk and self.ms-start >= 200 and self.ms < phase_start+end:
                break
        else:
            self.active = None
        if not frames or frames[-1]["ms"] != self.ms:
            frames.append(self.frame(i,name))
        else:
            frames[-1] = self.frame(i,name)
        if self.done and not self.arc:
            self.result["closest_fixture"] = self.nearest
        self.revision += 1
        return frames


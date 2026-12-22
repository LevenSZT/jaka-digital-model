"""Local retargeting for the four-post lab, in metres internally.

Uses the URDF spatial product of exponentials and the bounded pose fit from
the workspace experiments (core.Arm, retarget.Wrist and active.fitpose).
No historical experiment directory is needed at runtime.
"""
from copy import deepcopy
from functools import lru_cache

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from scripts.check_left_ring_task import RingTask
from scripts.compare_dual_rcm import ARMS, PortStudy
from pico_teleop.sim.instrument import instrument_geometry
from pico_teleop.sim.transforms import pose_matrix
from pico_teleop.sim.urdf_model import compute_urdf_chain


class Rejected(ValueError):
    """A specific preflight failure, safe to show to the local operator."""


class ClearanceCollision(Rejected):
    """One raised path can be tried without changing the release or root."""

    def __init__(self, message, stage):
        super().__init__(message)
        self.stage = stage


def offsets(value):
    if (not isinstance(value, list) or len(value) not in (3, 15)
            or any(type(i) is not int or abs(i) > 5 for i in value)):
        raise Rejected("请提供 3 或 15 个偏移值，每项为 −5 到 5 mm 的整数。")
    return tuple(value)


def apply(t, p):
    return t[:, :3, :3] @ p + t[:, :3, 3]


def norm(x):
    return np.linalg.norm(x, axis=-1)


class Chain:
    def __init__(self, study, name, anchor, port):
        self.anchor, self.port = anchor, port
        cfg = study.config["arms"][name]
        model = study.models[name]
        bounds = cfg.get("joint_limits") or study.config["arm_common"]["joint_limits"]
        self.lo = np.maximum(bounds["lower"], model.joint_limits["lower"])
        self.hi = np.minimum(bounds["upper"], model.joint_limits["upper"])
        self.speed = np.minimum(bounds["velocity"], model.joint_limits["velocity"])
        root = pose_matrix(**cfg["base_pose_in_world"])
        links = compute_urdf_chain(model, anchor)
        frames = [root @ links[j.child] for j in model.actuated_joints]
        self.origin = np.array([f[:3, 3] for f in frames])
        self.axis = np.array([f[:3, :3] @ j.axis for f, j in zip(frames, model.actuated_joints)])
        self.axis /= norm(self.axis)[:, None]
        g = study.geometry(name, anchor)
        self.point, self.direction = g["shaft_point"], g["shaft_direction"]
        if name == "left":
            settings = dict(cfg["instrument"], q=[0.] * 5)
            tool = instrument_geometry(settings, g["link6"])
            joints = tool["model"].actuated_joints[:5]
            frames = [tool["chain"][j.child] for j in joints]
            self.w_origin = np.array([f[:3, 3] for f in frames])
            self.w_axis = np.array([f[:3, :3] @ j.axis for f, j in zip(frames, joints)])
            self.end = frames[-1]
            task = RingTask.__new__(RingTask)
            task.settings = settings
            self.grip, _ = task.measure_grip_geometry()
            lim = tool["model"].joint_limits
            self.lo = np.r_[self.lo, lim["lower"][:5]]
            self.hi = np.r_[self.hi, lim["upper"][:5]]

    def fk(self, q):
        rot = Rotation.from_rotvec(((q[:, :6]-self.anchor)[:, :, None]*self.axis)
                                   .reshape(-1, 3)).as_matrix().reshape(-1, 6, 3, 3)
        T = np.zeros((len(q), 6, 4, 4))
        T[:, :, 3, 3] = 1
        T[:, :, :3, :3] = rot
        T[:, :, :3, 3] = self.origin-(rot @ self.origin[None, :, :, None])[..., 0]
        for i in range(1, 6):
            T[:, i] = T[:, i-1] @ T[:, i]
        return T

    def pose(self, q):
        f = self.fk(q)[:, -1].copy()
        d = apply(f, self.point)-self.port
        z = f[:, :3, :3] @ self.direction
        e = d-z*(d*z).sum(axis=1, keepdims=True)
        rotations = Rotation.from_rotvec((q[:, 6:, None]*self.w_axis)
                                         .reshape(-1, 3)).as_matrix().reshape(-1, 5, 3, 3)
        for i, point in enumerate(self.w_origin):
            R = rotations[:, i]
            f[:, :3, 3] += (f[:, :3, :3] @ (point-R @ point)[:, :, None])[..., 0]
            f[:, :3, :3] = f[:, :3, :3] @ R
        wrist = f @ self.end
        return apply(wrist, self.grip), wrist[:, :3, :3], e

    def ratios(self, q, tips):
        # Translational TCP Jacobian plus the two independent transverse
        # components of the RCM constraint. The sixth singular value is null.
        T = self.fk(q)
        z = T[:, -1, :3, :3] @ self.direction
        a = apply(T[:, -1], self.point)
        foot = a+z*((self.port-a)*z).sum(axis=1, keepdims=True)
        axes = (T[:, :, :3, :3] @ self.axis[None, :, :, None])[..., 0]
        pivots = (T[:, :, :3, :3] @ self.origin[None, :, :, None])[..., 0]+T[:, :, :3, 3]
        tip = np.cross(axes, tips[:, None]-pivots)
        rcm = np.cross(axes, foot[:, None]-pivots)
        rcm -= (rcm*z[:, None]).sum(axis=2, keepdims=True)*z[:, None]
        sv = np.linalg.svd(np.concatenate((tip, rcm), axis=2), compute_uv=False)
        return sv[:, 4]/sv[:, 0]


def fit(chain, seed, displacement):
    p, R, e = chain.pose(seed)
    goal = p + displacement

    def residual(x):
        tip, rot, axis = chain.pose(x)
        rv = Rotation.from_matrix(rot @ R.transpose(0, 2, 1)).as_rotvec()
        # Preserve the original residual smoothly at unmodified endpoints.
        return np.column_stack((tip-goal, axis-e, .055*rv, .001*(x-seed)))

    x = seed.copy()
    for _ in range(18):
        r = residual(x)
        J = np.stack([(residual(x+d)-r)*1e6 for d in np.eye(11)*1e-6], axis=2)
        for _ in range(5):
            jt = J.transpose(0, 2, 1)
            dx = np.linalg.solve(jt@J+np.eye(11)*1e-6, -jt@r[:, :, None])[:, :, 0]
            blocked = ((x <= chain.lo+1e-8) & (dx < 0)) | ((x >= chain.hi-1e-8) & (dx > 0))
            if not blocked.any():
                break
            J = np.where(blocked[:, None, :], 0., J)
        dx /= np.maximum(1., abs(dx).max(axis=1, keepdims=True)/.06)
        x = np.clip(x+dx, chain.lo, chain.hi)
        if abs(dx).max() < 1e-7:
            break
    x[~displacement.any(axis=1)] = seed[~displacement.any(axis=1)]
    r = residual(x)
    mm = 1000*norm(r[:, :3]).max()
    deg = np.rad2deg(norm(r[:, 6:9]).max()/.055)
    if not np.isfinite(r).all() or mm > 1.5 or deg > 3:
        raise Rejected(f"夹持点拟合超限，位置 {mm:.3f} mm，角度 {deg:.3f}°")
    return x, mm, deg


def fixture(m, H):
    manager = trimesh.collision.CollisionManager()
    for i in np.flatnonzero(m.geom_bodyid == 0):
        g = m.geom(i)
        mesh = (trimesh.creation.box(2*g.size) if g.name == "platform"
                else trimesh.creation.cylinder(radius=g.size[0], height=2*g.size[1]))
        T = np.eye(4)
        T[:3, 3] = g.pos
        manager.add_object(g.name, mesh, H @ T)
    return manager


def samples(segments, left, right):
    for lane, name, dt, path in segments:
        if not len(path):
            continue
        label = f"{lane+1} / {name}"
        diff = np.abs(np.diff(path, axis=0))
        if np.rad2deg(diff.max()) > 5:
            raise Rejected(label+" 关节步长超过 5°")
        if (diff[:, :6] > dt*left.speed).any() or (diff[:, 11:] > dt*right.speed).any():
            raise Rejected(label+" 关节速度超限")
        closed = name in ("lift", "transfer", "lower_to_peg")
        opening = .24 if closed else 1.
        for a, b in zip(path, path[1:]):
            n = max(1, int(np.ceil(np.rad2deg(abs(b-a).max())/.5)))
            for x in np.linspace(a, b, n, endpoint=False):
                yield label, x, opening
        yield label, path[-1], opening
        if name in ("grasp_pose", "lower_to_peg"):
            for o in np.linspace(.24, 1., 32):
                yield label, path[-1], float(o)


def validate(s, chains, ports, board, segments):
    checks = list(samples(segments, *chains))
    points = np.array([x for _, x, _ in checks])
    if not np.isfinite(points).all():
        raise Rejected("无效的关节指令")
    gap, axis, margin = np.inf, 0., np.inf
    tips = [[], []]
    for label, q, opening in checks:
        s.config["arms"]["left"]["instrument"].update(q=q[6:11].tolist(), gripper_opening=opening)
        for i, (name, x) in enumerate(zip(ARMS, (q[:6], q[11:]))):
            reason, metrics = s.kinematics(name, x, ports[i])
            if reason:
                raise Rejected(f"{label} {name} {reason}")
            tips[i].append(s.geometry(name, x)["tip"])
            axis = max(axis, metrics["rcm_m"])
            margin = min(margin, metrics["rod_margin_m"])
            s.move_meshes(name, x)
            hit, pairs = s.managers[name].in_collision_other(board, return_names=True)
            if hit:
                parts = " / ".join(sorted(pairs)[0])
                message = f"{label} {name} 碰撞 · {parts}"
                if i == 0 and label.endswith(("depart", "retreat")):
                    raise ClearanceCollision(message, label)
                raise Rejected(message)
        reason = s.collision(ARMS)
        if reason:
            raise Rejected(label+" "+reason)
        gap = min(gap, s.managers["left"].min_distance_other(s.managers["right"]))
        if gap < .002:
            raise Rejected(label+" 双臂间隙小于 2 mm")
    ratio = min(chain.ratios(q, np.asarray(tip)).min() for chain, q, tip in
                zip(chains, (points[:, :6], points[:, 11:]), tips))
    if not np.isfinite(ratio) or ratio < .01:
        raise Rejected("任务雅可比奇异值比低于 0.01")
    return dict(samples=len(checks), gap_mm=gap*1000, max_rcm_mm=axis*1000,
                min_rod_mm=margin*1000, min_ratio=ratio)


def shift(name, count, delta, lane=0, target="A", bias_mm=(0., 0.)):
    u = np.linspace(0., 1., count)
    w = u*u*(3-2*u)
    board = np.array([*delta[:2], 0.])*.001
    pick = board.copy()
    drop = board + [0., delta[2]*.001, 0.]
    drop[:2] += np.asarray(bias_mm)*.001
    if len(delta) == 15:
        shifts = np.asarray(delta[3:]).reshape(6, 2)*.001
        pick[:2] += shifts[4+lane]
        drop[:2] += shifts["ABCD".index(target)]
    if name == "approach":
        return w[:, None]*pick
    if name in ("grasp_pose", "lift"):
        return np.tile(pick, (count, 1))
    if name == "transfer":
        return pick+w[:, None]*(drop-pick)
    if name == "lower_to_peg":
        return np.tile(drop, (count, 1))
    if name == "retreat":
        # Match the first part of the withdrawal to the shifted release.
        v = np.clip((u-.3)/.7, 0, 1)
        return (1-v*v*(3-2*v))[:, None]*drop
    return np.zeros((count, 3))


@lru_cache(maxsize=8)
def replan(key, delta):
    try:
        return build(key, delta, None)
    except ClearanceCollision as first:
        try:
            plan, poses = build(key, delta, first.stage)
        except Rejected as second:
            raise Rejected(f"{first}。抬高绕行仍未通过 · {second}") from second
        plan["preflight"]["first_rejection"] = str(first)
        return plan, poses


def place_objects(plan, m):
    """Reject obviously conflicting starts and nominal landing footprints."""
    posts = np.array([m.geom("peg"+c).pos[:2] for c in "ABCD"])
    plan["posts_xy_m"] = posts.tolist()
    starts = np.array([m.body(f"ring{i}").pos[:2] for i in range(2)])
    ends = np.array([posts["ABCD".index(c)] for c in plan["targets"]])
    for i, lane in enumerate(plan["lanes"]):
        lane["peg"][:2] = ends[i].tolist()
        lane["ring"][:2] = starts[i].tolist()
    separation = norm(ends[0]-ends[1])
    if separation < .034-1e-9:
        raise Rejected("两目标柱间距不足 34 mm，放置后两环的外缘会重叠")
    # At tangency even sub-mm settling errors may cause contact. Keep the
    # original pegs and scoring centres. Offset the two release commands only.
    bias = max(0., 35.2-separation*1000)*.5*(ends[0]-ends[1])/separation
    plan["release_bias_mm"] = np.array([bias, -bias]).tolist()
    if norm(starts[0]-starts[1]) < .034-1e-9:
        raise Rejected("两环初始位置重叠")
    if norm(starts[:, None]-posts[None]).min() < .021-1e-9:
        raise Rejected("起始环与目标柱间距不足 21 mm")
    center = np.array(plan["center"][:2])
    releases = ends + np.array(plan["release_bias_mm"])*.001
    if (abs(np.vstack((starts, ends, releases))-center)+.017 > m.geom("platform").size[:2]+1e-9).any():
        raise Rejected("环的起始或目标外缘将超出台面")


def build(key, delta, retry):
    from scripts.dual_lab import library, model, object_key
    offsets(list(delta))
    db = library()
    plan = deepcopy(db["plans"][key])
    if plan["task"] != "ring":
        raise Rejected("可调布局仅适用于双环。")
    plan["layout_mm"] = list(delta)
    plan["xml"] = object_key(delta)
    m = model(plan["xml"])
    H = np.array(plan["H"])
    H[:2, 3] += np.array(delta[:2])*.001
    plan["H"] = H.tolist()
    place_objects(plan, m)
    for field in ("trace_hash", "ref_mm", "acc"):
        plan.pop(field, None)
    s = PortStudy()
    ports = np.array(plan["ports"])
    if any(abs(norm(s.local(p))-1) > 1e-6 for p in ports):
        raise Rejected("入口偏离腹腔椭球")
    s.set_ports(ports)
    root = np.asarray(plan["root"])
    s.config["arms"]["left"]["instrument"].update(q=root[6:11].tolist(), gripper_opening=1.)
    left = Chain(s, "left", root[:6], ports[0])
    right = Chain(s, "right", root[11:], ports[1])
    nodes = [j for _, _, _, ids in plan["steps"] for j in ids]
    q = np.array([db["poses"][j][0] for j in nodes])
    delta_xyz = np.vstack([shift(name, len(ids), delta, lane, plan["targets"][lane],
                                 plan["release_bias_mm"][lane])
                           for lane, name, _, ids in plan["steps"]])
    raised = bool(retry and retry.endswith("depart"))
    if raised:
        # Raise the first departure and blend back into the approach.
        # Both copies of the shared endpoint must get exactly the same pose.
        a, b = [len(st[3]) for st in plan["steps"][:2]]
        for start, size, up in ((0, a, True), (a, b, False)):
            u = np.linspace(0., 1., size)
            w = u*u*(3-2*u)
            delta_xyz[start:start+size, 2] = .006*(w if up else 1-w)
    elif retry:
        # Withdraw vertically before drifting back towards the nominal route.
        start = 0
        for lane, name, _, ids in plan["steps"]:
            if retry == f"{lane+1} / {name}":
                shape = np.sin(np.linspace(0., np.pi, len(ids)))**2
                shape[[0, -1]] = 0.
                delta_xyz[start:start+len(ids), 2] = .006*shape
                break
            start += len(ids)
    q[:, :11], mm, deg = fit(left, q[:, :11], delta_xyz)
    if (q[:, :11] < left.lo).any() or (q[:, :11] > left.hi).any():
        raise Rejected("左臂或腕部关节越界")
    segments, start, offset = [], 0, 0
    refined = []
    prev = root
    for stage in plan["steps"]:
        lane, name, dt, ids = stage
        end = start+len(ids)
        if end > start:
            path = q[start:end]
            if not np.allclose(path[0], prev, atol=1e-9, rtol=0):
                raise Rejected(name+" 两段轨迹不连续")
            if name in ("grasp_pose", "retreat") and np.rad2deg(abs(np.diff(path, axis=0)).max()) > 5:
                # Split all commands in this phase equally. Duration and joint
                # speed are unchanged. Recompute tool FK at every new knot.
                dense = np.empty((len(path)*2-1, path.shape[1]))
                dense[::2] = path
                dense[1::2] = (path[1:]+path[:-1])/2
                path = dense
                stage[2] = dt = dt/2
                refined.append({"lane": lane, "phase": name})
            prev = path[-1]
            segments.append((lane, name, dt, path))
        count = len(path) if ids else 0
        stage[3] = list(range(offset, offset+count))
        offset += count
        start = end
    if not np.array_equal(prev, root):
        raise Rejected("回程偏离根姿")
    plan["preflight"] = dict(fit_mm=mm, fit_deg=deg, refined_lanes=refined,
        departure_lift_mm=6 if raised else 0,
        retreat_lift_mm=6 if retry and not raised else 0,
        **validate(s, (left, right), ports, fixture(m, H), segments))
    # Rebuild both tools in the new board frame using the original CAD FK.
    from scripts.check_left_ring_physics import wrist_pose, right_base_pose
    inv = np.linalg.inv(H)
    poses = []
    for x in np.vstack([path for _, _, _, path in segments]):
        a = inv @ wrist_pose(s.state, x[:11])
        b = inv @ right_base_pose(s.state, x[11:])
        poses.append([x.tolist(), a.tolist(), b.tolist()])
    return plan, poses


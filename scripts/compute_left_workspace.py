#!/usr/bin/env python3
"""Scan the left instrument tip workspace under the calibrated RCM constraint."""

from __future__ import annotations

import argparse
from collections import Counter, deque
import csv
import json
import math
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pico_teleop.sim.official_urdf_ik import solve_official_position_ik
from pico_teleop.sim.official_urdf_state import official_tool_geometry
from pico_teleop.sim.rcm import rcm_residual_vector
from pico_teleop.sim.transforms import rotation_from_rpy
from pico_teleop.webxr_server import WebXRState
from scripts.workspace_collision import WorkspaceCollision


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-mm", type=float, default=40.0, help="Sampling grid spacing in millimetres.")
    parser.add_argument("--bounds-mm", type=float, nargs=6, metavar=("XMIN","XMAX","YMIN","YMAX","ZMIN","ZMAX"),
                        help="Restrict targets and graph neighbors to a world-frame box on the existing grid.")
    parser.add_argument("--tip-tolerance-mm", type=float, default=3.0)
    parser.add_argument("--rcm-tolerance-mm", type=float, default=3.0)
    parser.add_argument("--ik-max-iters", type=int, default=240, help="Maximum IK iterations per target.")
    parser.add_argument("--collision-clearance-mm", type=float, default=0.0)
    parser.add_argument("--path-step-deg", type=float, default=2.0)
    parser.add_argument("--waypoint-step-mm", type=float, default=20.0)
    parser.add_argument("--port-radius-mm", type=float, default=20.0, help="Radius of simulated wall opening.")
    ports = parser.add_mutually_exclusive_group()
    ports.add_argument("--rcm-point-m", type=float, nargs=3, metavar=("X", "Y", "Z"))
    ports.add_argument("--compare-ports", action="store_true", help="Compare the configured RCM and four nearby surface points.")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = "outputs/workspace/left_bounded" if args.bounds_mm else "outputs/workspace/left_path"
    if args.ik_max_iters < 1:
        parser.error("--ik-max-iters must be at least 1")
    if args.bounds_mm is not None:
        bounds = np.asarray(args.bounds_mm).reshape(3,2)
        if not np.isfinite(bounds).all() or np.any(bounds[:,0] >= bounds[:,1]):
            parser.error("Each world-frame minimum must be less than its maximum and finite")
    for arg in ("step_mm", "tip_tolerance_mm", "rcm_tolerance_mm", "path_step_deg", "waypoint_step_mm", "port_radius_mm"):
        if not math.isfinite(getattr(args, arg)) or getattr(args, arg) <= 0:
            parser.error(f"{arg} must be finite and positive")
    if not math.isfinite(args.collision_clearance_mm) or args.collision_clearance_mm < 0:
        parser.error("collision_clearance_mm must be finite and nonnegative")
    return args


def point_in_ellipsoid(point: np.ndarray, center: np.ndarray, radii: np.ndarray) -> float:
    return float(np.sum(((point - center) / radii) ** 2))


def make_targets(center: np.ndarray, radii: np.ndarray, rotation: np.ndarray, step: float) -> list[np.ndarray]:
    ranges = [np.arange(c - r, c + r + step * 0.5, step) for c, r in zip(center, radii)]
    return [
        (np.array([x, y, z]) - center) @ rotation.T + center
        for x in ranges[0]
        for y in ranges[1]
        for z in ranges[2]
        if point_in_ellipsoid(np.array([x, y, z]), center, radii) <= 1.0
    ]


def write_json(path: Path, records: list[dict], metadata: dict) -> None:
    path.write_text(json.dumps({"metadata": metadata, "samples": records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, records: list[dict]) -> None:
    fields = [
        "target_x_m", "target_y_m", "target_z_m", "tip_error_m", "tip_tolerance_m", "rcm_error_m",
        "rcm_projection_m", "shaft_length_m", "ik_success", "joint_limit_ok",
        "rcm_ok", "shaft_range_ok", "self_collision", "frame_collision",
        "abdomen_collision", "inter_arm_collision", "path_collision", "path_steps",
        "path_max_rcm_error_m", "path_start_sample", "path_intermediate_failure",
        "reachable", "failure_reason",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in records)


def failure_category(record: dict) -> str:
    if record["reachable"]:
        return "reachable"
    if not record["ik_success"]:
        return "ik"
    if not record["joint_limit_ok"]:
        return "joint_limit"
    if record["tip_error_m"] > record["tip_tolerance_m"]:
        return "tip_error"
    if not record["rcm_ok"] or "rcm_error" in record["failure_reason"].split(";"):
        return "rcm"
    if not record["shaft_range_ok"] or "shaft_range" in record["failure_reason"].split(";"):
        return "shaft_range"
    return "collision"


def render_outputs(path, records, rcm, center, radii, rotation, start_geometry) -> None:

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    colors = {
        "reachable": "#2d8fda", "ik": "#8b5cf6", "joint_limit": "#e05a47",
        "tip_error": "#e08b3e", "rcm": "#d13c91", "shaft_range": "#7c5f45",
        "collision": "#444444",
    }
    labels = {
        "reachable": "reachable", "ik": "IK failure", "joint_limit": "joint limit",
        "tip_error": "tip error", "rcm": "RCM error", "shaft_range": "shaft range",
        "collision": "collision/path",
    }
    for category, color in colors.items():
        points = np.array([[r["target_x_m"], r["target_y_m"], r["target_z_m"]] for r in records if failure_category(r) == category])
        if len(points):
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=color, s=22, alpha=0.78, label=labels[category])
    ax.scatter(*rcm, c="#d13c91", s=70, marker="x", label="left RCM")
    if start_geometry is not None:
        shaft = np.array([start_geometry["shaft_point"], start_geometry["shaft_end"]])
        ax.plot(*shaft.T, color="#2f6a55", linewidth=2, label="starting shaft")
    u, v = np.linspace(0, 2 * np.pi, 36), np.linspace(-np.pi / 2, np.pi / 2, 18)
    longitude, latitude = np.meshgrid(u, v)
    surface = np.stack((np.cos(longitude) * np.cos(latitude),
                        np.sin(longitude) * np.cos(latitude), np.sin(latitude)), axis=-1)
    surface = (surface * radii) @ rotation.T + center
    ax.plot_wireframe(*np.moveaxis(surface, -1, 0), color="#b7a75c", alpha=0.23, linewidth=0.5)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("Left instrument tip workspace under RCM constraint")
    ax.set_box_aspect([np.ptp(ax.get_xlim3d()), np.ptp(ax.get_ylim3d()), np.ptp(ax.get_zlim3d())])
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path / "left_workspace.png", dpi=180)

    def update(frame: int) -> None:
        ax.view_init(elev=22, azim=frame)

    animation = FuncAnimation(fig, update, frames=np.arange(0, 360, 4), interval=40)
    try:
        animation.save(path / "left_workspace_rotation.gif", writer=PillowWriter(fps=25))
    finally:
        plt.close(fig)


class WorkspaceScan:
    def __init__(self, state, args):
        self.config = state.sim_config_data
        self.model = state.official_models["left"]
        self.q_reference = np.asarray(state.q_by_arm["left"])
        self.reference = self.geometry(self.q_reference)
        self.default_rcm = np.asarray(self.config["rcm"]["left"]["position"])
        self.args = args
        self.tip_tolerance = args.tip_tolerance_mm / 1000
        self.rcm_tolerance = args.rcm_tolerance_mm / 1000
        self.grid_step = args.step_mm / 1000
        self.waypoint_step = args.waypoint_step_mm / 1000
        self.path_step = math.radians(args.path_step_deg)
        bounds = self.config["arms"]["left"].get("joint_limits") or self.config["arm_common"]["joint_limits"]
        self.lower = np.maximum(bounds["lower"], self.model.joint_limits["lower"])
        self.upper = np.minimum(bounds["upper"], self.model.joint_limits["upper"])
        self.weight = float(state.rcm_config_data["ik"]["rcm_weight"])
        self.ik_tolerance = 0.5 * min(self.tip_tolerance, self.weight * self.rcm_tolerance)
        abdomen = self.config["abdomen"]
        self.center = np.asarray(abdomen["pose_in_world"]["translation"])
        self.radii = np.asarray(abdomen["ellipsoid_radii"])
        self.rotation = rotation_from_rpy(*abdomen["pose_in_world"]["rpy"])
        self.collision = WorkspaceCollision(state, args.collision_clearance_mm / 1000)

    def geometry(self, q):
        return official_tool_geometry(self.config, self.model, "left", q)

    def ellipsoid_value(self, point):
        return point_in_ellipsoid((point - self.center) @ self.rotation, np.zeros(3), self.radii)

    def solve(self, seed, target, rcm):
        return solve_official_position_ik(
            self.config, self.model, "left", seed, target, rcm_point=rcm,
            rcm_weight=self.weight, max_iters=self.args.ik_max_iters,
            tolerance=self.ik_tolerance,
        )

    def validate(self, q, rcm, target=None, ik_success=True):
        g = self.geometry(q)
        axis = g["shaft_direction"]
        error = float(np.linalg.norm(rcm_residual_vector(g["shaft_point"], axis, rcm)))
        projection = float(np.dot(rcm - g["shaft_point"], axis))
        length = float(np.dot(g["shaft_end"] - g["shaft_point"], axis))
        tip_error = None if target is None else float(np.linalg.norm(g["tip"] - target))
        flags = {
            "ik_success": ik_success,
            "joint_limit_ok": bool(np.all((self.lower <= q) & (q <= self.upper))),
            "rcm_ok": error <= self.rcm_tolerance,
            "shaft_range_ok": 0 <= projection <= length,
        }
        # Rejected IK iterates are not evidence of an obstruction along a path.
        failures = [
            reason for flag, reason in (
                ("ik_success", "ik"), ("joint_limit_ok", "joint_limit"),
                ("rcm_ok", "rcm_error"), ("shaft_range_ok", "shaft_range")
            ) if not flags[flag]
        ]
        if tip_error is not None and tip_error > self.tip_tolerance:
            failures.append("tip_error")
        collisions = dict.fromkeys(("self_collision", "frame_collision", "abdomen_collision", "inter_arm_collision"))
        if not failures:
            collisions = self.collision.check(q)
            failures.extend(name for name, hit in collisions.items() if hit)
            if self.ellipsoid_value(g["tip"]) > 1.0 + 1e-10:
                failures.append("tip_outside_abdomen")
        return {
            **flags, **collisions, "tip_error_m": tip_error, "rcm_error_m": error,
            "rcm_projection_m": projection, "shaft_length_m": length,
        }, failures

    def find_start(self, rcm):
        for depth in (0.08, 0.12, 0.04):
            target = self.default_rcm + depth * self.reference["shaft_direction"]
            solved = self.solve(self.q_reference, target, rcm)
            checks, failures = self.validate(solved.q, rcm, target, solved.success)
            if not failures:
                return solved.q, checks["rcm_error_m"]
        return None, None

    def connect(self, source, target, rcm):
        q = source["q"]
        tip = self.geometry(q)["tip"]
        count = max(1, math.ceil(np.linalg.norm(target - tip) / self.waypoint_step))
        waypoints = [q.tolist()]
        max_error = source["max_error"]
        steps = 0
        path_collision = False
        intermediate_failure = False
        pending = deque((waypoint, 0) for waypoint in np.linspace(tip, target, count + 1)[1:])
        collision_keys = ("self_collision", "frame_collision", "abdomen_collision", "inter_arm_collision")
        while pending:
            waypoint, depth = pending.popleft()
            solved = self.solve(q, waypoint, rcm)
            checks, failures = self.validate(solved.q, rcm, waypoint, solved.success)
            if failures:
                path_collision = any(checks[name] for name in collision_keys)
                break
            subdivisions = max(2, math.ceil(np.max(np.abs(solved.q - q)) / self.path_step))
            segment_error = checks["rcm_error_m"]
            segment_steps = 1
            for between in np.linspace(q, solved.q, subdivisions + 1)[1:-1]:
                intermediate, failures = self.validate(between, rcm)
                segment_steps += 1
                segment_error = max(segment_error, intermediate["rcm_error_m"])
                if failures:
                    break
            if (
                failures and set(failures) <= {"rcm_error", "shaft_range"}
                and depth < 3
            ):
                pending.appendleft((waypoint, depth + 1))
                pending.appendleft(((tip + waypoint) / 2, depth + 1))
                continue
            steps += segment_steps
            max_error = max(max_error, segment_error)
            if failures:
                intermediate_failure = True
                path_collision = any(intermediate[name] for name in collision_keys)
                break
            q = solved.q
            tip = self.geometry(q)["tip"]
            waypoints.append(q.tolist())
        return {
            **checks,
            "path_collision": path_collision,
            "path_steps": steps,
            "path_max_rcm_error_m": max_error,
            "path_start_sample": source["index"],
            "path_intermediate_failure": intermediate_failure,
            "path_waypoints_rad": waypoints if not failures else [],
            "checked_waypoint_m": waypoint.tolist(),
            "reachable": not failures,
            "failure_reason": ";".join(failures),
        }

    def scan(self, targets, rcm):
        self.collision.set_port(rcm, self.center, self.radii, self.rotation, self.args.port_radius_mm / 1000)
        start_q, start_error = self.find_start(rcm)
        if start_q is None:
            return None, []
        start = {"q": start_q, "max_error": start_error, "index": None}
        start_geometry = self.geometry(start_q)
        order = np.argsort(np.linalg.norm(targets - start_geometry["tip"], axis=1), kind="stable")
        reached = {}
        records = []
        for index in order:
            target = targets[index]
            key = tuple(np.round((target - self.center) @ self.rotation / self.grid_step, 8))
            neighbors = []
            for axis in range(3):
                for direction in (-1, 1):
                    neighbor = list(key)
                    neighbor[axis] = round(neighbor[axis] + direction, 8)
                    if tuple(neighbor) in reached:
                        neighbors.append(reached[tuple(neighbor)])
            # Nearby accepted targets provide a route through the checked component.
            for source in [*neighbors, start]:
                result = self.connect(source, target, rcm)
                if result["reachable"]:
                    reached[key] = {
                        "q": np.asarray(result["path_waypoints_rad"][-1]),
                        "max_error": result["path_max_rcm_error_m"],
                        "index": int(index),
                    }
                    break
            records.append({
                "sample_index": int(index),
                **dict(zip(("target_x_m", "target_y_m", "target_z_m"), target.tolist())),
                "tip_tolerance_m": self.tip_tolerance,
                **result,
            })
        return start_q, sorted(records, key=lambda row: row["sample_index"])

    def ports(self):
        if self.args.rcm_point_m is not None:
            return [np.asarray(self.args.rcm_point_m)]
        points = [self.default_rcm]
        if self.args.compare_ports:
            unit = ((self.default_rcm - self.center) @ self.rotation) / self.radii
            tangent = np.cross(unit, [0.0, 0.0, 1.0] if abs(unit[2]) < .9 else [1.0, 0.0, 0.0])
            tangent /= np.linalg.norm(tangent)
            other = np.cross(unit, tangent)
            for direction in (tangent, -tangent, other, -other):
                candidate = unit + 0.22 * direction
                points.append((self.radii * candidate / np.linalg.norm(candidate)) @ self.rotation.T + self.center)
        return points


def main() -> int:
    args = parse_args()
    output_dir = (ROOT / args.output_dir).resolve()
    state = WebXRState(
        sim_config="configs/jaka_multi_arm_official.yaml",
        joint_state="Jaka-sim/dual_robot_joint_state.yaml",
        rcm_config="configs/rcm_constraints.yaml",
    )
    scan = WorkspaceScan(state, args)
    targets = np.asarray(make_targets(scan.center, scan.radii, scan.rotation, scan.grid_step))
    if args.bounds_mm is not None and len(targets):
        bounds = np.asarray(args.bounds_mm).reshape(3,2)/1000
        targets = targets[((targets >= bounds[:,0]-1e-10) & (targets <= bounds[:,1]+1e-10)).all(axis=1)]
    if not len(targets):
        raise SystemExit("No samples inside the ellipsoid. Reduce --step-mm.")
    evaluations = []
    selected = None
    for rcm in scan.ports():
        value = scan.ellipsoid_value(rcm)
        if not np.isfinite(value) or abs(value - 1.0) > 1e-6:
            raise SystemExit(f"RCM must lie on the ellipsoid surface (value={value}).")
        start, records = scan.scan(targets, rcm)
        count = sum(row["reachable"] for row in records)
        report = {
            "rcm_point_m": rcm.tolist(),
            "start_q_rad": None if start is None else start.tolist(),
            "start_valid": start is not None,
            "reachable_count": count,
            "reachable_fraction": count / len(targets),
            "failure_counts": dict(Counter(
                reason for row in records for reason in row["failure_reason"].split(";") if reason
            )),
        }
        evaluations.append(report)
        print(json.dumps(report), flush=True)
        if start is not None and (selected is None or count > selected[0]["reachable_count"]):
            selected = report, start, records

    output_dir.mkdir(parents=True, exist_ok=True)
    if args.compare_ports:
        (output_dir / "rcm_comparison.json").write_text(json.dumps({
            "step_m": scan.grid_step, "sample_count": len(targets),
            "candidates": evaluations, "selected": None if selected is None else selected[0],
        }, indent=2) + "\n", encoding="utf-8")
    if selected is None:
        raise SystemExit("No collision-free in-cavity start pose was found.")
    report, start, records = selected
    metadata = {
        **report,
        "arm": "left", "abdomen_center_m": scan.center.tolist(),
        "abdomen_radii_m": scan.radii.tolist(), "step_m": scan.grid_step,
        "tip_tolerance_m": scan.tip_tolerance, "rcm_tolerance_m": scan.rcm_tolerance,
        "ik_max_iters": args.ik_max_iters, "ik_residual_tolerance_m": scan.ik_tolerance,
        "collision_clearance_m": args.collision_clearance_mm / 1000,
        "port_radius_m": args.port_radius_mm / 1000,
        "path_step_rad": scan.path_step, "waypoint_step_m": scan.waypoint_step,
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "matplotlib_version": matplotlib.__version__,
        "config_path": state.sim_config, "joint_state_path": state.joint_state,
        "rcm_config_path": state.rcm_config,
        "sample_count": len(targets), "reachable_volume_m3": report["reachable_count"] * scan.grid_step ** 3,
        "target_bounds_world_mm": args.bounds_mm,
        "collision_model": "Official URDF robot/tool meshes, support box, triangulated ellipsoid with a spherical port cutout",
        "path_model": "Sampled joint interpolation between RCM IK waypoints, using the computed in-cavity start and earlier accepted neighbors",
    }
    write_json(output_dir / "left_workspace.json", records, metadata)
    write_csv(output_dir / "left_workspace.csv", records)
    render_outputs(output_dir, records, np.asarray(report["rcm_point_m"]), scan.center, scan.radii,
                   scan.rotation, scan.geometry(start))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


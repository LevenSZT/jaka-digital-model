"""Plan and audit an in-cavity ring task using the original jaw meshes."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pico_teleop.sim.instrument import instrument_geometry, instrument_model
from pico_teleop.sim.rcm import rcm_residual_vector
from pico_teleop.webxr_server import WebXRState


JAW_NAMES = {"instrument_jaw_c3", "instrument_jaw_c6"}
RING_RADIUS = 0.015
RING_TUBE = 0.002
POSITION_TOLERANCE = 0.0015
ANGLE_TOLERANCE = np.deg2rad(3)
WAYPOINT_SECONDS = 0.12


def unit(vector):
    return vector / np.linalg.norm(vector)


def make_fixture(ring, peg, radial):
    import trimesh
    fixture = trimesh.collision.CollisionManager()
    top = min(ring[2] - 0.020, peg[2] - 0.020)
    middle = (ring + peg) / 2
    transform = np.eye(4)
    transform[:3, 3] = [middle[0], middle[1], top - 0.004]
    fixture.add_object("platform", trimesh.creation.box([0.13, 0.105, 0.008]), transform)
    transform[:3, 3] = [*peg[:2], top + 0.018]
    fixture.add_object("peg", trimesh.creation.cylinder(radius=0.004, height=0.036), transform)
    stand_height = ring[2] - RING_TUBE - top
    start_angle = np.arctan2(radial[1], radial[0])
    for index, angle in enumerate(start_angle + np.deg2rad([85, 180, 275])):
        xy = ring[:2] + RING_RADIUS * np.array([np.cos(angle), np.sin(angle)])
        transform[:3, 3] = [*xy, top + stand_height / 2]
        fixture.add_object(f"support_{index}", trimesh.creation.cylinder(radius=0.0025, height=stand_height), transform)
    return fixture, top


class RingTask:
    def __init__(self, scan, ring, peg, rcm, *, release_height=.016):
        import trimesh
        self.scan = scan
        self.settings = scan.config["arms"]["left"]["instrument"]
        self.rcm = rcm
        self.ring = ring
        self.peg = peg
        self.radial = unit(np.r_[scan.default_rcm[:2] - ring[:2], 0.0])
        self.fixture, self.table_z = make_fixture(ring, peg, self.radial)
        self.release_height = release_height
        self.fixture_contact_pairs = set()
        self.object = trimesh.collision.CollisionManager()
        self.object.add_object("ring", trimesh.creation.torus(RING_RADIUS, RING_TUBE))
        joints = instrument_model(self.settings["urdf"]).joint_limits
        self.lower = np.r_[scan.lower, joints["lower"][:5]]
        self.upper = np.r_[scan.upper, joints["upper"][:5]]
        self.grip_local, pinch = self.measure_grip_geometry()

        approach = unit(-self.radial + [0, 0, -0.72])
        # Local +Y follows the jaw length. The pinch axis lies across the ring strand.
        local_y = np.array([0., 1., 0.])
        world_pinch = unit(np.array([0., 0., 1.]) - approach[2] * approach)
        local_basis = np.column_stack([np.cross(local_y, pinch), local_y, pinch])
        world_basis = np.column_stack([np.cross(approach, world_pinch), approach, world_pinch])
        self.rotation = world_basis @ local_basis.T
        self.scan.collision.set_port(rcm, scan.center, scan.radii, scan.rotation, scan.args.port_radius_mm / 1000)

    def measure_grip_geometry(self):
        import trimesh
        centers = []
        for opening in (0.0, 1.0):
            settings = {**self.settings, "gripper_opening": opening}
            tool = instrument_geometry(settings, np.eye(4))
            distal = np.linalg.inv(tool["chain"][settings["tcp"]["link"]])
            pair = []
            for name in sorted(JAW_NAMES):
                link = name.removeprefix("instrument_")
                mesh = trimesh.load_mesh(ROOT / "grip_urdf" / "meshes" / f"{link}.STL")
                vertices = trimesh.transform_points(mesh.vertices, distal @ tool["chain"][link])
                pair.append(vertices[np.abs(vertices[:, 1] - 0.034) < 0.002].mean(axis=0))
            centers.append(pair)
        grip = np.mean(centers[0], axis=0)
        grip[1] = 0.034
        pinch = np.asarray(centers[1][1]) - centers[1][0]
        pinch[1] = 0
        return grip, unit(pinch)

    def pose(self, q, opening):
        self.settings["q"] = q[6:].tolist()
        self.settings["gripper_opening"] = float(opening)
        geom = self.scan.geometry(q[:6])
        tool = instrument_geometry(self.settings, geom["link6"])
        distal = tool["chain"][self.settings["tcp"]["link"]]
        grip = distal[:3, :3] @ self.grip_local + distal[:3, 3]
        return grip, distal[:3, :3], geom

    def solve(self, seed, position, rotation, opening):
        def residual(q):
            grip, axes, geom = self.pose(q, opening)
            return np.r_[
                grip - position,
                rcm_residual_vector(geom["shaft_point"], geom["shaft_direction"], self.rcm),
                0.055 * Rotation.from_matrix(rotation.T @ axes).as_rotvec(),
                0.005 * (q - seed),
            ]
        lower = np.maximum(self.lower, seed - 0.18)
        upper = np.minimum(self.upper, seed + 0.18)
        return least_squares(residual, seed, bounds=(lower, upper), max_nfev=70, ftol=1e-7).x

    def check(self, q, opening, ring_center, allow_jaws):
        self.checked_pose = self.pose(q, opening)
        checks, failures = self.scan.validate(q[:6], self.rcm)
        if failures:
            return checks["rcm_error_m"], [], failures
        left = self.scan.collision.left
        fixture_hit, pairs = left.in_collision_other(self.fixture, return_names=True)
        if fixture_hit:
            failures.append("fixture_collision")
            self.fixture_contact_pairs.update(pairs)
        transform = np.eye(4)
        transform[:3, 3] = ring_center
        self.object.set_transform("ring", transform)
        if (
            self.object.in_collision_other(self.scan.collision.wall)
            or self.scan.ellipsoid_value(ring_center) > 1.0
        ):
            failures.append("ring_abdomen_collision")
        if (
            self.object.in_collision_other(self.scan.collision.other)
            or self.object.in_collision_other(self.scan.collision.frame)
        ):
            failures.append("ring_environment_collision")
        # Keep the ring a separate obstacle even when evaluating carrying waypoints.
        _, pairs = left.in_collision_other(self.object, return_names=True)
        touching = {name for name, _ in pairs}
        if touching - (JAW_NAMES if allow_jaws else set()):
            failures.append("ring_collision")
        _, pairs = self.object.in_collision_other(self.fixture, return_names=True)
        # The ring initially rests on its supports. Other fixture intersections fail.
        if pairs and (not np.allclose(ring_center, self.ring) or any(not name.startswith("support_") for _, name in pairs)):
            failures.append("ring_fixture_collision")
        return checks["rcm_error_m"], sorted(touching & JAW_NAMES), failures

    def travel(self, q, position, rotation, opening, ring_start, ring_end, allow_jaws=False):
        for refinement in (1, 2, 4):
            result = self._travel(q, position, rotation, opening, ring_start, ring_end, allow_jaws, refinement)
            if result[3] != ["path_position_tolerance"]:
                break
        return result

    def _travel(self, q, position, rotation, opening, ring_start, ring_end, allow_jaws, refinement):
        start, initial_rotation, _ = self.pose(q, opening)
        angle = Rotation.from_matrix(rotation.T @ initial_rotation).magnitude()
        count = max(1, int(np.ceil(np.linalg.norm(position - start) / 0.004)), int(np.ceil(angle / 0.055)))
        count *= refinement
        rotations = Slerp([0.0, 1.0], Rotation.from_matrix([initial_rotation, rotation]))
        accepted = [q.tolist()]
        peak_rcm = 0.0
        position_error, angle_error = 0., 0.
        contact_counts = {"bilateral": 0, "total": 0, "waypoint_seconds": WAYPOINT_SECONDS/refinement,
                          "max_path_position_m": 0.}
        for step in range(count):
            alpha = (step + 1) / count
            goal = start + alpha * (position - start)
            orientation = rotations(alpha).as_matrix()
            solved = self.solve(q, goal, orientation, opening)
            actual, achieved, _ = self.pose(solved, opening)
            position_error = max(position_error,float(np.linalg.norm(actual - goal)))
            angle_error = max(angle_error,float(Rotation.from_matrix(orientation.T @ achieved).magnitude()))
            if position_error > POSITION_TOLERANCE or angle_error > ANGLE_TOLERANCE:
                return q, accepted, peak_rcm, ["pose_tolerance"], position_error, angle_error, contact_counts
            count_checks = max(2, int(np.ceil(np.max(np.abs(solved - q)) / self.scan.path_step)))
            for index, between in enumerate(np.linspace(q, solved, count_checks + 1)[1:], 1):
                fraction = (step + index / count_checks) / count
                ring_at_sample = ring_start + fraction * (ring_end - ring_start)
                error, touching, failures = self.check(between, opening, ring_at_sample, allow_jaws)
                peak_rcm = max(peak_rcm, error)
                grip, axes, _ = self.checked_pose
                deviation = float(np.linalg.norm(grip - (start + fraction * (position - start))))
                contact_counts["max_path_position_m"] = max(contact_counts["max_path_position_m"], deviation)
                if deviation > POSITION_TOLERANCE:
                    failures.append("path_position_tolerance")
                path_angle = Rotation.from_matrix(rotations(fraction).as_matrix().T @ axes).magnitude()
                contact_counts["max_path_orientation_deg"] = max(
                    contact_counts.get("max_path_orientation_deg",0.),float(np.rad2deg(path_angle)))
                if path_angle > ANGLE_TOLERANCE:
                    failures.append("path_orientation_tolerance")
                if failures:
                    return q, accepted, peak_rcm, failures, position_error, angle_error, contact_counts
                if allow_jaws:
                    contact_counts["total"] += 1
                    contact_counts["bilateral"] += int(set(touching) == JAW_NAMES)
            accepted.append(solved.tolist())
            q = solved
        return q, accepted, peak_rcm, [], position_error, angle_error, contact_counts

    def approach_target(self):
        return self.ring + (RING_RADIUS + .025)*self.radial + [0.,0.,.016]

    def run(self, start_q):
        _, _, failures = self.check(start_q, 1.0, self.ring, False)
        if failures:
            return [{"stage": "start", "passed": False, "failures": failures}]
        edge = self.radial * RING_RADIUS
        pickup = self.ring + edge
        release_center = np.r_[self.peg[:2], self.table_z + self.release_height]
        lifted = self.ring + [0.0, 0.0, 0.035]
        above_peg = np.r_[self.peg[:2], lifted[2]]
        pregrasp = self.approach_target()
        phases = [
            ("approach", pregrasp, self.ring, self.ring, False),
            ("grasp_pose", pickup, self.ring, self.ring, False),
            ("lift", lifted + edge, self.ring, lifted, True),
            ("transfer", above_peg + edge, lifted, above_peg, True),
            ("lower_to_peg", release_center + edge, above_peg, release_center, True),
            ("retreat", release_center + edge + [0., 0., .025], release_center, release_center, False),
        ]
        records = []
        q, opening = start_q, 1.0
        for name, goal, ring_start, ring_end, allow_jaws in phases:
            if name == "retreat":
                records.append(self.change_opening("release", q, opening, 1.0, ring_start))
                if not records[-1]["passed"]:
                    break
                opening = 1.0
            q, points, rcm_error, failures, pos_error, angle_error, contacts = self.travel(
                q, goal, self.rotation, opening, ring_start, ring_end, allow_jaws)
            records.append({
                "stage": name, "passed": not failures, "failures": failures,
                "goal_grip_m": goal.tolist(), "opening": opening,
                "path_waypoints_rad": points, "path_max_rcm_error_m": rcm_error,
                "waypoint_position_error_m": pos_error, "waypoint_orientation_error_deg": float(np.rad2deg(angle_error)),
                "waypoint_seconds": contacts["waypoint_seconds"],
                "max_path_position_error_m": contacts["max_path_position_m"],
                "max_path_orientation_error_deg": contacts.get("max_path_orientation_deg",0.),
                "ring_start_m": ring_start.tolist(), "ring_end_m": ring_end.tolist(),
                "bilateral_contact_samples": contacts["bilateral"],
                "checked_carry_samples": contacts["total"],
            })
            if failures:
                break
            if name == "grasp_pose":
                records.append(self.change_opening("geometric_grasp", q, opening, 0.0, self.ring))
                if not records[-1]["passed"]:
                    break
                opening = records[-1]["opening"]
        return records

    def change_opening(self, name, q, start, end, ring):
        samples = []
        failures = []
        touching = []
        for opening in np.linspace(start, end, 51):
            _, touching, failures = self.check(q, opening, ring, True)
            samples.append({"opening": float(opening), "jaw_contacts": touching})
            if failures or (name == "geometric_grasp" and set(touching) == JAW_NAMES):
                break
        if not failures:
            if name == "geometric_grasp" and set(touching) != JAW_NAMES:
                failures = ["no_two_jaw_contact"]
            elif name == "release" and touching:
                failures = ["ring_contacts_after_opening"]
        return {
            "stage": name, "passed": not failures, "failures": failures, "opening": float(opening),
            "q_rad": q.tolist(), "opening_samples": samples,
        }


def render(path, results, ring, peg, table_z):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(11, 5.6))
    fig.subplots_adjust(left=.055, right=.90, bottom=.09, top=.90, wspace=.38)
    phase = np.linspace(0, 2 * np.pi, 100)
    rim = ring + RING_RADIUS * np.column_stack([np.cos(phase), np.sin(phase), np.zeros_like(phase)])
    peg_axis = np.array([[*peg[:2], table_z], [*peg[:2], table_z + 0.036]])
    for index, result in enumerate(results, 1):
        axis = fig.add_subplot(1, len(results), index, projection="3d")
        axis.plot(*rim.T, color="darkorange", label="Ring")
        axis.plot(*peg_axis.T, color="black", label="Peg")
        axis.scatter(*result["rcm_m"], color="magenta", marker="x", label="RCM")
        for step in result["stages"]:
            if "goal_grip_m" in step:
                axis.scatter(*step["goal_grip_m"], color="royalblue" if step["passed"] else "firebrick")
        if result["grip_path_m"]:
            axis.plot(*np.asarray(result["grip_path_m"]).T, color="royalblue", label="Validated grip path")
        axis.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)",
                 title="Configured RCM" if index == 1 else "Lower candidate RCM")
        axis.tick_params(labelsize=8)
        axis.legend(loc="upper left", fontsize="small")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    from scripts.compute_left_workspace import WorkspaceScan
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ring-m", type=float, nargs=3, default=[-.710, .000, -.360])
    parser.add_argument("--peg-m", type=float, nargs=3, default=[-.755, .045, -.360],
                        help="XYZ placement reference. Peg height is set by the platform.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/workspace/ring_task")
    args = parser.parse_args()
    ring, peg = np.asarray(args.ring_m), np.asarray(args.peg_m)
    if not np.isfinite([ring, peg]).all():
        parser.error("Ring and peg coordinates must be finite")
    state = WebXRState(
        sim_config="configs/jaka_multi_arm_official.yaml",
        joint_state="Jaka-sim/dual_robot_joint_state.yaml",
        rcm_config="configs/rcm_constraints.yaml",
    )
    settings = state.sim_config_data["arms"]["left"]["instrument"]
    base_wrist = settings["q"].copy()
    scan = WorkspaceScan(state, SimpleNamespace(step_mm=40, tip_tolerance_mm=3, rcm_tolerance_mm=3,
        waypoint_step_mm=20, path_step_deg=2, collision_clearance_mm=0, port_radius_mm=20, ik_max_iters=240))
    results = []
    for name in ("left_path", "left_path_candidate"):
        workspace = ROOT / "outputs/workspace" / name / "left_workspace.json"
        meta = json.loads(workspace.read_text(encoding="utf-8"))["metadata"]
        settings["q"] = base_wrist.copy()
        settings["gripper_opening"] = 1.0
        rcm = np.asarray(meta["rcm_point_m"])
        task = RingTask(scan, ring, peg, rcm)
        start = np.r_[meta["start_q_rad"], base_wrist]
        stages = task.run(start)
        grip_path = [
            task.pose(np.asarray(q), stage["opening"])[0].tolist()
            for stage in stages for q in stage.get("path_waypoints_rad", [])
        ]
        results.append({
            "name": name, "rcm_m": rcm.tolist(), "start_q_rad": start.tolist(),
            "grip_point_in_distal_link_m": task.grip_local.tolist(), "grip_rotation": task.rotation.tolist(),
            "stages": stages, "grip_path_m": grip_path,
            "passed": len(stages) == 8 and all(stage["passed"] for stage in stages),
        })
        print(name, [(stage["stage"], stage["passed"], stage["failures"]) for stage in stages], flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "ring_task.json").write_text(json.dumps({
        "scope": "Sampled kinematics and mesh contacts. Carried ring poses are planned geometry; no contact forces or dynamics.",
        "ring_center_m": ring.tolist(), "peg_base_m": [*peg[:2], task.table_z],
        "peg_height_m": 0.036, "peg_radius_m": 0.004,
        "ring_major_radius_m": RING_RADIUS, "ring_tube_radius_m": RING_TUBE,
        "platform_top_z_m": task.table_z, "rcm_tolerance_m": scan.rcm_tolerance,
        "grip_position_tolerance_m": POSITION_TOLERANCE,
        "grip_orientation_tolerance_deg": float(np.rad2deg(ANGLE_TOLERANCE)),
        "results": results,
    }, indent=2) + "\n", encoding="utf-8")
    render(args.output_dir / "ring_task.png", results, ring, peg, task.table_z)


if __name__ == "__main__":
    main()

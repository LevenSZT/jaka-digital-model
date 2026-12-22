"""Inspect offline preparation paths to two long-transfer virtual starting postures."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_desktop_right_targets import SOURCE
from scripts.compare_dual_rcm import ARMS, PortStudy, TOL
from scripts.check_left_ring_task import RING_RADIUS, RING_TUBE, make_fixture
from scripts.compare_desktop_ports import write
from pico_teleop.sim.instrument import instrument_model


def timed_profile(study, start, end):
    delta = end - start
    if np.any(delta[:6]) or np.any(delta[12:]):
        raise ValueError("This timing comparison assumes a stationary left arm and wrist")
    config_file = ROOT / study.config["official_assets"]["moveit_config"] / "joint_limits.yaml"
    profile = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    joints = [profile["joint_limits"][f"joint_{i}"] for i in range(1, 7)]
    configured = study.config["arms"]["right"].get("joint_limits") or study.config["arm_common"]["joint_limits"]
    speed = np.minimum(study.models["right"].joint_limits["velocity"], configured["velocity"])
    speed = np.minimum(speed, [j["max_velocity"] if j["has_velocity_limits"] else np.inf for j in joints])
    speed *= profile["default_velocity_scaling_factor"]
    distance = abs(delta[6:12])
    # Exact maxima of the first and second derivatives of the quintic on [0, 1].
    duration = max(.02, float(np.max(1.875 * distance / speed)))
    accel_limits = [j["max_acceleration"] * profile["default_acceleration_scaling_factor"]
                    if j["has_acceleration_limits"] else None for j in joints]
    for angle, limit in zip(distance, accel_limits):
        if limit is not None:
            duration = max(duration, np.sqrt(10 / np.sqrt(3) * angle / limit))
    intervals = max(int(np.ceil(duration/.02)), int(np.ceil(1.875*np.rad2deg(distance.max())/.1)))
    u = np.linspace(0, 1, intervals+1)
    blend = u**3 * (10 + u*(-15 + 6*u))
    peak_speed = 1.875*distance/duration
    timing = dict(duration_s=duration, sample_period_s=duration/intervals,
                  velocity_limits_rad_s=speed.tolist(), peak_speed_rad_s=peak_speed.tolist(),
                  speed_within_limits=bool(np.all(peak_speed <= speed + 1e-12)),
                  peak_accel_rad_s2=(10/np.sqrt(3)*distance/duration**2).tolist(),
                  acceleration_limits_rad_s2=accel_limits, limits_source=config_file.relative_to(ROOT).as_posix())
    return start + blend[:,None]*delta, timing


def inspect_path(study, start, end, ports, fixture, ring, wrist_bounds, timed=False):
    timing = None
    if timed:
        points, timing = timed_profile(study, start, end)
    else:
        intervals = max(1, int(np.ceil(np.max(np.abs(np.rad2deg(end-start))))))
        points = np.linspace(start, end, intervals+1)
    settings = study.config["arms"]["left"]["instrument"]
    samples = []
    for i, q in enumerate(points):
        settings["q"] = q[12:].tolist()
        errors, rcm = [], {}
        if np.any(q[12:] < wrist_bounds[0]) or np.any(q[12:] > wrist_bounds[1]):
            errors.append("wrist_limits")
        for arm, angles, port in zip(ARMS, (q[:6], q[6:12]), ports):
            failure, stats = study.kinematics(arm, angles, port)
            rcm[arm] = 1000*stats["rcm_m"]
            if failure:
                errors.append(f"{arm}:{failure}")
            study.move_meshes(arm, angles)
            for label, obstacle in (("fixture", fixture), ("ring", ring)):
                if study.managers[arm].in_collision_other(obstacle):
                    errors.append(f"{arm}:{label}")
        failure = study.collision(ARMS)
        if failure:
            errors.append(failure)
        gap = 1000*study.managers["left"].min_distance_other(study.managers["right"])
        if gap < 2:
            errors.append("bilateral_clearance")
        samples.append(dict(index=i, rcm_mm=rcm, arm_gap_mm=gap, failures=errors))
    return dict(start_rad=start.tolist(), end_rad=end.tolist(), samples=samples, timing=timing,
                passed=all(not s["failures"] for s in samples),
                min_arm_gap_mm=min(s["arm_gap_mm"] for s in samples),
                max_rcm_mm={arm:max(s["rcm_mm"][arm] for s in samples) for arm in ARMS},
                max_joint_step_deg=float(np.max(np.abs(np.rad2deg(np.diff(points,axis=0))))),
                max_joint_excursion_deg=float(np.max(np.abs(np.rad2deg(end-start)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timed", action="store_true", help="Audit quintic motion from the archived task center.")
    timed = parser.parse_args().timed
    pair = "right_7_opposed_y7"
    folder = SOURCE/pair/"long_transfer_16mm"
    plan = json.loads((folder/"plan.json").read_bytes())
    base, = plan["results"]
    archive = json.loads((SOURCE.parent/"desktop_start_sensitivity/comparison.json").read_bytes())
    study = PortStudy()
    ports = np.array([base["rcm_m"], base["right_rcm_m"]])
    study.set_ports(ports)
    settings = study.config["arms"]["left"]["instrument"]
    bounds = instrument_model(settings["urdf"]).joint_limits
    wrist_bounds = np.array([bounds["lower"][:5],bounds["upper"][:5]])
    default = np.r_[study.current["left"],study.current["right"],settings["q"]]
    left = base["start_q_rad"]
    central = np.r_[left[:6], base["right_park_q_rad"], left[6:]]
    center = np.array(plan["ring_center_m"])
    peg = np.r_[plan["peg_base_m"][:2], center[2]]
    radial = np.array(study.config["rcm"]["left"]["position"])-center
    fixture, _ = make_fixture(center, peg, radial)
    ring = trimesh.collision.CollisionManager()
    matrix = np.eye(4)
    matrix[:3,3] = center
    ring.add_object("ring", trimesh.creation.torus(RING_RADIUS,RING_TUBE), matrix)
    paths = []
    for start in archive["starts"]:
        if start["pair"] != pair or start["seed"] not in (4,5):
            continue
        goal = np.r_[left[:6], start["q_rad"], left[6:]]
        origins = [("archived_task_center",central)] if timed else [("default_snapshot",default), ("archived_task_center",central)]
        for label, origin in origins:
            result = inspect_path(study, origin, goal, ports, fixture, ring, wrist_bounds, timed)
            paths.append(dict(origin=label, seed_offset_rad=start["seed_offset_rad"], **result))
    filename = "timed_comparison.json" if timed else "comparison.json"
    write(SOURCE.parent/"desktop_preparation"/filename, dict(ports_m=ports.tolist(),layout="long_transfer",
          joint_order="left six, right six, left instrument five", clearance_mm=2, rcm_limit_mm=TOL*1000,
          interpolation="quintic time scaling on straight joint path" if timed else "linear in joint coordinates; both endpoints included", paths=paths))


if __name__ == "__main__":
    main()

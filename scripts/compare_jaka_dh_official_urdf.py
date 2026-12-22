#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pico_teleop.sim import MultiArmSystem, load_sim_config
from pico_teleop.sim.joint_state import load_joint_state_by_arm
from pico_teleop.sim.urdf_model import compute_urdf_chain, parse_urdf


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare current DH FK with official JAKA Zu3 URDF FK.")
    parser.add_argument("--config", default="configs/jaka_multi_arm.yaml")
    parser.add_argument("--joint-state", default="Jaka-sim/dual_robot_joint_state.yaml")
    parser.add_argument("--urdf", default="external/jaka_ros2_zu3/src/jaka_description/urdf/jaka_zu3.urdf")
    parser.add_argument("--arm", choices=["left", "right"], default="right")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_sim_config(args.config)
    system = MultiArmSystem(config)
    q_by_arm = load_joint_state_by_arm(args.joint_state, config)
    q = np.asarray(q_by_arm.get(args.arm, config["arms"][args.arm]["home_q"]), dtype=float)

    dh_state = system.compute_arm_state(args.arm, q)
    base_inv = np.linalg.inv(dh_state.base_transform)
    dh_flange_in_base = base_inv @ dh_state.flange_transform

    model = parse_urdf(args.urdf)
    urdf_transforms = compute_urdf_chain(model, q)
    urdf_link6 = urdf_transforms["Link_6"]

    dh_pos = dh_flange_in_base[:3, 3]
    urdf_pos = urdf_link6[:3, 3]
    pos_delta = dh_pos - urdf_pos
    rot_delta = dh_flange_in_base[:3, :3].T @ urdf_link6[:3, :3]
    trace = np.trace(rot_delta)
    angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))

    print(f"arm={args.arm}")
    print(f"q={q.tolist()}")
    print(f"dh_flange_in_base_pos={dh_pos.tolist()}")
    print(f"urdf_Link_6_pos={urdf_pos.tolist()}")
    print(f"position_delta_m={pos_delta.tolist()}")
    print(f"position_delta_norm_m={float(np.linalg.norm(pos_delta)):.6f}")
    print(f"rotation_delta_angle_rad={float(angle):.6f}")
    print()
    print("official_joint_limits:")
    for joint in model.actuated_joints:
        print(
            f"  {joint.name}: lower={joint.lower} upper={joint.upper} "
            f"velocity={joint.velocity} origin_xyz={joint.origin_xyz.tolist()} origin_rpy={joint.origin_rpy.tolist()}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

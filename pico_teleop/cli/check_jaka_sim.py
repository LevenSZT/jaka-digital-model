from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pico_teleop.sim import MultiArmSystem, load_sim_config, validate_arm_state
from pico_teleop.sim.joint_state import load_joint_state_by_arm


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check migrated JAKA multi-arm kinematics and validation state.")
    parser.add_argument("--config", default="configs/jaka_multi_arm.yaml", help="Simulation config path.")
    parser.add_argument("--joint-state", default=None, help="Optional old dual_robot_joint_state.yaml path.")
    parser.add_argument("--rcm-tol", type=float, default=None, help="Optional RCM tolerance in meters.")
    return parser


def fmt_vec(value: np.ndarray) -> str:
    return "[" + ", ".join(f"{item:+.4f}" for item in value) + "]"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_sim_config(args.config)
    q_by_arm = {}
    if args.joint_state:
        q_by_arm = load_joint_state_by_arm(args.joint_state, config)

    system = MultiArmSystem(config)
    states = system.compute_state(q_by_arm)
    print(f"units.length={config['units']['length']} source_length={config['units'].get('source_length', config['units']['length'])}")
    print(f"enabled_arms={system.arm_names}")
    for arm_name, state in states.items():
        validation = validate_arm_state(system, state, rcm_tolerance=args.rcm_tol, require_tip_inside_abdomen=False)
        margin = system.joint_limit_margin(state.q_model)
        print(f"\n[{arm_name}]")
        print(f"q_input={fmt_vec(state.q_input)}")
        print(f"tip_m={fmt_vec(state.tip_position)}")
        print(f"shaft_point_m={fmt_vec(state.shaft_point)}")
        print(f"shaft_dir={fmt_vec(state.shaft_direction)}")
        if margin is not None:
            print(f"joint_margin_rad={fmt_vec(margin)} joint_ok={validation.joint_limit_ok}")
        if validation.rcm is not None:
            print(f"rcm_error_m={validation.rcm.residual_norm:.6f} alignment={validation.rcm.axis_alignment:.6f}")
        print(
            "collision_free={free} self={self_col} frame={frame_col} abdomen={abdomen_col}".format(
                free=validation.collision.is_collision_free,
                self_col=validation.collision.self_collision,
                frame_col=validation.collision.frame_collision,
                abdomen_col=validation.collision.abdomen_collision,
            )
        )
        print(f"valid={validation.is_valid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

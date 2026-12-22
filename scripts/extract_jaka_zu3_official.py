#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pico_teleop.sim.urdf_model import parse_urdf


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract official JAKA Zu3 URDF metadata.")
    parser.add_argument("--urdf", default="external/jaka_ros2_zu3/src/jaka_description/urdf/jaka_zu3.urdf")
    parser.add_argument("--output", default="configs/jaka_zu3_official_summary.json")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    model = parse_urdf(args.urdf)
    data = {
        "name": model.name,
        "actuated_joints": [
            {
                "name": joint.name,
                "parent": joint.parent,
                "child": joint.child,
                "origin_xyz": joint.origin_xyz.tolist(),
                "origin_rpy": joint.origin_rpy.tolist(),
                "axis": joint.axis.tolist(),
                "lower": joint.lower,
                "upper": joint.upper,
                "velocity": joint.velocity,
                "effort": joint.effort,
            }
            for joint in model.actuated_joints
        ],
        "links": {
            name: {
                "visual_mesh": link.visual_mesh,
                "collision_mesh": link.collision_mesh,
            }
            for name, link in model.links.items()
        },
        "joint_limits": model.joint_limits,
    }
    Path(args.output).write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

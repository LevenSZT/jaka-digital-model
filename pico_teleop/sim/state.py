from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .config import load_sim_config
from .joint_state import load_joint_state_by_arm
from .kinematics import ArmState, MultiArmSystem


def _vec(value: np.ndarray) -> list[float]:
    return [float(item) for item in value]


def _mat_translation(transform: np.ndarray) -> list[float]:
    return _vec(transform[:3, 3])


def arm_state_to_json(state: ArmState, color: list[float]) -> dict[str, Any]:
    return {
        "name": state.name,
        "color": color,
        "base": _mat_translation(state.base_transform),
        "joints": [_mat_translation(transform) for transform in state.joint_transforms],
        "tip": _vec(state.tip_position),
        "shaft_point": _vec(state.shaft_point),
        "shaft_direction": _vec(state.shaft_direction),
        "shaft_end": _vec(state.shaft_end),
    }


def build_sim_state(
    config_path: str | Path,
    joint_state_path: str | Path | None = None,
    q_by_arm_override: dict[str, list[float]] | None = None,
    rcm_override: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    config = load_sim_config(config_path)
    q_by_arm = load_joint_state_by_arm(joint_state_path, config) if joint_state_path else {}
    if q_by_arm_override:
        q_by_arm.update(q_by_arm_override)
    system = MultiArmSystem(config)
    states = system.compute_state(q_by_arm)
    colors = config.get("visualization", {}).get("colors", {})

    arms = []
    for name, state in states.items():
        color = colors.get(f"{name}_arm", [0.8, 0.8, 0.8])
        arms.append(arm_state_to_json(state, color))

    frame = None
    if "frame" in config:
        frame_cfg = config["frame"]
        frame = {
            "name": frame_cfg.get("name", "frame"),
            "center": frame_cfg["origin_in_world"]["translation"],
            "size": frame_cfg["size"],
            "color": colors.get("support_frame", [0.4, 0.4, 0.4]),
        }

    abdomen = None
    if "abdomen" in config:
        abdomen_cfg = config["abdomen"]
        abdomen = {
            "type": abdomen_cfg.get("model_type", "ellipsoid"),
            "center": abdomen_cfg["pose_in_world"]["translation"],
            "radii": abdomen_cfg["ellipsoid_radii"],
            "color": colors.get("abdomen", [0.8, 0.8, 0.5]),
        }

    rcm = {}
    for arm_name, rcm_cfg in config.get("rcm", {}).items():
        rcm[arm_name] = {
            "position": rcm_cfg.get("position"),
            "calibrated": bool(rcm_cfg.get("calibrated", False)),
            "source": rcm_cfg.get("source", "config"),
        }
    for arm_name, position in (rcm_override or {}).items():
        rcm[arm_name] = {
            "position": position,
            "calibrated": True,
            "source": "runtime_a_button",
        }

    return {
        "type": "sim_state",
        "units": config.get("units", {}),
        "arms": arms,
        "frame": frame,
        "abdomen": abdomen,
        "rcm": rcm,
        "source": {
            "config_path": str(config_path),
            "joint_state_path": str(joint_state_path) if joint_state_path else None,
        },
    }

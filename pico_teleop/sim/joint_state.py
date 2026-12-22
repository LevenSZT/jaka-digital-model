from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_joint_state_by_arm(path: str | Path, sim_config: dict[str, Any]) -> dict[str, list[float]]:
    """Load live joint states using explicit arm robot_id mappings."""

    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    robots = data.get("robots", {})
    result: dict[str, list[float]] = {}
    for arm_name, arm_cfg in sim_config.get("arms", {}).items():
        if not arm_cfg.get("enabled", True):
            continue
        robot_id = arm_cfg.get("robot_id")
        if not robot_id:
            continue
        robot_data = robots.get(robot_id)
        if not robot_data:
            continue
        q = robot_data.get("joint_position_rad")
        if q is not None:
            result[arm_name] = [float(item) for item in q]
    return result

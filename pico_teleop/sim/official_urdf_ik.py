from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .official_urdf_state import official_tool_geometry
from .rcm import rcm_residual_vector
from .urdf_model import URDFRobotModel


@dataclass(frozen=True)
class OfficialIKResult:
    success: bool
    q: np.ndarray
    iterations: int
    residual_norm: float


def _residual(
    config,
    model: URDFRobotModel,
    arm_name: str,
    q: np.ndarray,
    target: np.ndarray,
    rcm_point: np.ndarray | None,
    rcm_weight: float,
) -> np.ndarray:
    geometry = official_tool_geometry(config, model, arm_name, q)
    values = [geometry["tip"] - target]
    if rcm_point is not None and rcm_weight > 0.0:
        values.append(
            rcm_residual_vector(geometry["shaft_point"], geometry["shaft_direction"], rcm_point) * rcm_weight
        )
    return np.concatenate(values)


def solve_official_position_ik(
    config,
    model: URDFRobotModel,
    arm_name: str,
    initial_q: Sequence[float],
    target_tip: Sequence[float],
    rcm_point: Sequence[float] | None = None,
    rcm_weight: float = 0.25,
    max_iters: int = 24,
    damping: float = 1e-3,
    step_limit: float = 0.08,
    tolerance: float = 0.003,
    jacobian_eps: float = 1e-4,
) -> OfficialIKResult:
    q = np.asarray(initial_q, dtype=float).copy()
    target = np.asarray(target_tip, dtype=float)
    rcm = None if rcm_point is None else np.asarray(rcm_point, dtype=float)
    arm_cfg = config.get("arms", {}).get(arm_name, {})
    joint_limits = arm_cfg.get("joint_limits") or config["arm_common"].get("joint_limits") or model.joint_limits
    lower = np.asarray(joint_limits["lower"], dtype=float)
    upper = np.asarray(joint_limits["upper"], dtype=float)

    for iteration in range(max_iters):
        residual = _residual(config, model, arm_name, q, target, rcm, rcm_weight)
        residual_norm = float(np.linalg.norm(residual))
        if residual_norm <= tolerance:
            return OfficialIKResult(True, q, iteration, residual_norm)

        jacobian = np.zeros((residual.shape[0], q.shape[0]), dtype=float)
        for index in range(q.shape[0]):
            q_step = q.copy()
            q_step[index] += jacobian_eps
            jacobian[:, index] = (
                _residual(config, model, arm_name, q_step, target, rcm, rcm_weight) - residual
            ) / jacobian_eps

        lhs = jacobian @ jacobian.T + (damping**2) * np.eye(jacobian.shape[0])
        delta = -jacobian.T @ np.linalg.solve(lhs, residual)
        delta_norm = float(np.linalg.norm(delta))
        if delta_norm > step_limit:
            delta *= step_limit / delta_norm
        q = np.clip(q + delta, lower, upper)

    # The loop checks the input of each update; also check the last output.
    last_norm = float(np.linalg.norm(_residual(config, model, arm_name, q, target, rcm, rcm_weight)))
    return OfficialIKResult(last_norm <= tolerance, q, max_iters, last_norm)


def validate_control_step(config, model, arm, start, result, target, rcm, dt):
    if not result.success or not np.isfinite(result.q).all():
        return "ik_not_converged"
    q = result.q
    bounds = model.joint_limits
    cfg = config["arms"][arm].get("joint_limits") or config["arm_common"]["joint_limits"]
    if (np.any(q < np.maximum(bounds["lower"], cfg["lower"])) or
            np.any(q > np.minimum(bounds["upper"], cfg["upper"]))):
        return "joint_limit"
    delta = q - start
    speed = np.minimum(bounds["velocity"], cfg.get("velocity", bounds["velocity"]))
    if np.any(abs(delta) > speed * dt + 1e-10):
        return "velocity_limit"
    if np.max(abs(delta)) > np.deg2rad(5):
        return "joint_step"
    count = max(1, int(np.ceil(np.max(abs(delta)) / np.deg2rad(1))))
    for fraction in np.arange(1, count + 1) / count:
        geometry = official_tool_geometry(config, model, arm, start + fraction * delta)
        if rcm is not None and np.linalg.norm(rcm_residual_vector(
                geometry["shaft_point"], geometry["shaft_direction"], rcm)) > .003:
            return "rcm_error"
    if np.linalg.norm(geometry["tip"] - target) > .003:
        return "target_error"
    origin = official_tool_geometry(config, model, arm, start)
    if np.linalg.norm(geometry["tip"] - origin["tip"]) > .010:
        return "tcp_step"
    relative = origin["link6"][:3,:3].T @ geometry["link6"][:3,:3]
    if (np.trace(relative)-1)/2 < np.cos(np.deg2rad(10)):
        return "rotation_step"
    return None

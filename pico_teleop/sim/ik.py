from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .kinematics import MultiArmSystem
from .rcm import rcm_residual_vector


@dataclass(frozen=True)
class IKResult:
    success: bool
    q: np.ndarray
    iterations: int
    residual_norm: float


def _residual(
    system: MultiArmSystem,
    arm_name: str,
    q: np.ndarray,
    target_tip: np.ndarray,
    rcm_point: np.ndarray | None,
    rcm_weight: float,
) -> np.ndarray:
    state = system.compute_arm_state(arm_name, q)
    values = [state.tip_position - target_tip]
    if rcm_point is not None and rcm_weight > 0.0:
        values.append(rcm_residual_vector(state.shaft_point, state.shaft_direction, rcm_point) * rcm_weight)
    return np.concatenate(values)


def _numeric_jacobian(
    system: MultiArmSystem,
    arm_name: str,
    q: np.ndarray,
    target_tip: np.ndarray,
    rcm_point: np.ndarray | None,
    rcm_weight: float,
    eps: float,
) -> np.ndarray:
    base = _residual(system, arm_name, q, target_tip, rcm_point, rcm_weight)
    jacobian = np.zeros((base.shape[0], q.shape[0]), dtype=float)
    for index in range(q.shape[0]):
        q_step = q.copy()
        q_step[index] += eps
        stepped = _residual(system, arm_name, q_step, target_tip, rcm_point, rcm_weight)
        jacobian[:, index] = (stepped - base) / eps
    return jacobian


def solve_position_ik(
    system: MultiArmSystem,
    arm_name: str,
    initial_q: Sequence[float],
    target_tip: Sequence[float],
    rcm_point: Sequence[float] | None = None,
    rcm_weight: float = 0.25,
    max_iters: int = 20,
    damping: float = 1e-3,
    step_limit: float = 0.08,
    tolerance: float = 0.003,
    jacobian_eps: float = 1e-4,
) -> IKResult:
    q = np.asarray(initial_q, dtype=float).copy()
    target = np.asarray(target_tip, dtype=float)
    rcm = None if rcm_point is None else np.asarray(rcm_point, dtype=float)

    last_norm = float("inf")
    for iteration in range(max_iters):
        residual = _residual(system, arm_name, q, target, rcm, rcm_weight)
        residual_norm = float(np.linalg.norm(residual))
        last_norm = residual_norm
        if residual_norm <= tolerance:
            return IKResult(True, q, iteration, residual_norm)

        jacobian = _numeric_jacobian(system, arm_name, q, target, rcm, rcm_weight, jacobian_eps)
        lhs = jacobian @ jacobian.T + (damping**2) * np.eye(jacobian.shape[0])
        delta = -jacobian.T @ np.linalg.solve(lhs, residual)
        delta_norm = float(np.linalg.norm(delta))
        if delta_norm > step_limit:
            delta *= step_limit / delta_norm
        q += delta

        margin = system.joint_limit_margin(q)
        if margin is not None:
            lower = np.asarray(system.joint_limits["lower"], dtype=float)
            upper = np.asarray(system.joint_limits["upper"], dtype=float)
            q = np.clip(q, lower, upper)

    return IKResult(False, q, max_iters, last_norm)

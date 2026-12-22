from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .kinematics import ArmState
from .transforms import normalize


@dataclass(frozen=True)
class RCMResult:
    arm_name: str
    rcm_point: np.ndarray
    residual_vector: np.ndarray
    residual_norm: float
    axis_alignment: float


def rcm_residual_vector(shaft_point: Sequence[float], shaft_direction: Sequence[float], rcm_point: Sequence[float]) -> np.ndarray:
    direction = normalize(shaft_direction)
    delta = np.asarray(rcm_point, dtype=float) - np.asarray(shaft_point, dtype=float)
    projector = np.eye(3) - np.outer(direction, direction)
    return projector @ delta


def axis_alignment(shaft_point: Sequence[float], shaft_direction: Sequence[float], rcm_point: Sequence[float]) -> float:
    direction = normalize(shaft_direction)
    delta = np.asarray(rcm_point, dtype=float) - np.asarray(shaft_point, dtype=float)
    norm = np.linalg.norm(delta)
    if norm < 1e-12:
        return 1.0
    return float(np.dot(direction, delta / norm))


def evaluate_rcm(arm_state: ArmState, rcm_point: Sequence[float]) -> RCMResult:
    point = np.asarray(rcm_point, dtype=float)
    residual = rcm_residual_vector(arm_state.shaft_point, arm_state.shaft_direction, point)
    return RCMResult(
        arm_name=arm_state.name,
        rcm_point=point,
        residual_vector=residual,
        residual_norm=float(np.linalg.norm(residual)),
        axis_alignment=axis_alignment(arm_state.shaft_point, arm_state.shaft_direction, point),
    )

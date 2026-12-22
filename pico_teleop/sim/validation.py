from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .kinematics import ArmState, MultiArmSystem
from .rcm import RCMResult, evaluate_rcm


@dataclass(frozen=True)
class CollisionApproxResult:
    self_collision: bool
    frame_collision: bool
    abdomen_collision: bool
    self_collision_pairs: list[tuple[int, int]]
    frame_collision_segments: list[int]
    abdomen_collision_segments: list[int]

    @property
    def is_collision_free(self) -> bool:
        return not (self.self_collision or self.frame_collision or self.abdomen_collision)


@dataclass(frozen=True)
class ArmValidationResult:
    arm_name: str
    is_valid: bool
    rcm: RCMResult | None
    collision: CollisionApproxResult
    joint_limit_ok: bool
    abdomen_ok: bool
    alignment_ok: bool


def point_in_ellipsoid(point: Sequence[float], center: Sequence[float], radii: Sequence[float]) -> float:
    normalized = (np.asarray(point, dtype=float) - np.asarray(center, dtype=float)) / np.asarray(radii, dtype=float)
    return float(np.sum(normalized**2))


def joint_points(arm_state: ArmState) -> np.ndarray:
    return np.array([transform[:3, 3] for transform in arm_state.joint_transforms], dtype=float)


def sample_segment(start: np.ndarray, end: np.ndarray, count: int = 17) -> np.ndarray:
    weights = np.linspace(0.0, 1.0, count)
    return start[None, :] * (1.0 - weights[:, None]) + end[None, :] * weights[:, None]


def segment_segment_distance(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    u = q1 - p1
    v = q2 - p2
    w = p1 - p2
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    denom = a * c - b * b
    eps = 1e-12

    if a < eps and c < eps:
        return float(np.linalg.norm(p1 - p2))
    if a < eps:
        s = 0.0
        t = np.clip(e / c, 0.0, 1.0) if c > eps else 0.0
    elif c < eps:
        t = 0.0
        s = np.clip(-d / a, 0.0, 1.0)
    else:
        s = 0.0 if abs(denom) < eps else np.clip((b * e - c * d) / denom, 0.0, 1.0)
        t = (b * s + e) / c
        if t < 0.0:
            t = 0.0
            s = np.clip(-d / a, 0.0, 1.0)
        elif t > 1.0:
            t = 1.0
            s = np.clip((b - d) / a, 0.0, 1.0)

    c1 = p1 + s * u
    c2 = p2 + t * v
    return float(np.linalg.norm(c1 - c2))


def validate_collision_approx(
    arm_state: ArmState,
    config: Mapping,
    arm_radius: float = 0.035,
    ignore_base_segments: int = 1,
    self_collision_gap: int = 1,
) -> CollisionApproxResult:
    points = joint_points(arm_state)
    segments = [(index, points[index], points[index + 1]) for index in range(len(points) - 1)]

    self_pairs: list[tuple[int, int]] = []
    for i, (_, a0, a1) in enumerate(segments):
        for j, (_, b0, b1) in enumerate(segments):
            if j <= i or j - i <= self_collision_gap:
                continue
            if i < ignore_base_segments or j < ignore_base_segments:
                continue
            if segment_segment_distance(a0, a1, b0, b1) < 2.0 * arm_radius:
                self_pairs.append((i, j))

    frame_segments: list[int] = []
    frame_cfg = config.get("frame")
    if frame_cfg:
        center = np.asarray(frame_cfg["origin_in_world"]["translation"], dtype=float)
        half = np.asarray(frame_cfg["size"], dtype=float) / 2.0 + arm_radius
        box_min = center - half
        box_max = center + half
        for index, start, end in segments:
            if index < ignore_base_segments:
                continue
            samples = sample_segment(start, end)
            inside = np.all((samples >= box_min) & (samples <= box_max), axis=1)
            if np.any(inside):
                frame_segments.append(index)

    abdomen_segments: list[int] = []
    abdomen_cfg = config.get("abdomen")
    if abdomen_cfg:
        center = np.asarray(abdomen_cfg["pose_in_world"]["translation"], dtype=float)
        radii = np.asarray(abdomen_cfg["ellipsoid_radii"], dtype=float)
        effective_radii = np.maximum(radii - arm_radius, 1e-9)
        for index, start, end in segments:
            samples = sample_segment(start, end)
            values = np.array([point_in_ellipsoid(point, center, effective_radii) for point in samples])
            if np.any(values <= 1.0):
                abdomen_segments.append(index)

    return CollisionApproxResult(
        self_collision=bool(self_pairs),
        frame_collision=bool(frame_segments),
        abdomen_collision=bool(abdomen_segments),
        self_collision_pairs=self_pairs,
        frame_collision_segments=frame_segments,
        abdomen_collision_segments=abdomen_segments,
    )


def validate_arm_state(
    system: MultiArmSystem,
    arm_state: ArmState,
    rcm_tolerance: float | None = None,
    require_tip_inside_abdomen: bool = False,
    min_axis_alignment: float = -1.0,
    enable_collision: bool = True,
) -> ArmValidationResult:
    config = system.config
    rcm_result = None
    rcm_ok = True
    alignment_ok = True
    rcm_cfg = config.get("rcm", {}).get(arm_state.name)
    if rcm_cfg and rcm_cfg.get("position") is not None:
        rcm_result = evaluate_rcm(arm_state, rcm_cfg["position"])
        if rcm_tolerance is not None:
            rcm_ok = rcm_result.residual_norm <= rcm_tolerance
        alignment_ok = rcm_result.axis_alignment >= min_axis_alignment

    collision = validate_collision_approx(arm_state, config) if enable_collision else CollisionApproxResult(False, False, False, [], [], [])
    margin = system.joint_limit_margin(arm_state.q_model)
    joint_ok = True if margin is None else bool(np.all(margin >= 0.0))

    abdomen_ok = True
    abdomen_cfg = config.get("abdomen")
    if require_tip_inside_abdomen and abdomen_cfg:
        abdomen_ok = point_in_ellipsoid(
            arm_state.tip_position,
            abdomen_cfg["pose_in_world"]["translation"],
            abdomen_cfg["ellipsoid_radii"],
        ) <= 1.0

    is_valid = joint_ok and rcm_ok and alignment_ok and collision.is_collision_free and abdomen_ok
    return ArmValidationResult(
        arm_name=arm_state.name,
        is_valid=is_valid,
        rcm=rcm_result,
        collision=collision,
        joint_limit_ok=joint_ok,
        abdomen_ok=abdomen_ok,
        alignment_ok=alignment_ok,
    )

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .transforms import apply_pose, normalize, pose_matrix


def dh_transform_standard(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def dh_transform_modified(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def map_joint_state(q_input: Sequence[float], offsets: Sequence[float], signs: Sequence[float]) -> np.ndarray:
    q = np.asarray(q_input, dtype=float)
    return np.asarray(signs, dtype=float) * (q + np.asarray(offsets, dtype=float))


def compute_chain(
    base_transform: np.ndarray,
    dh_params: Sequence[Sequence[float]],
    q_model: Sequence[float],
    convention: str,
) -> list[np.ndarray]:
    transform_fn = dh_transform_modified if convention == "modified" else dh_transform_standard
    current = base_transform.copy()
    chain = [current.copy()]
    for index, params in enumerate(dh_params):
        a, alpha, d, theta_offset = [float(item) for item in params]
        current = current @ transform_fn(a, alpha, d, theta_offset + float(q_model[index]))
        chain.append(current.copy())
    return chain


@dataclass(frozen=True)
class ArmState:
    name: str
    q_input: np.ndarray
    q_model: np.ndarray
    base_transform: np.ndarray
    joint_transforms: list[np.ndarray]
    flange_transform: np.ndarray
    tip_position: np.ndarray
    shaft_point: np.ndarray
    shaft_direction: np.ndarray
    shaft_end: np.ndarray


class MultiArmSystem:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = dict(config)
        common = self.config["arm_common"]
        self.dof = int(common["dof"])
        self.dh_params = common["dh"]["parameters"]
        self.dh_convention = common["dh"].get("convention", "standard").strip().lower()
        self.joint_limits = common.get("joint_limits", {})
        self.joint_offsets = common.get("joint_offsets", [0.0] * self.dof)
        self.joint_signs = common.get("joint_signs", [1.0] * self.dof)

        tool = common["tool"]
        self.tip_local = np.asarray(tool["tip_in_flange"]["translation"], dtype=float)
        self.shaft_local = np.asarray(tool["shaft_in_flange"]["translation"], dtype=float)
        self.shaft_axis_local = normalize(tool["shaft_axis_local"])
        self.shaft_length = float(tool.get("shaft_length", 0.0) or 0.0)

    @property
    def arm_names(self) -> list[str]:
        return [name for name, cfg in self.config["arms"].items() if cfg.get("enabled", True)]

    def world_transform(self) -> np.ndarray:
        origin = self.config.get("world", {}).get("origin", {})
        return pose_matrix(
            origin.get("translation", [0.0, 0.0, 0.0]),
            origin.get("rpy", [0.0, 0.0, 0.0]),
        )

    def base_transform(self, arm_name: str) -> np.ndarray:
        arm_cfg = self.config["arms"][arm_name]
        base_pose = arm_cfg["base_pose_in_world"]
        return self.world_transform() @ pose_matrix(base_pose["translation"], base_pose["rpy"])

    def resolve_q(self, arm_name: str, q_input: Sequence[float] | None = None) -> np.ndarray:
        if q_input is None:
            q_input = self.config["arms"][arm_name]["home_q"]
        q = np.asarray(q_input, dtype=float)
        if q.shape != (self.dof,):
            raise ValueError(f"{arm_name} expects {self.dof} joints, got shape {q.shape}.")
        return q

    def compute_arm_state(self, arm_name: str, q_input: Sequence[float] | None = None) -> ArmState:
        q_input_array = self.resolve_q(arm_name, q_input)
        q_model = map_joint_state(q_input_array, self.joint_offsets, self.joint_signs)
        base = self.base_transform(arm_name)
        chain = compute_chain(base, self.dh_params, q_model, self.dh_convention)
        flange = chain[-1]
        tip = apply_pose(flange, self.tip_local)
        shaft_point = apply_pose(flange, self.shaft_local)
        shaft_direction = normalize(flange[:3, :3] @ self.shaft_axis_local)
        shaft_end = shaft_point + shaft_direction * self.shaft_length if self.shaft_length > 0 else tip
        return ArmState(
            name=arm_name,
            q_input=q_input_array,
            q_model=q_model,
            base_transform=base,
            joint_transforms=chain,
            flange_transform=flange,
            tip_position=tip,
            shaft_point=shaft_point,
            shaft_direction=shaft_direction,
            shaft_end=shaft_end,
        )

    def compute_state(self, q_by_arm: Mapping[str, Sequence[float]] | None = None) -> dict[str, ArmState]:
        q_by_arm = q_by_arm or {}
        return {name: self.compute_arm_state(name, q_by_arm.get(name)) for name in self.arm_names}

    def joint_limit_margin(self, q_model: Sequence[float]) -> np.ndarray | None:
        lower = self.joint_limits.get("lower")
        upper = self.joint_limits.get("upper")
        if lower is None or upper is None:
            return None
        q = np.asarray(q_model, dtype=float)
        return np.minimum(q - np.asarray(lower, dtype=float), np.asarray(upper, dtype=float) - q)

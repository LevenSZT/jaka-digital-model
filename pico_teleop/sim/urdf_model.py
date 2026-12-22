from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .transforms import pose_matrix


@dataclass(frozen=True)
class URDFJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    axis: np.ndarray
    lower: float | None
    upper: float | None
    velocity: float | None
    effort: float | None
    mimic_joint: str | None = None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0


@dataclass(frozen=True)
class URDFLink:
    name: str
    visual_mesh: str | None
    collision_mesh: str | None


@dataclass(frozen=True)
class URDFRobotModel:
    name: str
    links: dict[str, URDFLink]
    joints: list[URDFJoint]

    @property
    def actuated_joints(self) -> list[URDFJoint]:
        return [joint for joint in self.joints if joint.joint_type in ("revolute", "continuous") and joint.mimic_joint is None]

    @property
    def joint_limits(self) -> dict[str, list[float]]:
        lowers = []
        uppers = []
        velocities = []
        for joint in self.actuated_joints:
            lowers.append(float("-inf") if joint.lower is None else joint.lower)
            uppers.append(float("inf") if joint.upper is None else joint.upper)
            velocities.append(float("inf") if joint.velocity is None else joint.velocity)
        return {"lower": lowers, "upper": uppers, "velocity": velocities}


def _float_list(text: str | None, default: Sequence[float]) -> np.ndarray:
    if not text:
        return np.asarray(default, dtype=float)
    return np.asarray([float(item) for item in text.split()], dtype=float)


def parse_urdf(path: str | Path) -> URDFRobotModel:
    path = Path(path)
    root = ET.parse(path).getroot()
    links: dict[str, URDFLink] = {}
    for link_el in root.findall("link"):
        name = link_el.attrib["name"]
        visual_mesh = _mesh_filename(link_el.find("visual"))
        collision_mesh = _mesh_filename(link_el.find("collision"))
        links[name] = URDFLink(name=name, visual_mesh=visual_mesh, collision_mesh=collision_mesh)

    joints: list[URDFJoint] = []
    for joint_el in root.findall("joint"):
        origin_el = joint_el.find("origin")
        axis_el = joint_el.find("axis")
        limit_el = joint_el.find("limit")
        mimic_el = joint_el.find("mimic")
        joints.append(
            URDFJoint(
                name=joint_el.attrib["name"],
                joint_type=joint_el.attrib["type"],
                parent=joint_el.find("parent").attrib["link"],
                child=joint_el.find("child").attrib["link"],
                origin_xyz=_float_list(origin_el.attrib.get("xyz") if origin_el is not None else None, [0, 0, 0]),
                origin_rpy=_float_list(origin_el.attrib.get("rpy") if origin_el is not None else None, [0, 0, 0]),
                axis=_float_list(axis_el.attrib.get("xyz") if axis_el is not None else None, [0, 0, 1]),
                lower=_optional_float(limit_el, "lower"),
                upper=_optional_float(limit_el, "upper"),
                velocity=_optional_float(limit_el, "velocity"),
                effort=_optional_float(limit_el, "effort"),
                mimic_joint=mimic_el.get('joint') if mimic_el is not None else None,
                mimic_multiplier=float(mimic_el.get('multiplier', '1')) if mimic_el is not None else 1.0,
                mimic_offset=float(mimic_el.get('offset', '0')) if mimic_el is not None else 0.0,
            )
        )
    return URDFRobotModel(name=root.attrib.get("name", path.stem), links=links, joints=joints)


def _mesh_filename(element: ET.Element | None) -> str | None:
    if element is None:
        return None
    mesh = element.find("./geometry/mesh")
    if mesh is None:
        return None
    return mesh.attrib.get("filename")


def _optional_float(element: ET.Element | None, key: str) -> float | None:
    if element is None or key not in element.attrib:
        return None
    return float(element.attrib[key])


def axis_angle_transform(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c = math.cos(angle)
    s = math.sin(angle)
    c1 = 1.0 - c
    rotation = np.array(
        [
            [c + x * x * c1, x * y * c1 - z * s, x * z * c1 + y * s],
            [y * x * c1 + z * s, c + y * y * c1, y * z * c1 - x * s],
            [z * x * c1 - y * s, z * y * c1 + x * s, c + z * z * c1],
        ],
        dtype=float,
    )
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation
    return transform


def compute_urdf_chain(model: URDFRobotModel, q: Sequence[float], root_link: str = "world") -> dict[str, np.ndarray]:
    q = np.asarray(q, dtype=float)
    transforms = {root_link: np.eye(4, dtype=float)}
    if q.shape != (len(model.actuated_joints),) or not np.isfinite(q).all():
        raise ValueError('Invalid URDF joint vector')
    angles = dict(zip((j.name for j in model.actuated_joints), q))
    remaining = list(model.joints)
    while remaining:
        progressed = False
        for joint in remaining[:]:
            if joint.parent not in transforms:
                continue
            origin = pose_matrix(joint.origin_xyz, joint.origin_rpy)
            motion = np.eye(4, dtype=float)
            if joint.joint_type in ("revolute", "continuous"):
                if joint.mimic_joint is not None:
                    if joint.mimic_joint not in angles:
                        continue
                    angles[joint.name] = angles[joint.mimic_joint] * joint.mimic_multiplier + joint.mimic_offset
                motion = axis_angle_transform(joint.axis, angles[joint.name])
            transforms[joint.child] = transforms[joint.parent] @ origin @ motion
            remaining.remove(joint)
            progressed = True
        if not progressed:
            names = ", ".join(joint.name for joint in remaining)
            raise ValueError(f"Could not resolve URDF joint chain: {names}")
    return transforms

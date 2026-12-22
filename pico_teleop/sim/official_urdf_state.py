from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .config import load_sim_config
from .joint_state import load_joint_state_by_arm
from .transforms import apply_pose, normalize, pose_matrix
from .urdf_model import URDFRobotModel, compute_urdf_chain, parse_urdf
from .instrument import instrument_geometry
from .solid_tools import solid_tool_geometry, tool_parts


def _vec(value: np.ndarray) -> list[float]:
    return [float(item) for item in value]


def _mat(value: np.ndarray) -> list[list[float]]:
    return [[float(item) for item in row] for row in value]


def _package_to_mesh_url(filename: str | None) -> str | None:
    if not filename:
        return None
    prefix = "package://jaka_description/"
    if filename.startswith(prefix):
        return "/assets/jaka_description/" + filename[len(prefix) :]
    if filename.startswith("package://夹爪器械/"):
        return "/assets/grip_urdf/" + filename[len("package://夹爪器械/") :]
    return filename


def _tool_config(config: dict[str, Any], arm_cfg: dict[str, Any]) -> dict[str, Any]:
    tool = dict(config["arm_common"]["tool"])
    tool.update(arm_cfg.get("tool", {}))
    return tool


def _link_order(model: URDFRobotModel) -> list[str]:
    names = []
    for joint in model.joints:
        if joint.child in model.links and joint.child not in names:
            names.append(joint.child)
    for name, link in model.links.items():
        if name not in names and (link.visual_mesh or link.collision_mesh):
            names.append(name)
    return names


def _endoscope_to_json(tool_cfg: dict[str, Any], link6: np.ndarray, shaft_point: np.ndarray, tip: np.ndarray) -> dict[str, Any] | None:
    endoscope_cfg = tool_cfg.get("endoscope")
    if not endoscope_cfg:
        return None
    baseline = float(endoscope_cfg.get("baseline", 0.06))
    camera_forward_offset = float(endoscope_cfg.get("camera_forward_offset", 0.0))
    camera_side_axis = np.asarray(endoscope_cfg.get("camera_side_axis_local", [1.0, 0.0, 0.0]), dtype=float)
    camera_forward_axis = np.asarray(endoscope_cfg.get("camera_forward_axis_local", [0.0, 0.0, 1.0]), dtype=float)
    side = normalize(link6[:3, :3] @ camera_side_axis)
    forward = normalize(link6[:3, :3] @ camera_forward_axis)
    camera_center = tip + forward * camera_forward_offset
    return {
        "type": str(endoscope_cfg.get("type", "binocular")),
        "length": float(endoscope_cfg.get("length", np.linalg.norm(tip - shaft_point))),
        "diameter": float(endoscope_cfg.get("diameter", 0.012)),
        "body_start": _vec(shaft_point),
        "body_end": _vec(tip),
        "left_camera": _vec(camera_center - side * baseline * 0.5),
        "right_camera": _vec(camera_center + side * baseline * 0.5),
        "baseline": baseline,
        "camera_center": _vec(camera_center),
        "camera_forward": _vec(forward),
        "camera_up": _vec(normalize(np.cross(forward, side))),
        "vertical_fov_deg": float(endoscope_cfg.get("vertical_fov_deg", 70.0)),
    }


def official_tool_geometry(
    config: dict[str, Any],
    model: URDFRobotModel,
    arm_name: str,
    q: Sequence[float],
) -> dict[str, np.ndarray]:
    arm_cfg = config["arms"][arm_name]
    base_pose = arm_cfg["base_pose_in_world"]
    base = pose_matrix(base_pose["translation"], base_pose["rpy"])
    link6 = base @ compute_urdf_chain(model, q)["Link_6"]
    tool_cfg = _tool_config(config, arm_cfg)
    if arm_cfg.get("solid_tool"):
        solid = solid_tool_geometry(arm_cfg["solid_tool"], link6)
        return {
            "link6": link6, "arm_end": link6[:3, 3].copy(),
            **{name: solid[name] for name in ("tip", "shaft_point", "shaft_direction", "shaft_end")},
        }
    if arm_cfg.get("instrument"):
        instrument = instrument_geometry(arm_cfg["instrument"], link6)
        return {
            "link6": link6, "arm_end": link6[:3, 3].copy(),
            **{name: instrument[name] for name in ("tip", "shaft_point", "shaft_direction", "shaft_end")},
        }
    tip_local = np.asarray(tool_cfg["tip_in_flange"]["translation"], dtype=float)
    shaft_local = np.asarray(tool_cfg["shaft_in_flange"]["translation"], dtype=float)
    shaft_axis_local = normalize(tool_cfg["shaft_axis_local"])
    shaft_length = float(tool_cfg.get("shaft_length", 0.0) or 0.0)
    tip = apply_pose(link6, tip_local)
    shaft_point = apply_pose(link6, shaft_local)
    shaft_direction = normalize(link6[:3, :3] @ shaft_axis_local)
    shaft_end = shaft_point + shaft_direction * shaft_length if shaft_length > 0 else tip
    return {
        "link6": link6,
        "arm_end": link6[:3, 3].copy(),
        "tip": tip,
        "shaft_point": shaft_point,
        "shaft_direction": shaft_direction,
        "shaft_end": shaft_end,
    }


def official_arm_state_to_json(
    arm_name: str,
    config: dict[str, Any],
    model: URDFRobotModel,
    q: Sequence[float],
) -> dict[str, Any]:
    arm_cfg = config["arms"][arm_name]
    base_pose = arm_cfg["base_pose_in_world"]
    base = pose_matrix(base_pose["translation"], base_pose["rpy"])
    chain = compute_urdf_chain(model, q)
    link_transforms = {name: base @ transform for name, transform in chain.items()}

    tool_cfg = _tool_config(config, arm_cfg)
    geometry = official_tool_geometry(config, model, arm_name, q)
    link6 = geometry["link6"]
    tip = geometry["tip"]
    shaft_point = geometry["shaft_point"]
    shaft_direction = geometry["shaft_direction"]
    shaft_end = geometry["shaft_end"]

    link_order = _link_order(model)
    joints = [_vec(link_transforms[name][:3, 3]) for name in link_order if name in link_transforms]
    meshes = []
    for name in link_order:
        link = model.links.get(name)
        transform = link_transforms.get(name)
        if not link or transform is None:
            continue
        meshes.append(
            {
                "link": name,
                "visual_mesh": _package_to_mesh_url(link.visual_mesh),
                "collision_mesh": _package_to_mesh_url(link.collision_mesh),
                "transform": _mat(transform),
            }
        )

    instrument_state = None
    if arm_cfg.get("instrument"):
        settings = arm_cfg["instrument"]
        attached = instrument_geometry(settings, link6)
        for name, link in attached["model"].links.items():
            meshes.append({
                "link": "instrument_" + name,
                "visual_mesh": _package_to_mesh_url(link.visual_mesh),
                "collision_mesh": _package_to_mesh_url(link.collision_mesh),
                "transform": _mat(attached["chain"][name]),
            })
        instrument_state = {
            "gripper_opening": settings.get('gripper_opening', 1.0),
            "q": _vec(attached["q"]),
            "joint_names": [joint.name for joint in attached["model"].actuated_joints],
            "mount_in_flange": settings["mount_in_flange"],
            "tcp": settings["tcp"],
        }

    endoscope = _endoscope_to_json(tool_cfg, link6, shaft_point, tip)
    if arm_cfg.get("solid_tool"):
        spec = arm_cfg["solid_tool"]
        solid = solid_tool_geometry(spec, link6)
        parts, start = tool_parts(spec)
        for part in parts:
            meshes.append({
                "link": "tool_" + part["name"],
                "visual_mesh": f"/assets/solid_tools/{arm_name}/{part['name']}.stl",
                "collision_mesh": None,
                "transform": _mat(solid["base"] @ pose_matrix(part["xyz"], [0, 0, 0])),
                "color": part["color"],
            })
        if spec["kind"] == "binocular_endoscope":
            endoscope = _endoscope_to_json({"endoscope": {
                "type": "binocular", "baseline": spec["baseline"],
                "diameter": spec["shaft_diameter"], "length": spec["total_length"] - start,
            }}, solid["base"], shaft_point, tip)

    return {
        "name": arm_name,
        "solid_tool": arm_cfg.get("solid_tool"),
        "instrument": instrument_state,
        "color": config.get("visualization", {}).get("colors", {}).get(f"{arm_name}_arm", [0.8, 0.8, 0.8]),
        "base": _vec(base[:3, 3]),
        "joints": joints,
        "tip": _vec(tip),
        "shaft_point": _vec(shaft_point),
        "shaft_direction": _vec(shaft_direction),
        "shaft_end": _vec(shaft_end),
        "meshes": meshes,
        "endoscope": endoscope,
        "q": [float(item) for item in q],
    }


def arm_urdf_path(config: dict[str, Any], arm_name: str) -> str:
    arm_cfg = config.get("arms", {}).get(arm_name, {})
    return str(arm_cfg.get("official_assets", {}).get("urdf") or config["official_assets"]["urdf"])


def model_for_arm(model_override: URDFRobotModel | Mapping[str, URDFRobotModel] | None, arm_name: str) -> URDFRobotModel | None:
    if isinstance(model_override, Mapping):
        return model_override.get(arm_name)
    return model_override


def build_official_urdf_state(
    config_path: str | Path,
    joint_state_path: str | Path | None = None,
    q_by_arm_override: dict[str, list[float]] | None = None,
    config_override: dict[str, Any] | None = None,
    model_override: URDFRobotModel | Mapping[str, URDFRobotModel] | None = None,
    rcm_override: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    config = config_override if config_override is not None else load_sim_config(config_path)
    q_by_arm = load_joint_state_by_arm(joint_state_path, config) if joint_state_path else {}
    if q_by_arm_override:
        q_by_arm.update(q_by_arm_override)

    arms = []
    urdfs = {}
    for arm_name, arm_cfg in config.get("arms", {}).items():
        if not arm_cfg.get("enabled", True):
            continue
        urdf_path = arm_urdf_path(config, arm_name)
        model = model_for_arm(model_override, arm_name) or parse_urdf(urdf_path)
        urdfs[arm_name] = str(urdf_path)
        q = q_by_arm.get(arm_name, arm_cfg["home_q"])
        arms.append(official_arm_state_to_json(arm_name, config, model, q))

    colors = config.get("visualization", {}).get("colors", {})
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

    rcm = {
        arm_name: {
            "position": rcm_cfg.get("position"),
            "calibrated": bool(rcm_cfg.get("calibrated", False)),
            "source": rcm_cfg.get("source", "config"),
        }
        for arm_name, rcm_cfg in config.get("rcm", {}).items()
    }
    for arm_name, position in (rcm_override or {}).items():
        rcm[arm_name] = {
            "position": position,
            "calibrated": True,
            "source": "runtime_a_button",
        }

    return {
        "type": "sim_state",
        "model_type": "official_urdf",
        "units": config.get("units", {}),
        "arms": arms,
        "frame": frame,
        "scene_reference": config.get("scene_reference", {}),
        "abdomen": abdomen,
        "rcm": rcm,
        "source": {
            "config_path": str(config_path),
            "joint_state_path": str(joint_state_path) if joint_state_path else None,
            "urdf": urdfs,
        },
    }


def official_tip_position(config: dict[str, Any], model: URDFRobotModel, arm_name: str, q: Sequence[float]) -> np.ndarray:
    return official_tool_geometry(config, model, arm_name, q)["tip"]

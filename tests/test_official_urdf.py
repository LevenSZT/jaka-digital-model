import numpy as np

from pico_teleop.sim import MultiArmSystem, load_sim_config
from pico_teleop.sim.joint_state import load_joint_state_by_arm
from pico_teleop.sim.official_urdf_ik import solve_official_position_ik
from pico_teleop.sim.official_urdf_state import (
    arm_urdf_path,
    build_official_urdf_state,
    official_tip_position,
    official_tool_geometry,
)
from pico_teleop.sim.urdf_model import compute_urdf_chain, parse_urdf
from pico_teleop.webxr_server import WebXRState


def test_official_config_joint_limits_allow_recorded_left_j1():
    config = load_sim_config("configs/jaka_multi_arm_official.yaml")
    q_by_arm = load_joint_state_by_arm("Jaka-sim/dual_robot_joint_state.yaml", config)
    system = MultiArmSystem(config)
    left_state = system.compute_arm_state("left", q_by_arm["left"])
    margin = system.joint_limit_margin(left_state.q_model)

    assert margin is not None
    assert margin[0] > 0


def test_official_config_matches_urdf_link6_position_within_few_millimeters():
    config = load_sim_config("configs/jaka_multi_arm_official.yaml")
    q_by_arm = load_joint_state_by_arm("Jaka-sim/dual_robot_joint_state.yaml", config)
    system = MultiArmSystem(config)
    model = parse_urdf("external/jaka_ros2_zu3/src/jaka_description/urdf/jaka_zu3.urdf")

    q = q_by_arm["right"]
    state = system.compute_arm_state("right", q)
    flange_in_base = np.linalg.inv(state.base_transform) @ state.flange_transform
    urdf_link6 = compute_urdf_chain(model, q)["Link_6"]

    assert np.linalg.norm(flange_in_base[:3, 3] - urdf_link6[:3, 3]) < 0.005


def test_official_urdf_state_exposes_mesh_assets():
    state = build_official_urdf_state(
        "configs/jaka_multi_arm_official.yaml",
        "Jaka-sim/dual_robot_joint_state.yaml",
    )

    assert state["model_type"] == "official_urdf"
    assert state["arms"]
    first_mesh = state["arms"][0]["meshes"][0]
    assert first_mesh["visual_mesh"].startswith("/assets/jaka_description/meshes/jaka_zu3_meshes/")
    assert first_mesh["transform"]


def test_official_state_includes_minicobo_assistant_endoscope():
    state = build_official_urdf_state("configs/jaka_multi_arm_official.yaml")
    arms = {arm["name"]: arm for arm in state["arms"]}

    assert set(arms) == {"left", "right", "assistant"}
    assistant = arms["assistant"]
    assert assistant["meshes"][0]["visual_mesh"].startswith(
        "/assets/jaka_description/meshes/jaka_minicobo_meshes/"
    )
    assert assistant["endoscope"]["type"] == "binocular"
    assert np.isclose(assistant["endoscope"]["length"], 0.542 - 0.090)
    assert np.linalg.norm(
        np.asarray(assistant["endoscope"]["left_camera"])
        - np.asarray(assistant["endoscope"]["right_camera"])
    ) > 0.01


def test_runtime_rcm_freezes_three_arm_points_from_arm_end_axis():
    state = WebXRState(
        sim_config="configs/jaka_multi_arm_official.yaml",
        joint_state="Jaka-sim/dual_robot_joint_state.yaml",
        rcm_config="configs/rcm_constraints.yaml",
    )

    update = state.set_runtime_rcm_from_current()

    assert update["rcm_update"]["success"]
    assert set(update["rcm_update"]["points"]) == {"left", "right", "assistant"}
    assert set(state.runtime_rcm_by_arm) == {"left", "right", "assistant"}
    for arm_name, point in update["rcm_update"]["points"].items():
        model = state.official_models[arm_name]
        geometry = official_tool_geometry(state.sim_config_data, model, arm_name, state.q_by_arm[arm_name])
        expected = geometry["arm_end"] + geometry["shaft_direction"] * 0.4
        assert np.allclose(point, expected)


def test_minicobo_base_stays_on_frame_and_scope_points_at_workspace():
    config = load_sim_config("configs/jaka_multi_arm_official.yaml")
    assistant = config["arms"]["assistant"]
    model = parse_urdf(arm_urdf_path(config, "assistant"))
    geometry = official_tool_geometry(config, model, "assistant", assistant["home_q"])
    target = np.mean([official_tool_geometry(config, parse_urdf(arm_urdf_path(config, name)), name, config["arms"][name]["home_q"])["tip"] for name in ["left", "right"]], axis=0)
    frame = config["frame"]
    frame_top_z = frame["origin_in_world"]["translation"][2] + frame["size"][2] * 0.5
    tip_to_abdomen = target - geometry["tip"]
    alignment = float(np.dot(geometry["shaft_direction"], tip_to_abdomen / np.linalg.norm(tip_to_abdomen)))

    assert np.allclose(assistant["base_pose_in_world"]["rpy"], [0.0, 0.0, 3.14159])
    assert np.isclose(assistant["base_pose_in_world"]["translation"][2], frame_top_z)
    assert alignment > 0.999999


def test_official_urdf_ik_moves_tip_toward_target():
    config = load_sim_config("configs/jaka_multi_arm_official.yaml")
    model = parse_urdf("external/jaka_ros2_zu3/src/jaka_description/urdf/jaka_zu3.urdf")
    q_by_arm = load_joint_state_by_arm("Jaka-sim/dual_robot_joint_state.yaml", config)

    q0 = np.asarray(q_by_arm["right"], dtype=float)
    tip0 = official_tip_position(config, model, "right", q0)
    target = tip0 + np.asarray([0.01, 0.0, 0.0], dtype=float)
    result = solve_official_position_ik(config, model, "right", q0, target, max_iters=12)
    tip1 = official_tip_position(config, model, "right", result.q)

    assert np.linalg.norm(tip1 - target) < np.linalg.norm(tip0 - target)

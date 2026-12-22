import numpy as np

from pico_teleop.sim import MultiArmSystem, load_sim_config
from pico_teleop.sim.ik import solve_position_ik
from pico_teleop.sim.joint_state import load_joint_state_by_arm


def test_jaka_config_loads_in_meters():
    config = load_sim_config("configs/jaka_multi_arm.yaml")
    assert config["units"]["length"] == "m"
    assert np.isclose(config["arm_common"]["dh"]["parameters"][0][2], 0.15055)
    assert np.isclose(config["arm_common"]["tool"]["tip_in_flange"]["translation"][2], 0.6)


def test_jaka_fk_enabled_arms():
    config = load_sim_config("configs/jaka_multi_arm.yaml")
    system = MultiArmSystem(config)
    states = system.compute_state()

    assert system.arm_names == ["left", "right"]
    assert set(states) == {"left", "right"}
    assert states["left"].tip_position.shape == (3,)
    assert np.isfinite(states["right"].flange_transform).all()


def test_joint_state_mapping_uses_robot_id_not_sorted_keys():
    config = load_sim_config("configs/jaka_multi_arm.yaml")
    q_by_arm = load_joint_state_by_arm("Jaka-sim/dual_robot_joint_state.yaml", config)

    assert np.isclose(q_by_arm["left"][0], 4.249440850859513)
    assert np.isclose(q_by_arm["right"][0], -0.878569440935222)


def test_position_ik_moves_tip_toward_target_without_rcm():
    config = load_sim_config("configs/jaka_multi_arm.yaml")
    system = MultiArmSystem(config)
    state = system.compute_arm_state("right")
    target = state.tip_position + np.array([0.01, 0.0, 0.0])

    result = solve_position_ik(system, "right", state.q_input, target, rcm_point=None, max_iters=10)
    updated = system.compute_arm_state("right", result.q)

    assert np.linalg.norm(updated.tip_position - target) < np.linalg.norm(state.tip_position - target)

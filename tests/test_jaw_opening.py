import copy
import json
from pathlib import Path

import numpy as np
from pico_teleop.sim.config import load_sim_config
from pico_teleop.sim.instrument import instrument_geometry
from pico_teleop.sim.urdf_model import compute_urdf_chain, parse_urdf


def test_real_jaws_open_close_about_common_hinge():
    settings = load_sim_config('configs/jaka_multi_arm_official.yaml')['arms']['left']['instrument']
    data = json.loads(Path('outputs/gripper_native/jaw_urdf_build.json').read_text(encoding='utf-8'))
    directions = data['open_directions_in_link_pitch_5']
    pivot = np.array(data['pivot_m'])
    for opening, expected in [(1., 50.), (.5, 25.), (0., 0.)]:
        settings = copy.deepcopy(settings)
        settings['gripper_opening'] = opening
        g = instrument_geometry(settings, np.eye(4))
        parent_inv = np.linalg.inv(g['chain']['link_pitch_5'])
        frames = [parent_inv @ g['chain'][n] for n in ['jaw_c3', 'jaw_c6']]
        for frame in frames:
            assert np.allclose(frame[:3,3], pivot, atol=1e-10)
        a,b = [frame[:3,:3] @ d for frame,d in zip(frames, directions)]
        angle = np.degrees(np.arccos(np.clip(a@b, -1, 1)))
        assert np.isclose(angle, expected, atol=1e-5)
        assert len(g['model'].actuated_joints) == 6
        assert len(g['chain']) == 8


def test_mimic_resolves_when_xml_joint_order_changes():
    from dataclasses import replace
    model = parse_urdf('grip_urdf/urdf/夹爪器械.urdf')
    q = [0.1, -0.2, 0.1, 0.2, -0.1, 0.3]
    expected = compute_urdf_chain(model, q, 'base_link')
    # Reorder only the follower; independent joint vector order is unchanged.
    follower = next(j for j in model.joints if j.mimic_joint)
    reordered = replace(model, joints=[follower] + [j for j in model.joints if j is not follower])
    actual = compute_urdf_chain(reordered, q, 'base_link')
    for name in expected:
        assert np.allclose(actual[name], expected[name])

import numpy as np
import pytest

from pico_teleop.sim.solid_tools import cylinder, chamfered_box, binary_stl, tool_parts, solid_tool_geometry
from pico_teleop.webxr_server import WebXRState
from pico_teleop.sim.official_urdf_state import build_official_urdf_state


def assert_closed_positive_volume(triangles):
    vertices, ids = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = ids.reshape(-1, 3)
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2)
    volume = np.einsum('ij,ij->i', triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6
    assert volume > 0
    return volume


def test_primitives_closed_and_dimensions():
    mesh = cylinder(.04, .025)
    assert_closed_positive_volume(mesh)
    assert np.allclose(np.ptp(mesh.reshape(-1, 3), axis=0), [.04, .04, .025])
    box = chamfered_box(.04, .05, .09, .003)
    volume = assert_closed_positive_volume(box)
    assert np.isclose(volume, (.04*.05 - 2*.003**2)*.09)
    assert len(binary_stl(box)) == 84 + 50*len(box)


def test_invalid_primitives_rejected():
    with pytest.raises(ValueError):
        cylinder(0, .1)
    with pytest.raises(ValueError):
        chamfered_box(.04, .04, .09, .03)


def test_solid_tool_tcp_and_camera_frames_with_test_dimensions():
    # Synthetic dimensions exercise the API; they are not hardware measurements.
    state = WebXRState(sim_config='configs/jaka_multi_arm_official.yaml')
    spec = {'kind': 'binocular_endoscope', 'total_length': .7,
            'adapter_length': .1, 'adapter_width': .04, 'adapter_height': .05,
            'chamfer': .003, 'shaft_diameter': .012, 'lens_diameter': .003,
            'baseline': .006, 'mount_in_flange': {'translation': [0, 0, .02], 'rpy': [0, 0, .4]}}
    state.sim_config_data['arms']['assistant']['solid_tool'] = spec
    scene = state.sim_state()
    arm = next(a for a in scene['arms'] if a['name'] == 'assistant')
    flange = np.asarray(next(m for m in arm['meshes'] if m['link'] == 'Link_6')['transform'])
    expected = flange @ np.array([0, 0, .72, 1])
    assert np.allclose(arm['tip'], expected[:3])
    left, right = np.asarray(arm['endoscope']['left_camera']), np.asarray(arm['endoscope']['right_camera'])
    assert np.allclose((left+right)/2, arm['tip'])
    assert np.isclose(np.linalg.norm(left-right), .006)
    assert len([m for m in arm['meshes'] if m['link'].startswith('tool_')]) == 4
    for part in tool_parts(spec)[0]:
        assert_closed_positive_volume(part['triangles'])


def test_electrode_and_shaft_terminate_at_tcp():
    spec = {'kind': 'electrocautery', 'total_length': .6,
            'adapter_stage1_length': .02, 'adapter_stage2_length': .03,
            'adapter_stage1_diameter': .06, 'adapter_stage2_diameter': .04,
            'electrode_length': .01, 'electrode_diameter': .002, 'shaft_diameter': .005,
            'mount_in_flange': {'translation': [0, 0, 0], 'rpy': [0, 0, 0]}}
    parts, start = tool_parts(spec)
    world = np.concatenate([(p['triangles'] + p['xyz']).reshape(-1, 3) for p in parts])
    geo = solid_tool_geometry(spec, np.eye(4))
    assert np.isclose(world[:, 2].max(), geo['tip'][2])
    assert np.isclose(start, geo['shaft_point'][2])


def test_configured_tools_envelopes_hook_and_baseline():
    state = WebXRState(sim_config='configs/jaka_multi_arm_official.yaml')
    scene = {a['name']: a for a in state.sim_state()['arms']}
    for name, length in [('right', .517), ('assistant', .542)]:
        spec = state.sim_config_data['arms'][name]['solid_tool']
        parts, _ = tool_parts(spec)
        points = np.concatenate([(p['triangles'] + p['xyz']).reshape(-1, 3) for p in parts])
        assert np.isclose(points[:, 2].min(), 0)
        assert np.isclose(points[:, 2].max(), length)
        for part in parts:
            assert_closed_positive_volume(part['triangles'])
        assert all(m['visual_mesh'] in state.solid_tool_assets for m in scene[name]['meshes'] if m['link'].startswith('tool_'))
    right = scene['right']
    assert 'tool_hook' in {m['link'] for m in right['meshes']}
    shaft = np.asarray(right['shaft_direction'])
    tip_offset = np.asarray(right['tip']) - np.asarray(right['shaft_point'])
    assert np.linalg.norm(np.cross(tip_offset, shaft)) > .004
    camera = scene['assistant']['endoscope']
    assert np.isclose(np.linalg.norm(np.array(camera['left_camera']) - camera['right_camera']), .012)
    assert np.isclose(camera['diameter'], .010)


def test_endoscope_home_aims_at_tool_workspace():
    state=WebXRState(sim_config='configs/jaka_multi_arm_official.yaml',joint_state='Jaka-sim/dual_robot_joint_state.yaml')
    arms={a['name']:a for a in state.sim_state()['arms']}
    scope=arms['assistant']['endoscope']
    target=(np.array(arms['left']['tip'])+arms['right']['tip'])/2
    eye=np.array(scope['camera_center'])
    forward=np.array(scope['camera_forward'])
    up=np.array(scope['camera_up'])
    direction=target-eye
    assert np.dot(direction/np.linalg.norm(direction),forward)>1-1e-9
    assert .20<np.linalg.norm(direction)<.30
    assert abs(np.dot(forward,up))<1e-10
    assert np.isclose(np.linalg.norm(up),1)
    assert up[2]>0
    assert np.isclose(scope['vertical_fov_deg'],70)

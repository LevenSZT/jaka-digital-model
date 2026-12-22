import copy
import threading
from http.server import ThreadingHTTPServer
from urllib.request import urlopen

import numpy as np

from pico_teleop.sim.config import load_sim_config
from pico_teleop.sim.instrument import instrument_geometry
from pico_teleop.sim.official_urdf_state import official_tool_geometry
from pico_teleop.sim.official_urdf_ik import solve_official_position_ik
from pico_teleop.sim.urdf_model import compute_urdf_chain, parse_urdf
from pico_teleop.webxr_server import WebXRState, WebXRHandler, ROOT


def make_state():
    return WebXRState(sim_config='configs/jaka_multi_arm_official.yaml',
                      rcm_config='configs/rcm_constraints.yaml')


def test_left_instrument_mount_meshes_and_other_arms():
    state = make_state()
    arms = {a['name']: a for a in state.sim_state()['arms']}
    left = arms['left']
    assert len(left['q']) == 6 and len(left['instrument']['q']) == 6
    meshes = {m['link']: m for m in left['meshes']}
    flange = np.asarray(meshes['Link_6']['transform'])
    mount = np.asarray(meshes['instrument_base_link']['transform'])
    assert np.allclose((np.linalg.inv(flange) @ mount)[:3, 3], [0, 0, .064])
    assert np.allclose(flange[:3, :3], mount[:3, :3])
    assert sum(m['visual_mesh'].startswith('/assets/grip_urdf/') for m in left['meshes']) == 8
    assert arms['right']['instrument'] is None and arms['assistant']['instrument'] is None
    old = copy.deepcopy(state.sim_config_data)
    del old['arms']['left']['instrument']
    for name in ['right', 'assistant']:
        before = official_tool_geometry(old, state.official_models[name], name, state.q_by_arm[name])
        assert np.allclose(arms[name]['tip'], before['tip'])


def test_instrument_articulation_tcp_and_shaft_are_separate():
    config = load_sim_config('configs/jaka_multi_arm_official.yaml')
    settings = config['arms']['left']['instrument']
    zero = instrument_geometry(settings, np.eye(4))
    settings['q'] = [0, .2, -.1, .1, -.2]
    bent = instrument_geometry(settings, np.eye(4))
    assert not np.allclose(zero['tip'], bent['tip'])
    assert np.allclose(zero['shaft_direction'], bent['shaft_direction'])
    assert np.allclose(zero['shaft_point'], bent['shaft_point'])
    tcp = settings['tcp']
    expected = bent['chain'][tcp['link']] @ np.r_[tcp['translation'], 1]
    assert np.allclose(bent['tip'], expected[:3])


def test_left_ik_uses_attached_tcp_and_runtime_rcm():
    state = make_state()
    model = state.official_models['left']
    q = state.q_by_arm['left']
    geometry = official_tool_geometry(state.sim_config_data, model, 'left', q)
    target = geometry['tip'] + [.008, 0, 0]
    result = solve_official_position_ik(state.sim_config_data, model, 'left', q, target)
    after = official_tool_geometry(state.sim_config_data, model, 'left', result.q)
    assert np.linalg.norm(after['tip'] - target) < np.linalg.norm(geometry['tip'] - target)
    update = state.set_runtime_rcm_from_current()
    point = np.asarray(update['rcm_update']['points']['left'])
    assert np.linalg.norm(np.cross(point - geometry['shaft_point'], geometry['shaft_direction'])) < 1e-10


def test_instrument_assets_served_over_http():
    class Handler(WebXRHandler):
        state = make_state()
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f'http://127.0.0.1:{server.server_port}'
        for path in (ROOT / 'grip_urdf/meshes').glob('*.STL'):
            with urlopen(base + '/assets/grip_urdf/meshes/' + path.name) as response:
                assert response.status == 200
                assert response.read() == path.read_bytes()
        with urlopen(base + '/sim_state') as response:
            assert b'instrument_base_link' in response.read()
        for url, expected in Handler.state.solid_tool_assets.items():
            with urlopen(base + url) as response:
                assert response.status == 200
                assert response.read() == expected
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

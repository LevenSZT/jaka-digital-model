import copy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pico_teleop.sim.config import load_sim_config
from pico_teleop.sim.wrist import solve_wrist
from pico_teleop.webxr_server import WebXRState


def test_wrist_relative_zero_sign_and_limits():
    config=load_sim_config('configs/jaka_multi_arm_official.yaml')['arms']['left']['instrument']
    initial=list(config['q'])
    q,error=solve_wrist(config,initial,[0,0,0,1])
    assert np.allclose(q,initial) and error<1e-8
    delta=Rotation.from_euler('xyz',[.15,.1,.3]).as_quat()
    positive=copy.deepcopy(config)
    negative=copy.deepcopy(config)
    for _ in range(30):
        positive['q'],error=solve_wrist(positive,initial,delta)
        negative['q'],_=solve_wrist(negative,initial,-delta)
    assert error<.005
    assert np.allclose(positive['q'],negative['q'])
    assert np.max(np.abs(positive['q'][1:]))<=.5
    with pytest.raises(ValueError):solve_wrist(config,initial,[0,0,0,0])


def test_control_wrist_preserves_shaft_and_allows_tip_motion():
    state=WebXRState(sim_config='configs/jaka_multi_arm_official.yaml')
    tip=state.sim_state()['arms'][0]['tip']
    state.set_runtime_rcm_from_current()
    arm_q=list(state.q_by_arm['left'])
    from pico_teleop.sim.official_urdf_state import official_tool_geometry
    before_geometry=official_tool_geometry(state.sim_config_data,state.official_models['left'],'left',arm_q)
    state.begin_control('left')
    delta=Rotation.from_euler('xyz',[.05,.04,.08]).as_quat().tolist()
    for _ in range(5):
        result=state.solve_control('left',tip,delta,.7)
    instrument=result['arms'][0]['instrument']
    assert np.linalg.norm(instrument['q'])>.02
    assert np.isclose(instrument['gripper_opening'],.3)
    assert np.array_equal(state.q_by_arm['left'],arm_q)
    after_geometry=official_tool_geometry(state.sim_config_data,state.official_models['left'],'left',arm_q)
    assert np.allclose(after_geometry['shaft_point'],before_geometry['shaft_point'])
    assert np.allclose(after_geometry['shaft_direction'],before_geometry['shaft_direction'])
    assert np.linalg.norm(np.array(result['arms'][0]['tip'])-tip)>1e-5
    assert result['ik']['arm_held_for_wrist']
    assert result['ik']['rcm_active']
    before=copy.deepcopy(state.sim_config_data)
    assert state.solve_control('left',[float('nan'),0,0])['type']=='control_error'
    assert state.sim_config_data==before


def test_legacy_proxy_backend_contact_only():
    # Optional historical proxy test; not part of real-jaw acceptance.
    pytest.importorskip("mujoco")
    from pico_teleop.sim.tabletop import TabletopSimulation
    rotation=np.diag([1,-1,-1])
    sim=TabletopSimulation([0,0,.1],rotation)
    sim.step(250)
    assert np.isclose(sim.data.xpos[sim.ids['ring']][2],sim.top+.014,atol=.001)
    sim.set_target([0,0,sim.top+.008],rotation,1);sim.step(650)
    sim.set_target([0,0,sim.top+.008],rotation,0);sim.step(1000)
    assert sim.contacts=={'jaw_left','jaw_right'}
    for z in np.linspace(.008,.06,650):
        sim.set_target([0,0,sim.top+z],rotation,0);sim.step()
    sim.step(500)
    assert sim.ever_lifted and len(sim.contacts)==2
    assert sim.data.xpos[sim.ids['ring']][2]>sim.top+.04
    target=sim.goal_tip.copy()
    target[:2]+=sim.peg[:2]-sim.data.xpos[sim.ids['ring']][:2]
    sim.set_target(target,rotation,0);sim.step(1200)
    target[2]=sim.top+.010
    sim.set_target(target,rotation,0);sim.step(1500)
    sim.set_target(target,rotation,1);sim.step(1500)
    assert sim.success and not sim.contacts
    assert np.isfinite(sim.data.qpos).all()
    # Only the tool servo is welded. Ring has a free joint and is never attached.
    assert sim.model.neq==1
    sim.reset()
    assert not sim.success and not sim.ever_lifted


def test_proxy_training_entrypoint_is_disabled():
    from pico_teleop.sim.training_state import TrainingState
    with pytest.raises(RuntimeError, match='真实器械'):
        TrainingState(sim_config='configs/jaka_multi_arm_official.yaml')


def test_roll_directly_spins_shaft_without_changing_bent_wrist():
    from pico_teleop.sim.instrument import instrument_geometry
    config=load_sim_config('configs/jaka_multi_arm_official.yaml')['arms']['left']['instrument']
    reference=[.2, .15, -.12, .2, -.1]
    for angle in [1.2, -1.2]:
        settings=copy.deepcopy(config)
        settings['q']=reference.copy()
        before=instrument_geometry(settings,np.eye(4))
        for _ in range(25):
            settings['q'],error=solve_wrist(settings,reference,Rotation.from_euler('z',angle).as_quat())
        assert np.isclose(settings['q'][0],reference[0]+angle)
        assert np.allclose(settings['q'][1:],reference[1:])
        assert error<1e-8
        after=instrument_geometry(settings,np.eye(4))
        # Every distal orientation follows the shaft rotation, including both jaws.
        expected=Rotation.from_rotvec(before['shaft_direction']*angle).as_matrix()
        for name in ['link_pitch_5','jaw_c3','jaw_c6']:
            assert np.allclose(after['chain'][name][:3,:3],expected@before['chain'][name][:3,:3])


def test_yaw_pitch_do_not_leak_into_shaft_roll():
    config=load_sim_config('configs/jaka_multi_arm_official.yaml')['arms']['left']['instrument']
    config['q'][0]=.4
    reference=list(config['q'])
    for _ in range(30):
        config['q'],_=solve_wrist(config,reference,Rotation.from_euler('xyz',[.15,.1,0]).as_quat())
    assert np.isclose(config['q'][0],.4)
    assert np.linalg.norm(config['q'][1:])>.01


def test_translation_arm_solution_is_independent_of_wrist_bend():
    states=[WebXRState(sim_config='configs/jaka_multi_arm_official.yaml') for _ in range(2)]
    tip=np.array(states[0].sim_state()['arms'][0]['tip'])
    for state in states:
        state.set_runtime_rcm_from_current()
        state.begin_control('left')
    target=(tip+[.004,0,0]).tolist()
    for _ in range(5):
        states[0].solve_control('left',target,[0,0,0,1])
        states[1].solve_control('left',target,Rotation.from_euler('xyz',[.15,.1,.3]).as_quat().tolist())
    assert np.allclose(states[0].q_by_arm['left'],states[1].q_by_arm['left'])
    assert not np.allclose(states[0].sim_state()['arms'][0]['tip'],states[1].sim_state()['arms'][0]['tip'])

@pytest.mark.parametrize("converged,delta,expected", [
    (False, .01, "ik_not_converged"),
    (True, .6, "velocity_limit"),
])
def test_rejected_motion_preserves_arm_and_instrument(monkeypatch, converged, delta, expected):
    from pico_teleop.sim.official_urdf_ik import OfficialIKResult
    state = WebXRState(sim_config="configs/jaka_multi_arm_official.yaml")
    state.begin_control("left")
    q = np.array(state.q_by_arm["left"])
    tool = state.sim_config_data["arms"]["left"]["instrument"]
    before = copy.deepcopy(tool)
    tip = np.array(state.sim_state()["arms"][0]["tip"])
    candidate = q.copy()
    candidate[0] += delta
    monkeypatch.setattr("pico_teleop.webxr_server.solve_official_position_ik",
                        lambda *a, **kw: OfficialIKResult(converged, candidate, 1, .0001))
    result = state.solve_control("left",(tip+[.02,0,0]).tolist(),[0,0,.1,.995],.7,sample_time=1.)
    assert result["ik"]["reason"] == expected
    assert not result["ik"]["accepted"]
    assert np.array_equal(state.q_by_arm["left"],q)
    assert tool == before

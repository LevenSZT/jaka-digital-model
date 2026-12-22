import threading
import time

import numpy as np

from ..webxr_server import WebXRState
from .instrument import instrument_geometry
from .official_urdf_state import official_tool_geometry


class TrainingState(WebXRState):
    def __init__(self, **kwargs):
        raise RuntimeError(
            '套环训练入口已暂停：原先的平行夹爪不符合真实器械。'
            '需先确认原始钳口部件、铰链与传动；查看 docs/gripper_mechanism_audit.md。'
            '原始器械可用 python scripts/desktop_twin.py 查看。'
        )
        from .tabletop import TabletopSimulation
        super().__init__(**kwargs)
        tip, rotation = self.tool_pose()
        self.training = TabletopSimulation(tip, rotation)
        for name, blob in self.training.assets.items():
            self.solid_tool_assets[f'/assets/solid_tools/training/{name}.stl'] = blob
        self.stop_event = threading.Event()
        self.worker = None
        self.physics_error = None

    def tool_pose(self):
        settings = self.sim_config_data['arms']['left']['instrument']
        geo = official_tool_geometry(self.sim_config_data, self.official_models['left'], 'left', self.q_by_arm['left'])
        attached = instrument_geometry(settings, geo['link6'])
        end = attached['chain'][settings['tcp']['link']]
        # Original distal link extends along local Y; proxy jaws extend along Z.
        rotation = end[:3, :3] @ np.array([[1,0,0],[0,0,1],[0,-1,0]])
        return geo['tip'], rotation

    def sim_state(self):
        state = super().sim_state()
        if hasattr(self, 'training'):
            environment, task = self.training.snapshot()
            state['environment'] = [environment]
            state['task'] = task
            state['task']['physics_error'] = self.physics_error
            state['abdomen'] = None
            for arm in state['arms']:
                if arm['name'] == 'left':
                    arm['meshes'] = [m for m in arm['meshes'] if m['link'] != 'instrument_link_pitch_5']
        return state

    def reset_task(self):
        with self.lock:
            tip, rotation = self.tool_pose()
            self.training.initial_tip = tip.copy()
            self.training.initial_rotation = rotation.copy()
            self.sim_config_data['arms']['left']['instrument']['gripper_opening'] = 1.0
            self.training.reset()
            return self.sim_state()

    def start(self):
        def run():
            deadline = time.monotonic()
            counter = 0
            try:
                while not self.stop_event.is_set():
                    with self.lock:
                        if counter % 10 == 0:
                            tip, rotation = self.tool_pose()
                            opening = self.sim_config_data['arms']['left']['instrument'].get('gripper_opening', 1.)
                            self.training.set_target(tip, rotation, opening)
                        self.training.step()
                        counter += 1
                        update = self.sim_state() if counter % 25 == 0 else None
                    if update:
                        update['type'] = 'sim_state_update'
                        self.broadcast_json(update)
                    deadline += self.training.dt
                    now = time.monotonic()
                    if now-deadline > .1:
                        deadline = now
                    self.stop_event.wait(max(0, deadline-now))
            except Exception as exc:
                self.physics_error = str(exc)
                self.stop_event.set()
        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def close(self):
        self.stop_event.set()
        if self.worker:
            self.worker.join(timeout=3)

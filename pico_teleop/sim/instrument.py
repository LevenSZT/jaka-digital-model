"""Independent instrument FK attached to a robot flange (meters/radians)."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .transforms import apply_pose, normalize, pose_matrix
from .urdf_model import compute_urdf_chain, parse_urdf

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=16)
def instrument_model(path):
    return parse_urdf(ROOT / path)


def instrument_joint_vector(settings, wrist_q=None):
    """Keep the five wrist inputs separate from the virtual jaw closing input."""
    q = np.asarray(settings['q'] if wrist_q is None else wrist_q, dtype=float)
    model = instrument_model(settings['urdf'])
    if model.actuated_joints[-1].name == 'jaw_close':
        opening = float(settings.get('gripper_opening', 1.0))
        if not np.isfinite(opening) or not 0 <= opening <= 1:
            raise ValueError('Invalid gripper opening')
        q = np.append(q, (1.0-opening)*model.actuated_joints[-1].upper)
    return q


def instrument_geometry(settings, flange):
    model = instrument_model(settings['urdf'])
    q = instrument_joint_vector(settings)
    joints = model.actuated_joints
    if q.shape != (len(joints),) or not np.isfinite(q).all():
        raise ValueError('Invalid instrument joint vector')
    for angle, joint in zip(q, joints):
        if joint.lower is not None and angle < joint.lower or joint.upper is not None and angle > joint.upper:
            raise ValueError(f'Instrument joint outside limits: {joint.name}')
    mount = settings['mount_in_flange']
    base = flange @ pose_matrix(mount['translation'], mount['rpy'])
    local = compute_urdf_chain(model, q, root_link=settings['root_link'])
    chain = {name: base @ matrix for name, matrix in local.items()}
    tcp = settings['tcp']
    shaft = settings['shaft']
    shaft_frame = chain[shaft['link']]
    return {
        'model': model, 'q': q, 'chain': chain, 'base': base,
        'tip': apply_pose(chain[tcp['link']], tcp['translation']),
        'shaft_point': apply_pose(shaft_frame, shaft['translation']),
        'shaft_direction': normalize(shaft_frame[:3, :3] @ np.asarray(shaft['axis'])),
        'shaft_end': apply_pose(shaft_frame, shaft['end_translation']),
    }

"""Direct shaft roll plus four-joint wrist bending IK.

The mapping is a simulation mapping, not a calibrated cable transmission.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .instrument import instrument_model, instrument_joint_vector
from .urdf_model import compute_urdf_chain


def solve_wrist(settings, reference_q, delta_xyzw):
    quat = np.asarray(delta_xyzw, dtype=float)
    if quat.shape != (4,) or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-8:
        raise ValueError('Invalid wrist quaternion')
    model = instrument_model(settings['urdf'])
    def orientation(q):
        return compute_urdf_chain(model, instrument_joint_vector(settings, q), settings['root_link'])[settings['tcp']['link']][:3, :3]
    reference_q = np.asarray(reference_q, dtype=float)
    # Same convention as the desktop: Rz(roll) @ Ry(yaw) @ Rx(pitch).
    # Controller local Z directly commands the existing shaft roll joint.
    pitch, yaw, roll = Rotation.from_quat(quat).as_euler('xyz')
    bend = Rotation.from_euler('xyz', [pitch, yaw, 0]).as_matrix()
    def bend_orientation(q):
        neutral = np.asarray(q, dtype=float).copy()
        neutral[0] = 0.0
        return orientation(neutral)
    basis = np.asarray(settings.get('wrist_basis', np.eye(3)), dtype=float)
    target = bend_orientation(reference_q) @ basis @ bend @ basis.T
    q = np.asarray(settings['q'], dtype=float).copy()
    lower = np.array([j.lower for j in model.actuated_joints[:len(q)]])
    upper = np.array([j.upper for j in model.actuated_joints[:len(q)]])
    def residual(q):
        return Rotation.from_matrix(bend_orientation(q).T @ target).as_rotvec()
    for _ in range(12):
        error = residual(q)
        if np.linalg.norm(error) < .002:
            break
        jac = np.column_stack([(residual(q + np.eye(len(q))[i]*1e-5)-error)/1e-5 for i in range(1, len(q))])
        dq = -np.linalg.solve(jac.T@jac + .002*np.eye(len(q)-1), jac.T@error + .002*(q[1:]-reference_q[1:]))
        q[1:] = np.clip(q[1:] + np.clip(dq, -.08, .08), lower[1:], upper[1:])
    q[0] = np.clip(reference_q[0] + roll, lower[0], upper[0])
    # Per-command step bound; receiver frequency does not define a physical velocity.
    q0 = np.asarray(settings['q'])
    q = np.clip(q, q0-.06, q0+.06)
    requested = reference_q.copy()
    requested[0] += roll
    full_target = orientation(requested) @ bend_orientation(reference_q).T @ target
    full_error = Rotation.from_matrix(orientation(q).T @ full_target).as_rotvec()
    return q.tolist(), float(np.linalg.norm(full_error))

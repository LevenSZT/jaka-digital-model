from types import SimpleNamespace

import numpy as np

from scripts.check_left_ring_task import POSITION_TOLERANCE, RingTask, WAYPOINT_SECONDS


class CurvedGrip(RingTask):
    """Exact endpoint IK with a curved Cartesian path under joint interpolation."""

    def __init__(self, collision=False):
        self.scan = SimpleNamespace(path_step=np.deg2rad(1))
        self.collision = collision
        self.solve_calls = 0

    def solve(self, seed, position, rotation, opening):
        self.solve_calls += 1
        x = position[0]
        return np.array([x, (20*x)**2])

    def pose(self, q, opening):
        return np.array([q[0], q[1] - (20*q[0])**2, 0.]), np.eye(3), {}

    def check(self, q, opening, ring_center, allow_jaws):
        self.checked_pose = self.pose(q, opening)
        return 0., [], ["fixture_collision"] if self.collision else []


def travel(task):
    return task.travel(np.zeros(2), np.array([.004, 0., 0.]), np.eye(3), 1., np.zeros(3), np.zeros(3))


def test_interior_error_refines_exact_endpoints_without_extending_stage_time():
    _, points, _, failures, _, _, stats = travel(CurvedGrip())
    assert not failures
    assert len(points) == 3
    assert 0 < stats["max_path_position_m"] <= POSITION_TOLERANCE
    assert (len(points)-1)*stats["waypoint_seconds"] == WAYPOINT_SECONDS


def test_refinement_does_not_discard_collision_failures():
    task = CurvedGrip(collision=True)
    result = travel(task)
    assert "fixture_collision" in result[3]
    assert task.solve_calls == 1

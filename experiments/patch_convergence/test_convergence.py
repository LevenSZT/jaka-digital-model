import numpy as np
import pytest

from convergence import (Trial, matrix, check_path, resample, difference,
                         compare, mesh_checks, SIZES, STEPS, counts)


def test_two_crossed_matrices_share_one_trial():
    grid = list(matrix())
    assert len(grid) == len(set(t.name for t in grid)) == 19
    assert len([t for t in grid if t.mu == .85 and t.shift == 1.1 and not t.depth]) == 9
    assert len([t for t in grid if t.n == 9 and t.us == 100 and not t.depth]) == 9
    assert all(t.name.endswith('_z+8_move+4_+4') for t in grid)


@pytest.mark.parametrize('n', SIZES)
def test_material_mesh(n):
    meta = mesh_checks(Trial(n, 25))
    assert meta['mass_g'] == pytest.approx(.144)
    assert meta['triangles'] == 2*(n-1)**2
    assert meta['spacing_mm']*(n-1) == pytest.approx(18)


def flat(n):
    u, v = np.meshgrid(*([np.linspace(0, 1, n)]*2), indexing='ij')
    return np.stack((u, v, 2*u-3*v), axis=-1)


@pytest.mark.parametrize('n', SIZES)
def test_material_interpolation(n):
    np.testing.assert_allclose(resample(flat(n), n), flat(21), atol=1e-12)
    np.testing.assert_array_equal(resample(flat(n), n, n), flat(n))


def test_resample_triangle_diagonal_not_bilinear():
    v = np.zeros((2, 2, 3))
    v[1, 1, 2] = 4
    s = resample(v, 2, 5)
    assert s[2, 2, 2] == 2
    assert s[1, 3, 2] == s[3, 1, 2] == 1


def fake(t, x=1., passed=True):
    return (dict(id=t.name, error_mm=abs(x), qualified=passed, uninterrupted=True),
            np.array([[0, 0, 0], [x, 0, 0]]), np.stack([flat(3)]*4))


def test_equal_radius_opposite_endpoint_is_not_convergence():
    a, b = fake(Trial(9, 50)), fake(Trial(9, 25), -1., False)
    result = difference('step', a, b)
    assert result['endpoint_xy_mm'] == 2 and result['error_delta_mm'] == 0
    assert result['outcome_changed'] and not result['hold_changed']
    assert result['peak_time_ms'] == 10


def test_pair_set_excludes_perturbations():
    pairs = list(compare({t: fake(t) for t in matrix()}))
    assert len(pairs) == 12
    assert sum(x['axis'] == 'step' for x in pairs) == 6
    assert all(x['end_rms_mm'] == 0 for x in pairs)
    assert len({(x['source'], x['destination']) for x in pairs}) == 12


@pytest.mark.parametrize('index', range(4))
def test_path_guard(index):
    a = [np.arange(4) for _ in range(4)]
    b = [v.copy() for v in a]
    check_path(a, b)
    b[index][1] += 1
    with pytest.raises(ValueError, match='Changed joint'):
        check_path(a, b)


def test_physics_failure_cannot_pass_on_small_distance():
    from report import decision
    result = dict(checks={'released': False}, passed=False, final_offset_mm=.1)
    assert decision(result, {'passed': True}) == 'released'
    assert counts([])['total'] == 0


def test_offset_distinguishes_grip_from_shared_start():
    relative = [t for t in matrix() if t.depth]
    assert {t.depth for t in relative} == {-.25, .25}
    assert all('depth' in t.name and t.shift == 1.1 and t.mu == .85 for t in relative)


def test_spread_uses_common_frame_time():
    from convergence import spread
    data = {t: fake(t, float(t.n)) for t in matrix()}
    rows = list(spread([dict(phase='final', relative_ms=100)], data))
    assert len(rows) == 6
    assert rows[0]['relative_ms'] == 95 and rows[0]['max_xy_mm'] == 0
    assert rows[1]['relative_ms'] == 100 and rows[1]['max_xy_mm'] == 4


def test_centered_rms_ignores_translation():
    a = fake(Trial(9, 100))
    b = fake(Trial(11, 100))
    b[2][:] += [3, 4, 0]
    result = difference('mesh', a, b)
    assert result['end_rms_mm'] == 5
    assert result['end_centered_mm'] == 0


@pytest.mark.parametrize('points, radius', [
    ([(3, 2)], 0.), ([(3, 2), (3, 2)], 0.),
    ([(0, 0), (2, 0), (6, 0)], 3.),
    ([(0, 0), (2, 0), (1, np.sqrt(3))], 2/np.sqrt(3)),
    ([(0, 0), (8, 0), (1, 1)], 4.),
])
def test_minimum_disk(points, radius):
    from convergence import envelope
    result = envelope([dict(x_mm=x, y_mm=y, id=i) for i, (x, y) in enumerate(points)])
    assert result['radius_mm'] == pytest.approx(radius)
    assert np.all(np.linalg.norm(np.asarray(points)-result['center_xy_mm'], axis=1) <= radius+1e-9)

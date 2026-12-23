import numpy as np
import pytest

from adaptive import action, smooth, CASES, folder, FIXED, trajectory, p
from verify_adaptive import laws, group, verify_prefix, ARCHIVE


def measured(us=100):
    a = np.zeros((40000//us, 14))
    a[:, 0] = 2
    a[:, 3:5] = [23., -22.9]
    a[:, 13] = 3.
    return a


@pytest.mark.parametrize('us', [100, 50, 25])
def test_same_observation_in_physical_time(us):
    a = measured(us)
    a[:-10000//us, 3:5] += 99.
    assert action(a, us)[0] == pytest.approx(-2.7)
    assert action(a, us, 'constant')[0] == -3.
    a[-1, 0] = 1
    for law in ('feedback', 'constant'):
        value, stats = action(a, us, law)
        assert value == 0 and not stats['dual']


@pytest.mark.parametrize('column,value', [(3, 20.), (4, -21.), (4, -24.), (13, 4.)])
def test_no_extrapolation(column, value):
    a = measured()
    a[:, column] = value
    assert action(a, 100)[0] == 0


def test_limits_and_ramp():
    a = measured()
    a[:, 3] = 100
    assert action(a, 100)[0] == -3.5
    x = [smooth(t, 0, 1) for t in np.linspace(-.2, 1.2, 201)]
    assert x[0] == 0 and x[-1] == 1 and np.min(np.diff(x)) >= 0
    a[:, 13] = (3.05+3.30)/2
    assert action(a, 100)[0] == pytest.approx(-1.75)


def test_invalid_observations():
    a = measured()
    for bad in (a[:-1], a[:, :-1], a*np.nan, -a):
        with pytest.raises(ValueError):
            action(bad, 100)


def test_frozen_design():
    names = [folder(spec, law) for i, spec in enumerate(CASES) for law in laws(i)]
    assert len(names) == len(set(names)) == 37
    assert len(ARCHIVE) == 4
    assert [s[-1] for s in CASES if group(s) == 'new_start'] == [.9, 1.3]


@pytest.mark.parametrize('j', range(4))
def test_prefix(j):
    a = [np.zeros((30, 2)) for _ in range(4)]
    b = [s.copy() for s in a]
    b[0][20:] = 1
    verify_prefix(a, b, 20, 5)
    b[j][0] = 1
    with pytest.raises(ValueError, match='pre-decision'):
        verify_prefix(a, b, 20, 5)


def test_lower_changes_only_unexecuted_positions():
    args = ('C7', 1.1, .418, 180, FIXED, 8, (4, 4))
    a, b = trajectory(*args), trajectory(*args, lower_x=-3.)
    cut = a[2].index('lower')
    for j in (0, 1):
        np.testing.assert_array_equal(a[j][:cut+1], b[j][:cut+1])
        assert not np.array_equal(a[j][cut+1:], b[j][cut+1:])
    for j in (2, 3, 4):
        np.testing.assert_array_equal(a[j], b[j])
    np.testing.assert_array_equal(a[0][-1], b[0][-1])


def test_plan_cannot_be_scheduled_at_wrong_checkpoint():
    dummy = (None, None, ['lower', 'release'], None, None)
    for args in [dict(branch='lower', release_plan=lambda h: None),
                 dict(branch='release', lower_plan=lambda h: None)]:
        with pytest.raises(ValueError, match='checkpoint'):
            p.study.trial('C7', 'old', .0001, .8, .418, {}, trajectory=dummy, **args)


@pytest.mark.parametrize('us', [25, 50, 100])
def test_vector_is_bounded_and_guarded(us):
    a = measured(us)
    xy, state = action(a, us, 'vector')
    assert xy == pytest.approx((-2.7, -2.55))
    assert state['applied']
    a[-1, 0] = 0
    xy, state = action(a, us, 'vector')
    assert xy == (0., 0.) and not state['applied']


def test_vector_motion_has_identical_prefix():
    args = ('C7', 1.1, .418, 180, FIXED, 8, (4, 4))
    a = trajectory(*args)
    b = trajectory(*args, lower_x=-3., lower_y=-2.55)
    end = a[2].index('lower')+1
    np.testing.assert_array_equal(a[0][:end], b[0][:end])
    np.testing.assert_array_equal(a[1][:end], b[1][:end])
    np.testing.assert_array_equal(a[3], b[3])
    np.testing.assert_array_equal(a[0][-1], b[0][-1])


def test_delayed_observation_no_future_samples():
    from verify_adaptive import delay_probe
    samples = np.vstack([measured(), measured()])
    clean = list(delay_probe(0, samples, 700))
    samples[600:, 13] = 5
    perturbed = list(delay_probe(0, samples, 700))
    assert clean[0]['x_mm'] != perturbed[0]['x_mm']
    assert all(a['x_mm'] == b['x_mm'] for a,b in zip(clean, perturbed) if a['lag_ms'] >= 10)
    assert len(perturbed) == 6

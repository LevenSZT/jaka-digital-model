import numpy as np
import pytest

from pico_teleop.sim.loaded_motion import ARMS, WRIST, interval_motion, retime_loaded


def test_signed_velocity_and_hold():
    samples = np.zeros((4, 17))
    samples[:, 3] = [0., -.12, -.12, .12]
    v, a = interval_motion([0, .06, .30, .42], samples)
    np.testing.assert_allclose(v[:, 3], [-2, 0, 2])
    np.testing.assert_allclose(a[:, 3], [2/.15, 2/.18])
    assert set(ARMS) == set(range(6)) | set(range(11, 17))
    assert set(WRIST) == set(range(6, 11))


def test_reject_invalid_timing_or_wrap():
    q = np.zeros((3, 17))
    with pytest.raises(ValueError):
        interval_motion([0, .06, .06], q)
    q[1:, 0] = 2*np.pi
    with pytest.raises(ValueError):
        interval_motion([0, .06, .12], q)
    with pytest.raises(ValueError):
        retime_loaded('lift', q, .07)


@pytest.mark.parametrize('stage', ['lift', 'transfer'])
@pytest.mark.parametrize('dt', [.06, .12])
def test_no_overshoot_at_wrist_limit(stage, dt):
    q = np.zeros((6, 17))
    q[:, 9] = [.45, .49, .5, .5, .499, .47]
    q[:, 3] = np.arange(len(q)) * .02
    cmd, fn = retime_loaded(stage, q, dt)
    np.testing.assert_array_equal(cmd[[0, -1]], q[[0, -1]])
    length = (len(cmd)-1)*.03
    samples = fn(np.linspace(0, length, 2001))
    assert samples[:, 9].max() <= .5 and samples[:, 9].min() >= .45
    for n in (1, 2):
        np.testing.assert_allclose(fn(0, nu=n), 0, atol=1e-9)
        if stage == 'lift':
            np.testing.assert_allclose(fn(length, nu=n), 0, atol=1e-9)
    assert all(np.any((cmd == x).all(axis=1)) for x in q)


def test_command_timeline(tmp_path):
    from scripts.inspect_loaded_motion import timeline

    q = np.zeros((3, 17))
    q[1, 3] = .015
    doc = {"cycles": [{"paths": [["lift", q.tolist(), .03, .24]]}]}
    trace = np.arange(1, 101)[:, None] / 1000
    phases = [[0, "start", 39], [0, "lift", 69], [0, "lift", 99]]
    np.savez(tmp_path/"motion.npz", phases=phases, trace=trace)
    t, v, a, _, _ = timeline(tmp_path, doc)
    np.testing.assert_allclose(t, [0., .04, .07, .10])
    np.testing.assert_allclose(np.deg2rad(a[-1, 3]), -1/.03)
    phases[-1][-1] = 69
    np.savez(tmp_path/"motion.npz", phases=phases, trace=trace)
    with pytest.raises(ValueError):
        timeline(tmp_path, doc)


def test_transfer_onset_parameter():
    q = np.tile(np.linspace(.1, .3, 5)[:, None], (1, 17))
    _, reference = retime_loaded("transfer", q, .12, onset=.65)
    np.testing.assert_allclose(reference(.24, nu=1), .65*.05/.12)
    with pytest.raises(ValueError):
        retime_loaded("transfer", q, .12, onset=2.)


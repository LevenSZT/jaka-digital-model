"""Test the actual station callback paths without substituting a physical result."""
from types import SimpleNamespace
import numpy as np
import pytest

from standby import OFFSET, PRESETS, standby
from pairs import response, condition
import live


def model():
    base = (np.zeros((8,17)), np.zeros((8,4,4)), ['lower']*7, np.zeros(8), np.eye(4))
    return SimpleNamespace(base=base, cut=1, prepare=lambda *args: None)


def queued(m):
    plan = tuple(a.copy() for a in m.base)
    plan[0][6:,0] = .001
    return OFFSET, plan


@pytest.mark.parametrize('array,idx', [(0,(5,0)),(1,(5,1,1)),(0,(7,11)),(3,7),(4,(0,0))])
def test_reject_past_jaws_frame_or_parked_arm(array, idx):
    m = model()
    backup = queued(m)
    live.check_standby(m, backup)
    backup[1][array][idx] += .1
    with pytest.raises(AssertionError):
        live.check_standby(m, backup)


def test_calibrated_backup():
    m = live.ProjectedPlan(1.1)
    command, plan = live.check_standby(m, standby(1.1))
    assert command == (-3., -2.)
    assert np.any(plan[0][485,:11] != m.base[0][485,:11])
    assert np.isfinite(plan[0]).all()


@pytest.mark.parametrize('key,elapsed,proposed,expected', [
    ('center_P',5000,(0.,0.),(0.,0.)),
    ('center_P',5000,(-1.,-1.),(-1.,-1.)),
    ('center_P',5001,(-1.,-1.),OFFSET),
    ('overrun_P',1,(-1.,-1.),OFFSET),
    ('loss_P',0,None,OFFSET),
    ('late_P',0,None,OFFSET),
    ('reorder_P',0,None,OFFSET),
])
def test_dispatch(tmp_path, monkeypatch, key, elapsed, proposed, expected):
    m = model()
    backup = queued(m)
    clock = iter([0, 0, elapsed*1000])
    monkeypatch.setattr(live, 'validate', lambda *args: tmp_path)
    monkeypatch.setattr(live, 'arrays', lambda *args: (None, m.base[0]))
    monkeypatch.setattr(live, 'read', lambda *args: {'phase_start':{'lower':24000}})
    monkeypatch.setattr(live, 'ProjectedPlan', lambda shift: m)
    monkeypatch.setattr(live, 'perf_counter_ns', lambda: next(clock))
    monkeypatch.setattr(live, 'planner', lambda *args: m.base)

    def observe(*args):
        assert proposed is not None
        return proposed, {}
    monkeypatch.setattr(live, 'feedback', observe)

    class CallbackChecked(Exception):
        pass

    def intercept(*args, **kw):
        assert kw['lower_wait_ms'] == (20 if proposed is None else 10)
        xy, _ = kw['lower_controller'](None)
        assert xy == expected
        plan = kw['lower_solver'](xy, kw['lower_wait_ms'])
        assert plan is (backup[1] if expected == OFFSET else m.base)
        raise CallbackChecked

    monkeypatch.setattr(live, 'simulate', intercept)
    with pytest.raises(CallbackChecked):
        live.run(tmp_path, tmp_path, PRESETS[key], {}, standby=backup)


def test_sensor_requires_full_history():
    with pytest.raises(ValueError):
        response(np.zeros((399,14)),condition('A'))

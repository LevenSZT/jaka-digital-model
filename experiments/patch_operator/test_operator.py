from types import SimpleNamespace

import numpy as np
import pytest

from selector32 import features, predict, observe, PRESETS, packets
from operator32 import operate
from archive32 import playback, recent


def test_windows_and_invalid_contact():
    a = np.zeros((400,14))
    a[:,0] = 2
    a[-100:, [3,4,11,12,13]] = (.01, -.02, .03, .01, .05)
    np.testing.assert_allclose(features(a), [.05, 5., .02, 1., -2.])
    a[200,0] = 1
    with pytest.raises(ValueError):
        features(a)


def test_prediction_and_reject_missing_or_late():
    x = np.zeros(5)
    samples = [dict(group=str(i), x=x, loss=dict(base=1, strong=2, fixed=3)) for i in range(3)]
    assert predict(x,samples)[0] == 'base'
    stream = packets(PRESETS['loss_P'])
    for arrival in (None,15001):
        stream[7]['arrival'] = arrival
        with pytest.raises(ValueError, match='unique'):
            observe(None, stream, 3201, samples)


def test_guidance_cannot_skip_and_partial_grip_changes_physics(tmp_path):
    bank = SimpleNamespace()
    data = operate(bank, dict(action='start',key='C7-BA01'))
    lab = bank.labs[data['token']]
    def step(name, **kw):
        return operate(bank, dict(action=name, token=data['token'], revision=data['revision'], **kw), tmp_path)
    while lab.timeline[lab.index][1] != 'close':
        data = step('advance')
    before = lab.ms
    for bad in [dict(action='advance'),dict(action='release'),
                *(dict(action='clamp',percent=p) for p in (False,-1,101,0.2))]:
        with pytest.raises(ValueError):
            step(bad.pop('action'), **bad)
    assert not lab.inputs and lab.ms == before
    data = step('clamp',percent=0)
    assert lab.ctrl == 0
    with pytest.raises(LookupError):
        operate(bank, dict(token=data['token'],revision=data['revision']-1,action='advance'))
    while not data['done']:
        phase = lab.timeline[lab.index][1]
        data = step({'open':'release','close':'clamp'}.get(phase,'advance'),percent=100)
    result = data['assessment']
    assert not result['passed'] and not result['checks']['grasp'] and not result['checks']['reference']
    assert result['checks']['clock'] and len(result['inputs']) == 4
    record = playback(tmp_path,result['recording'])
    assert record['assessment']['trace'] == result['trace']
    assert record['frames'][-1]['ms'] == lab.ms
    assert len(recent(tmp_path)['records']) == 1
    with pytest.raises(ValueError):
        playback(tmp_path,'../outside')
    print('guided negative control',result)
    with pytest.raises(LookupError):
        step('advance')

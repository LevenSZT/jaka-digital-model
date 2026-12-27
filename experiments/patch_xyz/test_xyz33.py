from collections import OrderedDict
from types import SimpleNamespace
import pytest

from xyz33 import vector, Rejected
from station33 import dispatch, recent, playback
from verify33 import negatives, execute


@pytest.mark.parametrize('x',[None,[],[0,0,0],[1,0,False],[50,60,70],
                              [1,float('inf'),0],[float('nan'),0,0],['1',0,0]])
def test_invalid_displacement(x):
    with pytest.raises(Rejected):
        vector(x)


def test_stale(tmp_path):
    bank=OrderedDict(a=SimpleNamespace(revision=3))
    for token,rev in [('a',2),('a',3.),('bad',3)]:
        with pytest.raises(LookupError):
            dispatch(tmp_path,bank,dict(action='close',token=token,revision=rev))


def test_reset_saves_interruption_in_fresh_directory(tmp_path):
    bank=OrderedDict()
    start=dispatch(tmp_path,bank,dict(action='start'))
    step=dispatch(tmp_path,bank,dict(action='move',delta=[1,0,0],token=start['token'],revision=0))
    dispatch(tmp_path,bank,dict(action='start',token=step['token'],revision=step['revision']))
    record,=recent(tmp_path/'xyz')['records']
    assert record['state']=='interrupted'
    replay=playback(tmp_path/'xyz',record['uid'])
    assert replay['frames'][-1]['ms']==record['ms']==step['frames'][-1]['ms']
    assert not (tmp_path/'scores').exists()


def test_uncommitted_trials():
    rejected=negatives()
    assert len(rejected)==5
    assert 'platform' in rejected[-1]['reason']
    assert '双瓣' in rejected[-2]['reason']


def test_transfer():
    trial=execute('reference')
    assert trial['result']['passed'] and trial['result']['hold']>=.95
    for step in trial['steps']:
        a=step['audit']
        assert a['min_ratio']>=.01 and a['gap_mm']>=2 and a['arm_speed_ratio']<=1
        assert a['min_margin_deg']>=0 and a['max_rcm_mm']<=3 and a['min_rod_mm']>0
        assert a['fit_mm']<=.15 and a['angle_deg']<=1

"""Fail closed on changed packets, invalid deadlines or noncausal monitor data."""
import numpy as np
import pytest
from station_cases import PRESETS
from live import dispatch, outcome, Monitor
from packets import window
from station import write_progress, locate
import station


@pytest.mark.parametrize('group,tick,reason',[
    ('early',5000,''),('center',10000,''),('late',20000,'no_slot'),
    ('reorder',20000,'no_slot'),('loss',None,'missing_by_deadline')])
def test_arrivals(group,tick,reason):
    stream,e=dispatch(PRESETS[group+'_P'])
    assert e['apply'] is None and e['poll']==tick and e['fallback']==reason
    if tick is not None:
        assert e['arrival']<=tick and e['seq']==8
    if group=='reorder':
        assert stream[9]['arrival']<stream[8]['arrival']


@pytest.mark.parametrize('poll,elapsed,expected',[
    (10000,5000,(15000,'')),(10000,5001,(None,'over_budget')),
    (15000,4999,(20000,'')),(20000,0,(None,'no_slot'))])
def test_timing(poll,elapsed,expected):
    assert outcome(poll,elapsed)==expected


def test_future_samples_excluded():
    a=np.zeros((500,14))
    _,e=dispatch(PRESETS['center_P'])
    expected=window(a,400,100,e)
    a[400:]=13
    np.testing.assert_array_equal(window(a,400,100,e),expected)
    with pytest.raises(ValueError):
        outcome(10001,0)


def test_late_motion_revokes_and_recovers():
    m=Monitor()
    a=np.zeros((50,14))
    a[:,7]=1
    m.update(516,'lower',a)
    assert not m.trace
    for tick in range(517,537):
        m.update(tick,'release' if tick<534 else 'withdraw',a)
    assert m.rest.ready
    b=a.copy()
    b[0,5]=.2
    m.update(537,'withdraw',b)
    assert not m.rest.ready and m.rest.revocations==1
    for tick in range(538,558):
        m.update(tick,'withdraw',a)
    assert m.rest.ready
    with pytest.raises(ValueError):
        m.update(560,'withdraw',a)


def test_windows_poll_retry(tmp_path,monkeypatch):
    original=station.dump
    seen=[]
    def contended(path,value):
        seen.append(path)
        if len(seen)<3:
            raise PermissionError()
        original(path,value)
    monkeypatch.setattr(station,'dump',contended)
    path=tmp_path/'progress.json'
    assert write_progress(path,{'tick':75})
    assert len(seen)==3 and station.read(path)=={'tick':75}
    monkeypatch.setattr(station,'dump',lambda *args:(_ for _ in ()).throw(PermissionError()))
    assert not write_progress(path,{'tick':80})
    assert station.read(path)=={'tick':75}


def test_wrong_job(tmp_path):
    with pytest.raises(ValueError):
        locate(tmp_path,'center_P','../records')

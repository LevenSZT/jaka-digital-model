import pytest
import numpy as np
from packets import packets, schedule, noisy, window


def stream(kind='normal',offset=0):
    return packets(dict(seed=2401,fault=kind,lag=10),offset)


@pytest.mark.parametrize('offset',[-2000,0,2000])
def test_time_and_stamp(offset):
    s=stream(offset=offset)
    assert schedule(s,'A',offset=offset)['seq']==6
    assert schedule(s,'B',offset=offset)['apply']==10000
    if offset:
        assert schedule(s,'B')['fallback']=='invalid_stamp_or_age'


@pytest.mark.parametrize('cost,expected',[(0,10000),(1,15000),(5000,15000),(5001,20000),
                                           (10000,20000),(10001,None),(21000,None)])
def test_deadline(cost,expected):
    r=schedule(stream(),'B',cost)
    assert r['apply']==expected
    assert bool(r['fallback'])==(expected is None)


def test_loss_and_reorder():
    s=stream()
    s[8]['arrival']=None
    for bad in (s,stream('loss')):
        assert schedule(bad,'B')['fallback']=='missing_by_deadline'
    s=stream('reorder')
    assert schedule(s,'B')['apply']==20000
    assert schedule(s+[s[8].copy()],'B')==schedule(s,'B')
    assert schedule(s,'A')['seq']==6
    assert schedule(s,'D')['apply']==10000
    s[8]['arrival']=20001
    assert schedule(s,'B')['apply'] is None


def test_causal_noise():
    a=np.ones((1200,14))
    old,new=(schedule(stream(),m) for m in 'AB')
    def recover(e):
        return noisy(window(a,800,100,e),100,e,2401)
    x,y=recover(old),recover(new)
    np.testing.assert_array_equal(x[100:],y[:-100])
    a[700:]=np.nan
    np.testing.assert_array_equal(recover(old),x)
    with pytest.raises(ValueError):
        recover(new)
    with pytest.raises(ValueError):
        window(a,10,100,old)
    s=stream()
    s[8]['stamp']=-8888
    assert schedule(s,'A')==old
    assert schedule(s,'B')['fallback']
    with pytest.raises(ValueError):
        window(a,800,100,dict(old,arrival=1))

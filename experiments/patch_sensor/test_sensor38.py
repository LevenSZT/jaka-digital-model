from collections import OrderedDict
from copy import deepcopy

import numpy as np
import pytest

from sensor38 import Sensor, Rejected, Missing, guard, packets, estimate
from run38 import run
from review38 import audit
from station38 import Transport
from station33 import dispatch
from xyz33 import validate_trace


def pkt(capture,arrival,x=1.):
    return dict(capture=capture,arrival=arrival,contacts=2,
                xyz=[x,2.,-325.],heading=4.,yaw=3.)


def test_arrival_order_freshness_and_outliers():
    data=[pkt(95,99,20.),pkt(90,99),pkt(85,99),pkt(80,100,-15.)]
    out=estimate(data,100,3)
    assert out['xy']==[1.,2.] and out['age_ms']==5
    assert estimate(data,100,1)['xy']==[20.,2.]
    for extra in (pkt(100,101),pkt(101,101),pkt(101,99),pkt(-1,0)):
        assert estimate([extra,*reversed(data)],100,3)==out
    with pytest.raises(Missing):
        estimate([data[1]]*3,100,3)
    assert estimate([pkt(0,30)],100,1)['age_ms']==100
    with pytest.raises(Missing):
        estimate([pkt(0,30)],101,1)
    with pytest.raises(Rejected):
        estimate([pkt(90,98,np.nan)],100,1)


def test_sensor_randomness_is_per_capture():
    raw=[(ms,np.zeros((2,6))) for ms in range(0,105,5)]
    a=packets(raw,7,1,100,'mixed')
    b=packets(raw[:17],7,1,100,'mixed')
    assert b and b==[p for p in a if p['capture']<=80]
    assert all(8<=p['arrival']-p['capture']<=32 and p['arrival']<=100 for p in a)
    assert not packets(raw,7,1,100,'mixed',(0,101))
    assert packets(raw,8,1,100,'mixed')!=a


def test_contact_and_slip_guards():
    count=0
    for _ in range(4):
        count=guard(1,0.,count)
    assert guard(2,3.,count)==0
    with pytest.raises(Rejected,match='接触'):
        guard(1,0.,count)
    for value in (3.001,np.nan):
        with pytest.raises(Rejected,match='位移'):
            guard(2,value,0)


@pytest.mark.parametrize('angle,time,reason',[
    (-.001,1.,'下限'),(25.001,1.,'上限'),(1.,1.0001,'时钟'),(np.nan,1.,'无效')])
def test_distinct_trace_failures(angle,time,reason):
    trace=np.zeros((2,11))
    trace[0,8]=np.deg2rad(angle)
    with pytest.raises(Rejected,match=reason):
        validate_trace(trace,time,1000)


def test_reset_and_long_outage(tmp_path):
    bank=OrderedDict()
    msg=dict(action='start',task='sensor',seed=2,profile='outage')
    data=dispatch(tmp_path,bank,msg,Transport())
    c=bank[data['token']]
    assert c.scene['sensor38']
    for _ in range(2):
        c.advance()
    q=c.q.copy()
    t=c.ms
    for count in range(1,7):
        c.advance()
        assert c.ms==t+20*count and c.closed
        np.testing.assert_array_equal(q,c.q)
    prev=(c.ms,c.revision,len(c.inputs))
    reply=dispatch(tmp_path,bank,dict(action='advance',revision=c.revision,token=data['token']))
    assert '120 ms' in reply['rejected'] and prev==(c.ms,c.revision,len(c.inputs))
    assert not c.done and not c.result and c.lab.d.time==pytest.approx(c.ms*.001)


def test_recovery_and_decision_replay():
    trial=run(2,'burst')
    wait,ages=audit(trial)
    assert trial['passed'] and wait==80 and max(ages)<=100
    assert trial['result']['hold']==[1.,1.]
    assert len(trial['result']['checks'])==16
    bad=deepcopy(trial)
    bad['events'][0]['observation']['samples'][0]['arrival']+=500
    with pytest.raises((ValueError,Missing)):
        audit(bad)


def test_invalid_profile():
    with pytest.raises(ValueError):
        Sensor('unknown')

from collections import OrderedDict
from copy import deepcopy
import numpy as np
import pytest
from servo37 import Servo, Rejected, correction, condition, world
from review37 import replay
from station37 import Trials
from station33 import dispatch
from scripts.dual_lab import Lab


def sample():
    return dict(ms=100,lane=1,tip=[0.,0.,35.],pick=[0.,0.,0.],target=[0.,0.],
                xy=[.5,0.],home=[0.,0.],heading=0.,yaw=7.,height=35.,
                contacts=2,command=0.)


@pytest.mark.parametrize('seed',[-1,True,1.2,2**32,'2'])
def test_seed_rejected(seed):
    with pytest.raises(ValueError):
        condition(seed)


def test_pose_and_clock():
    case=condition(37)
    assert case==condition(37) and case!=condition(38)
    l=Lab('C7-arc07')
    m=l.m
    alt=world(l,case)
    assert m is not alt.m and not alt.m.neq and alt.d.time==0
    assert np.allclose(m.geom_friction[:,0],.85)
    assert np.allclose(alt.m.geom_friction[:,0],case['mu'])
    np.testing.assert_array_equal(m.geom_pos,alt.m.geom_pos)
    for i,rid in enumerate(alt.rings):
        pos=alt.preview.xipos[rid]
        center=m.body_pos[rid]+m.body_ipos[rid]
        np.testing.assert_allclose((pos-center)[:2]*1000,case['offsets'][i][:2],atol=1e-8)


def test_feedback_guards_and_clipping():
    s=sample()
    for ms in (99,101):
        with pytest.raises(Rejected):
            correction('up',s,ms)
    for update in (dict(contacts=1),dict(height=24),dict(yaw=np.nan),dict(xy=[8.,0.])):
        with pytest.raises(Rejected):
            correction('drop',dict(s,**update),100)
    assert correction('turn',s,100)==-3
    assert correction('turn',dict(s,yaw=10.,command=-7.),100)==-1
    assert correction('align',dict(s,yaw=4.2),100)==0.
    assert correction('drop',s,100)==[-2.35,1.2]
    np.testing.assert_allclose(np.linalg.norm(correction('drop',dict(s,xy=[3,0]),100)),3.)
    assert correction('pick',s,100)==[.5,0.]


def test_strategy_session_and_rollback(tmp_path,monkeypatch):
    bank=OrderedDict()
    msg=dict(action='start',task='servo',seed=2,policy='servo')
    first=dispatch(tmp_path,bank,msg,Trials())
    c=bank[first['token']]
    cmd=dict(token=first['token'],revision=0)
    assert 'rejected' in dispatch(tmp_path,bank,dict(cmd,action='close'))
    old=c.lab
    with monkeypatch.context() as mp:
        mp.setattr(Servo,'observe',lambda self:dict(sample(),ms=0))
        response=dispatch(tmp_path,bank,dict(cmd,action='advance'))
        assert 'rejected' in response and c.lab is old and not c.events and c.index==1
    r=dispatch(tmp_path,bank,dict(cmd,action='advance'))
    assert r['revision']==1 and r['entry']['feedback'][0]['stage']=='pick'
    with pytest.raises(LookupError):
        dispatch(tmp_path,bank,dict(cmd,action='advance'))
    trial=dict(start=c.start.tolist(),start_ms=c.start_ms,inputs=c.inputs,events=c.events,
               policy='servo',passed=False)
    replay(trial,{})
    tampered=deepcopy(trial)
    tampered['events'][0]['output'][0]+=.1
    with pytest.raises(ValueError):
        replay(tampered,{})
    c.advance()
    assert c.closed and c.lab.contacts[1]==2
    old=c.lab
    with monkeypatch.context() as mp:
        observe=Servo.observe
        mp.setattr(Servo,'observe',lambda self:dict(observe(self),contacts=1))
        with pytest.raises(Rejected,match='双瓣'):
            c.advance()
        assert c.lab is old and c.revision==2 and len(c.events)==2

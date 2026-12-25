"""Regression tests for fixed commands and the C7 frozen-Jacobian path."""
import numpy as np
import pytest
from fixed import GROUPS, STEPS
from projected import ProjectedPlan, LocalPlan
from audit_fixed import rest_metrics, gap
from speed import residual_max


@pytest.fixture(scope='module')
def model(tmp_path_factory):
    m=ProjectedPlan(1.1)
    m.prepare(tmp_path_factory.mktemp('models'),20,True)
    return m


@pytest.mark.parametrize('cmd',[(-3.0,-2.57),(-.12,-.08),(-3.5,-2.8),(-1.818,-.213)])
def test_projection(model,cmd):
    raw=LocalPlan.solve(model,cmd,20)
    plan=model.solve(cmd,20)
    lo=model.cut+5
    hi=model.stop+1
    assert (lo,hi)==(485,517)
    for k in (0,1):
        np.testing.assert_array_equal(plan[k][:lo],raw[k][:lo])
        np.testing.assert_array_equal(plan[k][hi:],raw[k][hi:])
    for k in (2,3,4):
        np.testing.assert_array_equal(plan[k],raw[k])
    np.testing.assert_array_equal(plan[0][:,11:],raw[0][:,11:])
    assert not np.shares_memory(plan[0],model.base[0])
    assert residual_max(model,plan,cmd,20)<residual_max(model,raw,cmd,20)
    p,R,axis=model.chain.pose(plan[0][lo:hi,:11])
    w=plan[4]@plan[1][lo:hi]
    np.testing.assert_allclose(w[:,:3,:3],R,atol=1e-12,rtol=0)
    np.testing.assert_allclose(w[:,:3,3]+R@model.chain.grip,p,atol=1e-12,rtol=0)
    assert abs(axis).max()<1e-9


def test_reject_bad_gain(model,monkeypatch):
    monkeypatch.setattr(model,'gain',np.full_like(model.gain,np.nan))
    with pytest.raises(ValueError,match='Invalid projected'):
        model.solve((-2.,-1.),20)
    assert model.solve((0.,0.),20) is model.base


def test_grid():
    assert STEPS==(100,50,25)
    assert GROUPS['common9'][0]==GROUPS['common11'][0]
    assert GROUPS['common9'][1]!=GROUPS['common11'][1]
    assert gap(dict(x_mm=1.,y_mm=2.),dict(x_mm=4.,y_mm=6.))==5.


@pytest.mark.parametrize('us',STEPS)
def test_rest_gate(us):
    a=np.zeros((100000//us,14))
    a[:,7]=1
    a[-50000//us-1,5]=10
    assert rest_metrics(a,us)['rest50']
    a[-1,5]=.2
    assert not rest_metrics(a,us)['rest50']
    a[-1,5]=.199
    assert rest_metrics(a,us)['rest50']
    a[-1,7]=0
    assert not rest_metrics(a,us)['rest50']
    with pytest.raises(ValueError):
        rest_metrics(a[1:],us)
    a[0,3]=np.nan
    with pytest.raises(ValueError):
        rest_metrics(a,us)


@pytest.mark.parametrize('seed',[2701,2702])
def test_budget(seed):
    from holdout import case
    c,e=case(seed)
    assert c['seed']==seed and e['compute_us']==5000
    assert e['apply']==e['decision']+5000==15000
    with pytest.raises(ValueError):
        case(2401)


def test_rest_diagnostic_is_causal():
    from rest_trace import timeline
    a=np.zeros((3000,14))
    a[:,7]=1
    b=a.copy()
    b[2001:,5]=.5
    first=timeline(a,100,0,2000)
    second=timeline(b,100,0,2000)
    assert [r for r in first if r['relative_ms']<=0]==[r for r in second if r['relative_ms']<=0]
    assert first[-1]['ready100'] and not second[-1]['ready100']
    with pytest.raises(ValueError):
        timeline(b,100,0,2001)


def test_holdout_layout_and_digest(tmp_path):
    from audit_fixed import held_path
    from fixed import digest, dump
    root=tmp_path/'holdout'/'2701'/'projected'
    folder=root/'trial'
    folder.mkdir(parents=True)
    data=folder/'physics.npz'
    data.write_bytes(b'abc')
    dump(root/'index.json',dict(id='projected',seed=2701,folder='trial',physics_sha=digest(data)))
    assert held_path(tmp_path,2701,'projected')[1]==folder
    data.write_bytes(b'abd')
    with pytest.raises(ValueError,match='held-out'):
        held_path(tmp_path,2701,'projected')

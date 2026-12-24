"""Run with pytest. No HTTP service, data archive, or hardware required."""
import numpy as np
import pytest
from protocol import matrix, specs
from run_timing import determine, feedback, preflight, run
from source_motion import reference
from lab24 import renderer, PRESETS
from packets import schedule, packets, window


def test_frozen_scope():
    cases=matrix()
    assert len(cases)==55
    assert len([c for c in cases.values() if c['family']=='fault'])==24
    assert len(set(specs(c) for c in cases.values() if c['family']=='unseen'))==6
    assert set(c['mode'] for c in cases.values())==set('ABDF')
    assert all(reference(c)['mode']=='F' for c in cases.values())
    assert len(set(reference(c)['id'] for c in cases.values()))==12
    for c in cases.values():
        if c['mode']=='F':
            continue
        stream,e=determine(c)
        assert stream==packets(dict(c,mode='A'))
        if e['fallback']:
            assert e['apply'] is None
        else:
            assert e['apply']>=e['complete']>=e['decision']>=e['arrival']
            assert stream[e['seq']]['source']<=e['arrival']
    assert 'const side=r.mesh' in renderer()
    assert 'j<side*side' in renderer()
    assert all(c['n']==9 and c['us']==100 for c in PRESETS.values())


def test_ablation():
    a,d,b=[determine(matrix()['center_'+k])[1] for k in 'ADB']
    assert a['seq']==d['seq']!=b['seq']
    assert a['apply']==0 and d['apply']==b['apply']==10000


@pytest.mark.parametrize('field',[0,3,4])
def test_immutable_prefix(field):
    a=np.zeros((30,14))
    q=np.zeros((4,17))
    c=np.zeros(4)
    h=np.eye(4)
    path=[q.copy(),None,['lower']*3,c.copy(),h.copy()]
    fixed=(a,q,c,h)
    preflight(fixed,path,20,10)
    path[field][2]+=1
    with pytest.raises(ValueError,match='Changed'):
        preflight(fixed,path,20,10)


def test_plan_failure_returns_to_fixed_motion(tmp_path,monkeypatch):
    import run_timing as rt
    c=matrix()['center_B']
    a=np.ones((2000,14))
    q=np.zeros((41,17))
    fake=(a,q,np.zeros(41),np.eye(4))
    b=tmp_path/'source'
    b.mkdir()
    rt.dump(b/'result.json',dict(phase_start=dict(lower=1000)))
    (tmp_path/'protocol.json').write_text('{}')
    (b/'physics.npz').write_bytes(b'')
    monkeypatch.setattr(rt,'source',lambda *args:b)
    monkeypatch.setattr(rt,'arrays',lambda _:fake)
    def fail(*args,**kw):
        raise ValueError('illegal motion')
    monkeypatch.setattr(rt,'trajectory',fail)
    calls=[]
    def simulate(*args,**kwargs):
        calls.append(kwargs)
        return b
    monkeypatch.setattr(rt,'simulate',simulate)
    monkeypatch.setattr(rt,'check',lambda p:dict(passed=True))
    monkeypatch.setattr(rt,'inspect',lambda p:(dict(qualified=False),None))
    run(tmp_path,c,{})
    assert calls==[{}]
    record=rt.read(rt.folder(tmp_path,c)/'events.json')['event']
    assert record['fallback']=='invalid_plan_or_signal' and record['apply'] is None


def test_physical_window_isolation():
    for name in ['center_A','center_B','center_D','jitter2402_B']:
        c=matrix()[name]
        stream,e=determine(c)
        x=np.ones((2000,14))
        x[:,0]=2
        x[:,3:5]=[23.,-22.8]
        y=x.copy()
        end=1000+stream[e['seq']]['source']//100
        y[end:]=np.nan
        def command(a):
            return feedback(window(a,1000,100,e),c,e)
        old=command(x)
        assert old==command(y)
        y[end-1,0]=1
        assert command(y)[0]==(0.,0.)
        assert old[0]!=(0.,0.)

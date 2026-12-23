import numpy as np
import pytest
from policy import action,sample,ramp
from grip import p,FIXED,trajectory
from evaluate_grip import loss_metrics,sensitivity


def synthetic():
    a=np.zeros((400,14))
    a[:,0]=2
    a[:,3:5]=[23,-29]
    a[:,11:13]=.06
    a[:,13]=3.
    return a


def test_causal_window_and_reproducible_noise():
    a=synthetic()
    b=a.copy()
    b[300:]=0
    for law in ('old','blend'):
        assert action(a,100,1.1,law,10,2002)==action(b,100,1.1,law,10,2002)
        assert action(a,100,1.1,law,0,0)!=action(b,100,1.1,law,0,0)
    assert not np.array_equal(sample(a,100,10,2002),sample(a,100,10,2003))
    np.testing.assert_array_equal(a,synthetic())


@pytest.mark.parametrize('lag',[-1,21])
def test_invalid_delay(lag):
    with pytest.raises(ValueError):
        sample(synthetic(),100,lag,0)


def test_lost_grip_overrides_blend():
    a=synthetic()
    a[-1,0]=1
    cmd,s=action(a,100,1.3,'blend',0,0)
    assert cmd==(1.3,0.) and s['mode']=='lost'


def test_bounded_and_continuous():
    a=synthetic()
    assert action(a,100,1.1,'blend',0,0)[0]==FIXED
    outputs=[]
    for slip in np.linspace(3,7,81):
        a[:,13]=slip
        cmd,s=action(a,100,1.1,'blend',0,0)
        assert 0<=s['weight']<=1
        outputs.append(cmd)
    diffs=np.diff(outputs,axis=0)
    assert diffs.min()>=-1e-9 and diffs.max()<.22
    assert ramp(4,4,6)==0 and ramp(6,4,6)==1


def test_unchanged_reference_and_controls():
    path=trajectory('C7',1.1,.410,180,FIXED)
    ref=p.study.CASES['old']
    assert ref==(-2,36,2,17)
    other=trajectory('C7',1.1,.410,180,(0.,-1.))
    cut=path[2].index('release')
    for i in (0,1,3):
        np.testing.assert_array_equal(path[i][:cut+1],other[i][:cut+1])
    assert not np.array_equal(path[0][cut+1],other[0][cut+1])
    np.testing.assert_array_equal(path[0][-1],path[0][0])


def test_measurement_index():
    a=np.tile(synthetic(),(3,1))
    a[600:,0]=1
    a[900:,7:9]=1
    r={'phase_start':dict(lift=200,lower=400,release=1200),'lower_ms':80}
    metrics=loss_metrics(a,r,100)
    assert metrics['lower_loss_ms']==20.1 and metrics['first_plate_ms']==50.1
    assert not metrics['support_before_loss']
    assert not metrics['held_at_open']


def test_probe_count():
    rows=list(sensitivity(synthetic(),100,1.1))
    assert len(rows)==2*21*6
    assert all(r['command_change_mm']==0 for r in rows if r['lag_ms']==r['seed']==0)


def test_experiment_matrix():
    from experiments.patch_grip.reproduce import expected
    from experiments.patch_grip.replay import SELECTION
    scenarios=list(expected())
    assert len(scenarios)==len(set(scenarios))==48
    assert {name for name,_ in SELECTION}<=set(scenarios)

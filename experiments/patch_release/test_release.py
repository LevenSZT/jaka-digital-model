import numpy as np
import pytest
from release import sense,fb
from stability import RestMonitor,events
from experiments.patch_release.review import rank,CORE,GRID


@pytest.mark.parametrize('us',[100,50,25])
def test_stable_exact_clock_and_revoke(us):
    block=np.zeros((5000//us,14))
    block[:,7]=1
    monitor=RestMonitor(us)
    for i in range(19):
        assert not monitor.push(block,(i+1)*5)
    assert monitor.push(block,100)
    assert monitor.since==monitor.first==100
    block[0,0]=1
    assert not monitor.push(block,105)
    assert monitor.revocations==1 and monitor.since is None
    block[0,0]=0
    for i in range(20):
        monitor.push(block,110+5*i)
    assert monitor.ready and monitor.since==205


@pytest.mark.parametrize('column,value',[(7,0),(3,.2),(4,.201),(5,.3)])
def test_gate_covers_whole_window(column,value):
    block=np.zeros((50,14))
    block[:,7]=1
    monitor=RestMonitor(100)
    block[-1,column]=value
    monitor.push(block,5)
    block[-1,column]=1 if column==7 else 0
    for step in range(2,21):
        assert not monitor.push(block,5*step)
    assert monitor.push(block,105)


def test_delay_does_not_see_latest_samples():
    rows=np.zeros((300,14))
    rows[:,0]=2
    rows[:,11:13]=.05
    rows[:,3:5]=[24,-29]
    old=rows.copy()
    rows[200:,0]=0
    assert sense(rows,100,'delay')==fb.decide(old[:200])
    assert sense(rows,100,'clean')['mode']=='lost'
    assert sense(rows,100,'both')==sense(old,100,'both')
    assert sense(rows,100,'noise')!=sense(rows,100,'clean')
    np.testing.assert_array_equal(rows[:200],old[:200])


def test_incomplete_sweep_cannot_win():
    rows=[dict(arm=a,us=u,profile=mode,mu=.85,mesh=7,shift=1.5,
          qualified=True,stable_at_end=True,error_mm=4.) for mode in CORE for a,u in GRID]
    rows[0].update(stable_at_end=False,error_mm=1.)
    assert rank(rows)[-1]['mode']==CORE[0]
    with pytest.raises(ValueError):
        rank(rows[:-1])


def test_events_separate_original_from_extra():
    rows=np.zeros((300+1500+5000,14))
    rows[:,7]=1
    rows[300:310,0]=2
    rows[317,0]=1
    rows[1799,5]=.4
    r=dict(dt=.0001,steps=1800,release_index=300,extended=True,
           checks=dict(resting=False),phase=dict(release=dict(first_loss_ms=1.1)))
    stats=events(r,rows)
    assert stats['first_free_ms']==1.1 and stats['retouches']==1
    assert not stats['stable_at_end'] and stats['stable_final']
    assert stats['extra_ms']==100 and stats['revoked']==1
    assert stats['plate_ms'] is None
    rows[:99,7]=0
    rows[:,5]-=np.arange(len(rows))*.001
    r['checks']['resting']=False
    impact=events(r,rows)
    assert impact['plate_ms']==-20
    assert impact['down_mm_s']==pytest.approx(10.)


def test_standalone_batch_imports():
    from experiments.patch_release.batch import matrix,review
    assert review.__module__=='experiments.patch_release.review'
    keys=[(arm,us,mu,shift,n,mode) for arm,us,mu,shift,n,modes in matrix() for mode in modes]
    assert len(set(keys))==len(keys)==36

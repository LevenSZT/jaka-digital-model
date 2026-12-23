import numpy as np
import pytest
from feedback import decide, plan, p
from settling import window


def samples(x=23.5,force=.06,slip=3.0):
    a=np.zeros((200,14))
    a[:,0]=2
    a[:,3:5]=[x,-29.]
    a[:,11:13]=force
    a[:,13]=slip
    return a


@pytest.mark.parametrize('x,force,slip,mode',[
    (21.5,.06,2.,'arc'), (23.5,.06,2.,'cross'),
    (23.5,.18,2.,'limited'), (23.5,.06,5.,'limited')])
def test_sensor_selection(x,force,slip,mode):
    d=decide(samples(x,force,slip))
    assert d['mode']==mode
    assert -1<=d['dx_mm']<=1 and -7<=d['dy_mm']<=-1


def test_no_extra_motion_when_grip_lost():
    a=samples()
    a[-1,0]=1
    d=decide(a)
    assert d['mode']=='lost' and d['dx_mm']==d['dy_mm']==0


def test_invalid_observations():
    with pytest.raises(ValueError):
        decide(samples(slip=np.nan))


@pytest.mark.parametrize('arm',['C7','R7'])
def test_trajectory_prefix(arm):
    _,_,ref=p.trajectory(arm,'arc',1.5,.85)
    for dx,dy in [(1.,-5.),(-.9,-6.3)]:
        path=plan('old',.410,arm,1.5,dx,dy)
        end=ref[2].index('release')+1
        assert path[2]==ref[2]
        for i in (0,1,3):
            np.testing.assert_array_equal(ref[i][:end],path[i][:end])
            if dx==1.:
                np.testing.assert_array_equal(ref[i],path[i])
        np.testing.assert_array_equal(path[0][:,11:],ref[0][:,11:])
        np.testing.assert_array_equal(path[0][-1],ref[0][-1])


def test_rest_requires_support_and_bounded_span():
    a=samples()
    assert not window(a)['resting']
    a[:,7]=1
    assert window(a)['resting']
    a[0,5]=.2
    assert not window(a)['resting']
    a[0,5]=.19
    a[-1,7]=0
    assert not window(a)['resting']


def test_hybrid_switch_respects_contact_and_residual():
    from feedback import command
    a=samples(23.7)
    sensor=decide(a)
    assert command('hybrid',sensor,None)==(-1,-7)
    assert command('fixed',sensor,(1,-5))==(1,-5)
    a[-1,4]=-29.1
    sensor=decide(a)
    assert command('hybrid',sensor,None)==command('sense',sensor,None)
    a[-1,0]=1
    assert command('hybrid',decide(a),None)==(0.,0.)


def test_batch_uses_stage18_plot_and_expected_matrix():
    from experiments.patch_feedback.batch import matrix, plot, REPLAY
    assert plot.__module__=='feedback_plot'
    names=[p.folder(arm,us,mu,shift,mode) for arm,us,mu,shift,modes in matrix()
           for mode in modes]
    assert len(names)==len(set(names))==24
    assert set(REPLAY)<=set(names)

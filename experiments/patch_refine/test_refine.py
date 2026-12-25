"""Regression tests for the isolated C7 contact IK experiment."""
import numpy as np
import pytest
from refine import RefinedPlan, WINDOWS, LocalPlan, original, targets
from compare import validate

XY=(-2.9987384903382113,-2.569237346492976)


@pytest.fixture(scope='module')
def rig26(tmp_path_factory):
    m=RefinedPlan(1.1)
    m.prepare(tmp_path_factory.mktemp('refined'),20,True)
    return m,original(m.shift,20,XY)


@pytest.mark.parametrize('phase',WINDOWS)
def test_ablation_boundaries(rig26,phase):
    m,ref=rig26
    coarse=LocalPlan.solve(m,XY,20)
    trial=m.solve(XY,20,phase)
    a,b=m.span(20,phase)
    for k in (0,1):
        np.testing.assert_array_equal(trial[k][:a],coarse[k][:a])
        np.testing.assert_array_equal(trial[k][b:],coarse[k][b:])
        np.testing.assert_allclose(trial[k][a:b],ref[k][a:b],atol=1e-12,rtol=0)
    assert validate(trial,ref,m,20)['max_tcp_mm']<.001
    assert not np.shares_memory(trial[0],m.base[0])
    assert not np.shares_memory(trial[1],m.base[1])


def test_targets():
    z=targets(1.1,(0.,0.),20)
    p=targets(1.1,XY,20)
    assert p.shape==(89,3)
    np.testing.assert_array_equal(p[:4],z[:4])
    np.testing.assert_allclose(p[[35,52,88]],np.array([[5.1,-28,8],[3,-34.95,10],
                                [-19,-34.95,10]])+[*XY,0])


def test_unseen_command(rig26):
    m,_=rig26
    xy=(-1.776,-1.96)
    trial=m.solve(xy,20)
    ref=original(m.shift,20,xy)
    assert validate(trial,ref,m,20)['max_joint_rad']<.0001
    a,b=m.span(20,'contact')
    assert (a,b)==(485,570)
    np.testing.assert_allclose(trial[0][a:b],ref[0][a:b],atol=1e-8,rtol=0)


def test_reject_bad_inputs(rig26):
    m,_=rig26
    assert m.solve((0.,0.),20) is m.base
    for xy,wait,phase in [(XY,15,'contact'),(XY,20,'other'),((np.nan,0.),20,'release'),
                          ((-3.51,-.1),20,'lower')]:
        with pytest.raises(ValueError):
            m.solve(xy,wait,phase)


def test_nonfinite_ik(rig26,monkeypatch):
    m,_=rig26
    def invalid(chain,q,*args):
        return q,np.full(len(q),np.nan)
    monkeypatch.setattr('refine.solve',invalid)
    with pytest.raises(ValueError,match='IK'):
        m.solve(XY,20)


@pytest.mark.parametrize('selection',[[],[(None,'A')]])
def test_view_requires_pairs(tmp_path,selection):
    from experiments.patch_incremental.publish import paired_view
    with pytest.raises(ValueError,match='pairs'):
        paired_view(tmp_path,selection)
    assert not list(tmp_path.iterdir())

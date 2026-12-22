"""Run explicitly with pytest from the repository root."""
import numpy as np
import pytest
from experiment import plan, rig, build, T

@pytest.mark.parametrize("arm", ["C7","R7"])
def test_trajectory(arm):
    _,_,root,left,right=rig(arm)
    Q,poses,names,controls,H=plan(arm)
    assert len(names)+1==len(Q)==len(controls)==len(poses)
    assert np.allclose(Q[[0,-1]],root,atol=1e-10,rtol=0)
    assert (Q[:,11:]==root[11:]).all()
    assert (Q>=np.r_[left.lo,right.lo]).all()
    assert (Q<=np.r_[left.hi,right.hi]).all()
    assert (np.abs(np.diff(Q[:,:6],axis=0))<=left.speed*.005).all()
    assert np.linalg.norm(left.pose(Q[:,:11])[2],axis=1).max()<.0001
    for phase,offset in [('hold',[0,0,0]),('lift',[0,0,28]),('transfer',[0,-32,28])]:
        end=len(names)-names[::-1].index(phase)
        target=T.copy()
        target[:3,3]+=np.array(offset)/1000
        assert np.allclose(poses[end],target,atol=2e-6,rtol=0)

def test_fixture():
    a,b=build(n=7),build(n=9)
    for m in [a,b]:
        assert m.neq==0 and m.nflex==1 and m.nu==2
        assert np.isclose(abs(m.geom(0).pos[1]-m.geom(1).pos[1]),.011)
        assert np.isclose(m.body_mass[-m.nflexvert:].sum(),.000144)
    assert (a.nflexvert,b.nflexvert)==(49,81)


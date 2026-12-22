import numpy as np
import pytest
from placement import PROFILES, TARGET, adjustment, trajectory, study, rig

@pytest.mark.parametrize('arm',['C7','R7'])
@pytest.mark.parametrize('mu', [.65,.85])
def test_unchanged_reference(arm,mu):
    case,angle,(q,p,n,c,h)=trajectory(arm,'control',0.,mu)
    z,down,rise,t=study.CASES[case]
    q0,p0,n0,c0,h0=study.plan(arm,z=z,down=down,rise=rise,opening=t,angle=angle)
    np.testing.assert_array_equal(q,q0)
    np.testing.assert_array_equal(p,p0)
    assert n==n0 and np.array_equal(c,c0) and np.array_equal(h,h0)
    assert TARGET.tolist()==[21,-32]

def test_profile_endpoints():
    names=['approach','enter']+['lift']*44+['transfer']*60+['lower']*36+['release']*17+['withdraw']*36
    for profile,(dx,dy,start,stop) in PROFILES.items():
        assert 0<=start<stop<=157
        p=adjustment(np.zeros((len(names),3)),names,0,profile)
        assert not p[:2+start].any()
        np.testing.assert_allclose(p[-1],[dx,dy,0])
        assert not p[:,2].any()

@pytest.mark.parametrize('arm',['C7','R7'])
def test_continuity(arm):
    _,_,(q,p,n,c,h)=trajectory(arm,'open',0,.65)
    _,_,root,left,right=rig(arm)
    assert np.allclose(q[[0,-1]],root,atol=1e-10,rtol=0)
    assert np.all(q[:,11:]==root[11:])
    assert np.all(q>=np.r_[left.lo,right.lo])
    assert np.all(q<=np.r_[left.hi,right.hi])
    assert np.all(abs(np.diff(q[:,:6],axis=0))<=.005*left.speed)
    assert np.linalg.norm(left.pose(q[:,:11])[2],axis=1).max()<.0001

@pytest.mark.parametrize('distance,accepted,audit,expected',[
    (5.,True,{'passed':True},''),
    (5.0001,True,{'passed':True},'target'),
    (4.5,False,{'passed':True},'resting'),
    (4.5,True,{},'unaudited'),
    (4.5,True,{'passed':False},'geometry'),
])
def test_result_gates(distance,accepted,audit,expected):
    from report import decision
    result=dict(passed=accepted,checks={'resting':accepted},final_offset_mm=distance)
    assert decision(result,audit)==expected

def test_shifted_start_does_not_redefine_target():
    names=['approach']+['lift']*44+['transfer']*60+['lower']*36+['release']*17
    for offset in (-1.5,.8,1.5):
        p=adjustment(np.zeros((len(names),3)),names,offset,'arc')
        np.testing.assert_allclose(p[:141],np.tile([offset,0,0],(141,1)))
        np.testing.assert_allclose(p[148:,:2],np.tile([1,-5],(10,1)))
    np.testing.assert_array_equal(TARGET,[21,-32])

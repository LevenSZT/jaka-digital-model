"""Tests for path continuity, frozen assembly and the distance certificate."""
import numpy as np
import pytest
from balanced import Balanced, rebalance, restricted
from clearance import Gap, travel


def test_travel_encloses_actual_vertices():
    rng=np.random.default_rng(34)
    from scipy.spatial.transform import Rotation
    a,b=[np.tile(np.eye(4),(8,1,1)) for _ in range(2)]
    b[:,:3,:3]=Rotation.random(8,random_state=rng).as_matrix()
    b[:,:3,3]=rng.normal(size=(8,3))
    v=rng.normal(size=(8,3))
    actual=np.linalg.norm((b[:,:3,:3]@v[:,:,None]).squeeze(-1)+b[:,:3,3]-v,axis=1)
    assert actual.max() <= travel(a,b,np.linalg.norm(v,axis=1))


def test_bound_rechecks_near_limit_and_rejects_changed_scene():
    class Dist:
        def set_transform(self,key,t):
            self.x=t[0,3]
        def min_distance_other(self,m):
            return .01-self.x
    right=object()
    guard=Gap(Dist(),right,{'a':1.})
    t=np.eye(4)
    for x in (0.,.003,.009):
        t[0,3]=x
        guard.set_transform('a',t)
        assert guard.min_distance_other(right)<=.01-x
    assert guard.queries==2 and guard.answers[-1]<.002
    with pytest.raises(ValueError):
        guard.min_distance_other(object())


def test_full_reference_audit():
    from verify33 import execute
    from scripts.dual_lab import library
    import copy
    source=copy.deepcopy(library()['poses'])
    c=Balanced('verify')
    assert library()['poses']==source
    guard=restricted(c.left)
    knots=np.vstack(c.approach['knots'])
    np.testing.assert_array_equal(knots[0],c.lab.plan['root'])
    np.testing.assert_array_equal(knots[-1],c.q)
    assert np.all(knots[:,:11]>=guard.lo-1e-9)
    assert np.all(knots[:,:11]<=guard.hi+1e-9)
    np.testing.assert_array_equal(rebalance(c.left,knots[:,:11]),knots[:,:11])
    with pytest.raises(ValueError,match='Right arm moved'):
        c.study.move_meshes('right',c.q[11:]+.001)
    trial=execute('reference',lambda:c)
    assert trial['result']['passed']
    for entry in trial['steps']:
        a=entry['audit']
        assert a['min_margin_deg']>=2-1e-8
        assert 2<=a['gap_mm']<=a['exact_mm']+1e-6
        assert a['arm_speed_ratio']<=1 and a['min_ratio']>=.01
        assert a['max_rcm_mm']<=3 and a['min_rod_mm']>0

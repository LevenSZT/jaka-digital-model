from study import CASES, plan, rig
from experiment import plan as reference
import numpy as np
import pytest

@pytest.mark.parametrize('arm',['C7','R7'])
def test_fixed_prefix_and_target(arm):
    old=reference(arm,z=-2,style=1,down=36)
    updated=plan(arm,z=-2,rise=2,down=36)
    for i in (0,1,3,4):
        np.testing.assert_array_equal(old[i],updated[i])
    assert old[2]==updated[2]
    q,pose,names,c,h=plan(arm,down=36)
    root=rig(arm)[2]
    stop=names.index('lower')
    np.testing.assert_array_equal(pose[:stop+1],updated[1][:stop+1])
    np.testing.assert_array_equal(c[:stop+1],updated[3][:stop+1])
    np.testing.assert_allclose(q[[0,-1]],np.stack([root,root]),atol=1e-10,rtol=0)
    assert np.all(q[:,11:]==root[11:])
    a=names.index('release')
    b=names.index('withdraw')
    assert b-a==17 and a-stop==36
    np.testing.assert_allclose(pose[a],pose[b],rtol=0,atol=1e-10)
    np.testing.assert_allclose((pose[a,:3,3]-pose[stop,:3,3])*1e3,[0,0,-25],atol=1e-4)
    assert c[a]>.41 and c[b]<.01

@pytest.mark.parametrize('a,b',[('base','short'),('base','low'),('base','up'),
                                ('flat','old'),('old','quick'),('old','slow')])
def test_single_factor(a,b):
    assert np.count_nonzero(np.subtract(CASES[a],CASES[b]))==1


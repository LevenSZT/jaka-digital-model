from collections import OrderedDict
from itertools import permutations
import numpy as np
import pytest

from pair35 import Pair, assignment, Rejected
from station35 import Factory
from station33 import dispatch


@pytest.mark.parametrize('posts',['AA','bb','ABCD','AX','BB',None,42,['B','D']])
def test_invalid_posts(posts):
    with pytest.raises(Rejected):
        assignment(posts)


def test_choices():
    assert len({assignment(a+b) for a,b in permutations('ABCD',2)})==12


def test_tabs_and_rollback(tmp_path,monkeypatch):
    import station35
    bank=OrderedDict()
    factory=Factory()
    a=dispatch(tmp_path,bank,dict(action='start',posts='AB'),factory)
    b=dispatch(tmp_path,bank,dict(action='start',posts='DC'),factory)
    assert a['scene']['plan']['targets']=='AB' and b['scene']['plan']['targets']=='DC'
    assert not a['scene']['warm'] and b['scene']['warm']
    left,right=bank[a['token']],bank[b['token']]
    before=right.lab.d.qpos.copy()
    left.attempt('move',[1,0,0])
    np.testing.assert_array_equal(right.lab.d.qpos,before)
    assert right.revision==0 and not right.inputs
    assert left.lab.plan['targets']=='AB' and left.lab.targets[0,0]!=right.lab.targets[0,0]
    with pytest.raises(Rejected):
        left.waypoint('across')
    old=left.lab
    mark=(left.ms,left.revision,len(left.display),len(left.inputs))
    original=Pair.attempt
    def fail_second(self,cmd,delta):
        if self.revision>mark[1]:
            raise Rejected('injected')
        return original(self,cmd,delta)
    monkeypatch.setattr(Pair,'attempt',fail_second)
    monkeypatch.setattr(left,'target',lambda:dict(pick=left.tip(left.q)+[-74.,20.,0.]))
    with pytest.raises(Rejected,match='injected'):
        left.waypoint('pick')
    assert old is left.lab and mark==(left.ms,left.revision,len(left.display),len(left.inputs))
    monkeypatch.setattr(station35,'signature',lambda:{})
    with pytest.raises(ValueError,match='Model changed'):
        factory.create({})


def test_final_rechecks_first_ring():
    from run35 import run
    c=Pair()
    out=run(c)
    assert out['result']['passed'] and len(out['result']['checks'])==12
    assert c.first['passed'] and c.lane==1
    assert all(v>=.95 for v in c.lab.retained())
    c.lab.rest[0]=False
    changed=c.combined()
    assert not changed['passed'] and not changed['checks']['1_seated']
    assert changed['first']['passed'] and changed['rings'][1]['passed']

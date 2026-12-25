import numpy as np
import pytest
from incremental import LocalPlan, basis, original, SPAN, DEGREE, TICKS
from compare import validate
from physical import decision
from protocol import matrix
from adaptive import execute


@pytest.fixture(scope='module')
def plan(tmp_path_factory):
    m=LocalPlan(1.1)
    m.prepare(tmp_path_factory.mktemp('c7'),10,True)
    return m


def test_independent_command(plan):
    xy=(-2.93,-2.57)
    local=plan.solve(xy,10)
    ref=original(1.1,10,xy)
    assert validate(local,ref,plan,10)['max_tcp_mm']<.001
    assert not np.array_equal(local[0][483:],plan.base[0][483:])
    assert np.array_equal(local[0][:483],plan.base[0][:483])
    assert np.array_equal(local[1][:483],plan.base[1][:483])


def test_zero(plan):
    assert plan.solve((0.,0.),10) is plan.base


@pytest.mark.parametrize('xy',[(.001,0.),(-3.51,0.),(0.,-2.81),(np.nan,0.),(-1.,),(-1.,2.,0.)])
def test_invalid(xy):
    with pytest.raises(ValueError):
        basis(xy)


def test_damage(plan,tmp_path):
    p=tmp_path/f'c7_1.1_10_{DEGREE}.npz'
    x=plan.coeff[10].copy()
    np.savez(p,key='wrong',coeff=x,wait=10)
    with pytest.raises(ValueError,match='Stale'):
        plan.prepare(tmp_path,10)
    with pytest.raises(ValueError,match='Unprepared'):
        plan.solve((-1.,-1.),3)
    with pytest.raises(ValueError):
        plan.prepare(tmp_path,-5)
    x[0,11*6:11*7]+=1
    old=plan.coeff[10]
    try:
        plan.coeff[10]=x
        with pytest.raises(ValueError):
            plan.solve((-1.,-1.),10)
    finally:
        plan.coeff[10]=old


def test_callback_requires_sensor(tmp_path):
    with pytest.raises(ValueError,match='observation'):
        execute(tmp_path,'C7',100,.8,1.1,9,.418,180,'test',{},lower_solver=object())


def test_five_ms_budget():
    c=matrix()
    assert decision(c['center_B'],5000)['apply']==15000
    assert decision(c['center_B'],0)['apply']==10000
    assert decision(c['reorder2401_B'],5000)['fallback']=='compute_timeout'
    assert decision(c['loss2401_B'],5000)['fallback']=='missing_by_deadline'

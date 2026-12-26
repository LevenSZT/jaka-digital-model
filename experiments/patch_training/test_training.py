"""Regression checks for data loss, frozen comparisons and task verdicts."""
from types import SimpleNamespace
import numpy as np
import pytest
from boundary import (fault_stream,PRESETS,received,choose,candidate,
                      FAILURES,validate,spec,dump)
from audit31 import rejection_records, replay
from training import page, score, history, rigid_result, save


@pytest.mark.parametrize('fault',FAILURES)
def test_unavailable(fault):
    stream = fault_stream(PRESETS['loss_P'],fault)
    assert received(stream) is None
    assert stream[7]['arrival']==(None if fault=='both_missing' else 15001)
    assert not any(p['arrival'] for p in stream[8:11])
    with pytest.raises(ValueError,match='No unique'):
        choose(np.zeros((400,14)),stream,3101)


@pytest.mark.parametrize('slip,expected',[(3.24999,'strong'),(3.25,'fixed'),(3.30,'fixed'),
                                          (3.34999,'fixed'),(3.35,'base')])
def test_band(slip,expected):
    assert candidate(slip)==expected


@pytest.mark.parametrize('value',[-1.,np.nan,np.inf])
def test_invalid_slip(value):
    with pytest.raises(ValueError):
        candidate(value)


def test_freeze(tmp_path):
    f=tmp_path/'boundary.json'
    dump(f,spec())
    validate(tmp_path)
    dump(f,dict(spec(),tolerance_mm=6))
    with pytest.raises(ValueError):
        validate(tmp_path)


def test_replay_excludes_future_and_keeps_failures():
    rows=np.zeros((24200,14))
    rows[:,0]=2
    rows[:,13]=3.30
    trials={k:dict(passed=k=='base',error_mm=2. if k=='base' else 6.)
            for k in ('base','strong','fixed')}
    r=replay('C809',[rows],trials)
    rows[23950:]=np.nan
    assert r==replay('C809',[rows],trials)
    assert len(r)==100 and any(not s['band_ok'] for s in r)
    assert all(s['original_ok']==(s['original']=='base') for s in r)


def test_rigid_cannot_grade_partial():
    with pytest.raises(ValueError):
        rigid_result(SimpleNamespace(done=False))


def test_history_is_local_and_keeps_failed_checks(tmp_path):
    assert history(tmp_path)==dict(scores=[])
    item=score('arc','C7-arc07',dict(clock=True,heading=False),False,2.,24300)
    save(tmp_path,item)
    assert history(tmp_path)['scores']==[item]
    assert not item['passed'] and item['count']==1 and item['total']==2
    with pytest.raises(ValueError):
        score('arc','C7-arc07',item['checks'],True,2.,24300)


@pytest.mark.parametrize('checks,error,elapsed',[({},1.,1),({'hold':1},1.,1),
                                                 ({'hold':True},np.inf,1),({'hold':True},1.,0)])
def test_invalid_verdict(checks,error,elapsed):
    with pytest.raises(ValueError):
        score('ring','C7-BA01',checks,True,error,elapsed)


def test_task_routes():
    assert 'selected value="arc"' in page('arc')
    assert 'selected value="arc"' not in page('ring')
    for task in ('arc','ring','flex'):
        assert '返回训练中心' in page(task)

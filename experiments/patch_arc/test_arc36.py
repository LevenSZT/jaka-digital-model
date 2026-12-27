from collections import OrderedDict
import numpy as np
import pytest
from arc36 import Arc, Rejected
from robust36 import Perturbed
from scripts.dual_lab import model, object_key
from station36 import Tasks
from station33 import dispatch


def test_perturbation_is_local():
    key=object_key([0]*11+[1,0,-1,0])
    src=model(key)
    lab=Perturbed.__new__(Perturbed)
    lab.offset=1
    lab.friction=.48
    alt=lab.make_lab()
    assert np.allclose(alt.m.geom_friction[:,0],.48)
    assert np.allclose(src.geom_friction[:,0],.6)
    assert not alt.m.neq
    assert alt.ms==0 and alt.d.time==0


def test_invalid_task():
    with pytest.raises(ValueError):
        Tasks().create(dict(task='bad'))


def test_arc_commands(tmp_path):
    store=OrderedDict()
    start=dispatch(tmp_path,store,dict(action='start',task='arc'),Tasks())
    arc=store[start['token']]
    assert start['lane']==1 and arc.lab.arc and not arc.lab.m.neq
    parked=arc.q[11:].copy()
    with pytest.raises(Rejected):
        arc.attempt('yaw',1)
    arc.waypoint('pick')
    arc.attempt('close')
    with pytest.raises(Rejected,match='25 mm'):
        arc.attempt('yaw',1)
    arc.waypoint('up')
    old=arc.lab
    for bad in (True,False,None,0,-9,10,'1',np.nan,np.inf,[]):
        with pytest.raises(Rejected):
            arc.attempt('yaw',bad)
    assert arc.lab is old and arc.command_yaw==0
    r=dispatch(tmp_path,store,dict(action='yaw',token=start['token'],revision=arc.revision,delta=-2))
    assert r['entry']['command_deg']==-2 and r['entry']['audit']['angle_deg']<=.3
    assert arc.lab.retained()[1]>=.95
    with pytest.raises(Rejected):
        arc.attempt('yaw',-8)
    arc.attempt('yaw',2)
    assert arc.command_yaw==0
    np.testing.assert_array_equal(parked,arc.q[11:])


def test_free_arcs_finish_and_recheck(tmp_path):
    import json
    from audit36 import inspect
    from run36 import run_arc
    c=Arc()
    trial=run_arc(c,8)
    r=trial['result']
    assert r['passed'] and len(r['checks'])==16 and r['first']['passed']
    assert all(x['error_mm']<=3 and abs(x['yaw_deg'])<=5 and x['release_ms']>=80
               for x in r['rings'])
    assert sum('opening' in s['audit'] for s in c.inputs)==2
    path=tmp_path/'trace.json'
    path.write_text(json.dumps(trial),encoding='utf8')
    assert inspect(path)['passed']
    trial['inputs'][1]['knots'][1][11]+=.001
    path.write_text(json.dumps(trial),encoding='utf8')
    with pytest.raises(AssertionError):
        inspect(path)
    c.clear[1]=79
    assert not c.combined()['passed']
    c.clear[1]=80
    assert c.combined()['passed']
    c.yaw=lambda:[5.001,0]
    assert not c.combined()['passed']


def test_arc_friction_is_local():
    from run36 import FrictionTrial
    c=FrictionTrial.__new__(FrictionTrial)
    c.mu=.95
    alt=c.make_lab()
    assert np.allclose(alt.m.geom_friction[:,0],.95)
    assert np.allclose(model(alt.plan['xml']).geom_friction[:,0],.85)

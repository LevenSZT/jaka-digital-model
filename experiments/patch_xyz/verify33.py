"""Independent command sequences for C7 XYZ, including negative controls."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from xyz33 import Cartesian, Rejected

CASES = dict(reference=(35,0,0),lower=(30,0,0),raise40=(40,0,0),
             offset=(35,1,0),split=(35,0,5),miss=(35,4,0))


def execute(case,factory=Cartesian):
    height,bias,bend=CASES[case]
    c=factory()
    log=[]
    def send(name,delta=None):
        t=perf_counter()
        frames=c.attempt(name,delta)
        log.append(dict(**c.inputs[-1],elapsed=perf_counter()-t,frames=len(frames)))
    def move(point):
        send('move',(point-c.tip(c.q)).tolist())
    failure=None
    try:
        move(c.pick)
        send('close')
        move(c.pick+[0,0,height])
        if bend:
            move(c.pick+np.r_[c.delta/2,height+bend])
        move(c.pick+np.r_[c.delta,height])
        move(c.pick+np.r_[c.delta,-4]+[bias,0,0])
        send('open')
        move(c.pick+np.r_[c.delta,21]+[bias,0,0])
        send('finish')
    except Rejected as exc:
        failure=str(exc)
    return dict(key=case,params=CASES[case],origin_mm=c.origin.tolist(),pick_mm=c.pick.tolist(),
                ports=c.ports.tolist(),steps=log,rejection=failure,result=c.result)


def negatives(factory=Cartesian):
    c=factory()
    records=[]
    def reject(key,name,delta=None):
        before=c.lab
        state=before.d.qpos.copy()
        q=c.q.copy()
        mark=(c.revision,c.state,len(c.display),before.ms,len(c.inputs))
        try:
            c.attempt(name,delta)
        except Rejected as exc:
            assert c.lab is before and mark==(c.revision,c.state,len(c.display),before.ms,len(c.inputs))
            np.testing.assert_array_equal(c.lab.d.qpos,state)
            np.testing.assert_array_equal(c.q,q)
            records.append(dict(key=key,reason=str(exc),unchanged=True))
        else:
            raise AssertionError('Unexpected acceptance: '+key)
    reject('range','move',[0,0,75])
    reject('length','move',[76,0,0])
    reject('order','open')
    reject('empty','close')
    c.attempt('move',(c.pick-c.origin).tolist())
    reject('fixture','move',[0,0,-11])
    return records


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest',type=Path)
    ap.add_argument('case',choices=[*CASES,'negative'])
    args=ap.parse_args()
    data=negatives() if args.case=='negative' else execute(args.case)
    print(data if args.case=='negative' else (data['result'],data['rejection']))
    with (args.dest/(args.case+'.json')).open('x',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)

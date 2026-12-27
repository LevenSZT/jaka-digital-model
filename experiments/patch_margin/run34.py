"""Run matched task controls or a conservative-bound audit."""
import argparse
from pathlib import Path
import json
from time import perf_counter

from balanced import Balanced, Cartesian, np
from verify33 import CASES, execute, negatives
from audit33 import audit


def run(key,mode):
    t=perf_counter()
    c=Cartesian() if mode=='baseline' else Balanced(mode)
    init=perf_counter()-t
    if key=='negative':
        return negatives(lambda:c)
    q=c.q.copy()
    ms=c.ms
    trial=execute(key,lambda:c)
    trial.update(mode=mode,init_s=init,initial_ms=ms)
    if mode!='baseline':
        trial['approach']=c.approach
    if not trial['result']:
        raise ValueError(trial['rejection'])
    # audit33 expects an object at the initial pose and clock.
    from types import SimpleNamespace
    ctx=SimpleNamespace(q=q,ms=ms,tip=c.tip,study=c.study,left=c.left,ports=c.ports)
    row=audit(ctx,trial)
    if mode!='baseline':
        assert row['wrist_margin_deg']>=2-1e-8
        knots=np.vstack(c.approach['knots'])
        np.testing.assert_array_equal(knots[0],c.lab.plan['root'])
        np.testing.assert_array_equal(knots[-1],q)
        row['approach_margin']=float(np.rad2deg(np.minimum(knots[:,6:11]-c.left.lo[6:],
                                                      c.left.hi[6:]-knots[:,6:11])).min())
        assert row['approach_margin']>=2-1e-8
    row.update(mode=mode,elapsed=sum(s['elapsed'] for s in trial['steps']),init_s=init)
    trial['summary']=row
    return trial


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('case',choices=[*CASES,'negative'])
    ap.add_argument('mode',choices=['fast','full','baseline','verify'],nargs='+')
    args=ap.parse_args()
    for mode in args.mode:
        data=run(args.case,mode)
        with (args.root/(args.case+'_'+mode+'.json')).open('x',encoding='utf8') as f:
            json.dump(data,f,ensure_ascii=False,allow_nan=False)
        print(data if args.case=='negative' else data['summary'],flush=True)

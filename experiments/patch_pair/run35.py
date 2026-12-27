"""Generate reproducible paired XYZ command trials and their audit trail."""
from pathlib import Path
from time import perf_counter
import argparse
import json
import numpy as np
from pair35 import Pair, segments, Rejected


def run(c,bias=0):
    t=perf_counter()
    start=c.q.copy()
    right=start[11:]
    record=dict(posts=c.posts,ports=c.ports.tolist(),start=start.tolist(),start_ms=c.ms,
                mode=c.mode,bias=bias,approach=c.approach)
    def issue(name,delta=None):
        frames=c.attempt(name,delta)
        np.testing.assert_array_equal(c.q[11:],right)
        assert frames[-1]['ms']==c.ms
        print(c.posts,c.inputs[-1]['lane'],name,c.ms,c.lab.contacts,c.lab.retained(),
              c.tip(c.q).round(3),flush=True)
    try:
        for lane in range(2):
            if c.done:
                break
            assert c.lane==lane
            goals=c.target()
            if lane:
                goals['drop']=goals['drop']+[bias,0,0]
                goals['retreat']=goals['retreat']+[bias,0,0]
            sequence=(['above'] if lane else [])+['pick','close','up','across','drop','open','retreat','finish']
            for key in sequence:
                if key in goals:
                    for pt in segments(c.tip(c.q),goals[key]):
                        issue('move',(pt-c.tip(c.q)).tolist())
                else:
                    issue(key)
    except Rejected as e:
        record['rejected']=dict(lane=c.lane,step=key,reason=str(e))
    record.update(result=c.result,inputs=c.inputs,elapsed=perf_counter()-t)
    print(record.get('rejected'),c.result,flush=True)
    return record


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('posts')
    ap.add_argument('--mode',choices=('fast','verify','full'),default='fast')
    ap.add_argument('--bias',type=float,default=0.)
    args=ap.parse_args()
    result=run(Pair(args.posts,args.mode),args.bias)
    with args.out.open('x',encoding='utf8') as f:
        json.dump(result,f,allow_nan=False,ensure_ascii=False)

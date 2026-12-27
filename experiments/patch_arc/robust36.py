"""Open-loop ring robustness probes. Offsets change the XML before integration."""
import argparse
from copy import copy
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from arc36 import Pair
from run35 import run
from scripts.dual_lab import model, object_key
from scripts.check_left_ring_physics import motion_steps


class Perturbed(Pair):
    def __init__(self,posts,offset,friction,mode='fast'):
        self.offset=offset
        self.friction=friction
        super().__init__(posts,mode)

    def make_lab(self):
        l=super().make_lab()
        d=self.offset
        key=object_key([0]*11+[d,0,-d,0])
        m=copy(model(key))
        if m.npair or not np.allclose(m.geom_friction[:,0],.6):
            raise ValueError('Unexpected friction configuration')
        m.geom_friction[:,0]=self.friction
        l.m=m
        l.d=mj.MjData(m)
        l.preview=mj.MjData(m)
        _,left,right=map(np.array,l.poses[l.node])
        for _ in motion_steps(m,l.preview,left,left,0.,0.,.001,(right,right)):
            pass
        return l


def trial(posts,offset,friction):
    c=Perturbed(posts,offset,friction)
    start=c.lab.d.xipos[c.lab.rings].copy()*1000
    residual=start[:,:2]-c.starts[:,:2]
    np.testing.assert_allclose(residual,[[offset,0],[-offset,0]],atol=.05)
    r=run(c)
    knots=np.array([r['start']]+[q for cmd in r['inputs'] for q in cmd['knots'][1:]])
    tips=c.left.pose(knots[:,:11])[0]
    r.update(offset_mm=residual.tolist(),friction=friction,
             path_mm=1000*np.linalg.norm(np.diff(tips,axis=0),axis=1).sum(),
             simulated_ms=c.ms-r['start_ms'])
    return r


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('posts',choices=('BC','CD','DA'))
    ap.add_argument('offset',type=int,choices=(-1,0,1))
    ap.add_argument('friction',type=float,choices=(.48,.6,.72))
    args=ap.parse_args()
    result=trial(args.posts,args.offset,args.friction)
    with args.out.open('x',encoding='utf8') as f:
        json.dump(result,f,allow_nan=False,ensure_ascii=False)

"""Write only to fresh local result files."""
import json
import argparse
from copy import copy
import mujoco as mj
from pathlib import Path
import numpy as np
from arc36 import Arc, Rejected


class FrictionTrial(Arc):
    """Use an isolated model, with the same poses, CAD contacts and timestep."""
    def __init__(self,mode,mu):
        self.mu=mu
        super().__init__(mode)

    def make_lab(self):
        l=super().make_lab()
        m=copy(l.m)
        if m.npair or not np.allclose(m.geom_friction[:,0],.85):
            raise ValueError('Unexpected friction configuration')
        m.geom_friction[:,0]=self.mu
        l.m=m
        l.d=mj.MjData(m)
        return l


def run_arc(c,angle,green=0):
    out=dict(mode=c.mode,angle=angle,green=green,ports=c.ports.tolist(),approach=c.approach,
             friction=float(c.lab.m.geom_friction[0,0]),
             start=c.q.tolist(),start_ms=c.ms)
    try:
        for lane in (1,0):
            if c.done:
                break
            seq=['above'] if lane==0 else []
            turn=green if lane else angle
            seq+=['pick','close','up']+(['yaw'] if turn else [])+['across']
            seq+=(['restore'] if lane and turn else [])+['drop','open','retreat','finish']
            for k in seq:
                if k in c.target():
                    c.waypoint(k)
                elif k in ('yaw','restore'):
                    c.attempt('yaw',turn if k=='yaw' else -turn)
                else:
                    c.attempt(k)
                np.testing.assert_array_equal(c.q[11:],out['start'][11:])
                print(lane,k,c.ms,c.lab.contacts,np.round(c.yaw(),2),c.lab.retained(),flush=True)
    except Rejected as e:
        out['rejected']=dict(lane=lane,step=k,reason=str(e))
    out.update(inputs=c.inputs,result=c.result)
    print(out.get('rejected'),c.result,flush=True)
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('--angle',type=float,default=8)
    ap.add_argument('--green',type=float,default=0)
    ap.add_argument('--mu',type=float,choices=(.75,.8,.85,.9,.95),default=.85)
    ap.add_argument('--mode',choices=('fast','verify','full'),default='fast')
    args=ap.parse_args()
    lab=Arc(args.mode) if args.mu==.85 else FrictionTrial(args.mode,args.mu)
    result=run_arc(lab,args.angle,args.green)
    with args.out.open('x',encoding='utf8') as f:
        json.dump(result,f,allow_nan=False,ensure_ascii=False)

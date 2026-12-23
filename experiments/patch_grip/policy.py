"""Compare one-shot release laws on exactly the same delayed observations."""
import argparse
from pathlib import Path
import numpy as np
from grip import execute,check,fb,FIXED

SEEDS=(1901,2002,2003,2004,2005)


def sample(history,us,lag,seed):
    if not 0<=lag<=20 or us not in (25,50,100) or history.shape!=(40000//us,14):
        raise ValueError('Expected 40 ms history and delay in [0,20] ms')
    end=(40000-1000*lag)//us
    a=history[end-20000//us:end].copy()
    if seed:
        rng=np.random.default_rng(seed)
        a[:,3:5]+=rng.normal(0,.1,(len(a),2))
        a[:,11:13]=np.maximum(0,a[:,11:13]+rng.normal(0,.005,(len(a),2)))
    return a


def ramp(x,a,b):
    t=float(np.clip((x-a)/(b-a),0,1))
    return t*t*(3-2*t)


def action(history,us,shift,kind,lag,seed):
    a=sample(history,us,lag,seed)
    s=fb.decide(a)
    recent=a[-5000//us:]
    x,y=recent[:,3:5].mean(axis=0)-fb.p.TARGET
    slip=float(recent[:,13].mean())
    force=sum(s['normal_N'])
    s.update(lag_ms=lag,seed=seed,kind=kind,short_xy_mm=[x,y],short_slip_mm_s=slip)
    if kind=='old' or s['mode']=='lost':
        return fb.command('hybrid',s,None,shift),s
    if kind!='blend':
        raise ValueError(kind)
    # A bounded transition from a limited correction to the tested across motion.
    w=(ramp(x,1.35,1.7)*ramp(y,1.85,2.6)*
       (1-ramp(slip,4.,6.))*(1-ramp(force,.20,.25)))
    limited=np.array([np.clip(-.12*x,0,.55),np.clip(-.55*y,-3.,-1.)])
    s.update(mode='blend',weight=w)
    return tuple((1-w)*limited+w*np.asarray(FIXED)),s


def group(root,arm,mu,shift,lag,seed,kinds):
    cache={}
    paths=[]
    for kind in kinds:
        def choose(history):
            return action(history,100,shift,kind,lag,seed)
        name=f'{kind}-d{lag}-s{seed}'
        paths.append(execute(root,arm,100,mu,shift,7,.410,180,name,cache,choose))
    cache.clear()
    for folder in paths:
        check(folder)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('arm',choices=['C7','R7'])
    parser.add_argument('mu',type=float)
    parser.add_argument('shift',type=float)
    parser.add_argument('lag',type=int)
    parser.add_argument('seed',type=int)
    parser.add_argument('kinds',nargs='+',choices=['old','blend'])
    args=parser.parse_args()
    args.root=args.root.resolve()
    group(**vars(args))

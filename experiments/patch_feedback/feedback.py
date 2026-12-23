"""One feedback decision per release. No hardware interface."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'patch_placement'))
import placement as p
from check import check
from settling import window

MODES=('sense','fixed','hybrid')


def decide(history):
    """Only the last 20 ms of physical observations are available here."""
    if history.ndim!=2 or history.shape[1]!=14 or not len(history) or not np.isfinite(history).all():
        raise ValueError('Invalid sensor window')
    x,y=history[-1,3:5]-p.TARGET
    normals=history[:,11:13].mean(axis=0)
    slip=float(history[:,13].mean())
    dual=float(np.mean(history[:,0]==2))
    if dual<.95 or history[-1,0]!=2 or min(normals)<=0:
        mode='lost'
        dx,dy=0.,0.
    elif sum(normals)>.25 or slip>4.5:
        mode='limited'
        dx=float(np.clip(-.12*x,0,.55))
        dy=float(np.clip(-.55*y,-3.,-1.))
    elif x>1.5:
        mode='cross'
        dx=float(np.clip(-.5*(x-.5),-1.,-.5))
        dy=float(np.clip(-5.-.6*y,-7.,-6.))
    else:
        mode='arc'
        dx,dy=1.,-5.
    return dict(mode=mode,dx_mm=dx,dy_mm=dy,error_before_mm=[float(x),float(y)],
                normal_N=normals.tolist(),slip_mm_s=slip,dual=dual,samples=len(history))


def command(mode,sensor,base,shift=0.):
    if mode=='fixed':
        return base
    if sensor['mode']=='lost':
        return shift,0.
    x,y=sensor['error_before_mm']
    # Only switch when the X correction saturates and a large Y error remains.
    if mode=='hybrid' and sensor['mode']=='cross' and x>=2.5 and y>=3.:
        return p.PROFILES['across'][:2]
    return sensor['dx_mm'],sensor['dy_mm']


def plan(case,angle,arm,shift,dx,dy):
    z,down,rise,opening=p.study.CASES[case]
    def adjust(pos,names):
        u=np.clip((np.arange(len(names))-names.index('release')+1)/8.,0.,1.)
        w=u*u*(3-2*u)
        pos[:,0]+=shift+w*(dx-shift)
        pos[:,1]+=w*dy
        return pos
    return p.study.plan(arm,z=z,down=down,rise=rise,angle=angle,opening=opening,adjust=adjust)


def run(root,arm,us,mu,shift,mode,cache):
    # Grasp mechanics are specified in advance for each fixture, independently
    # of the feedback policy. Keep them identical within each paired comparison.
    case,angle=('short',.418) if mu==.65 else ('old',.410)
    base=(0.,-3.) if case=='short' else (1.,-5.)
    initial=plan(case,angle,arm,shift,*base)
    out=root/p.folder(arm,us,mu,shift,mode)
    out.mkdir(parents=True,exist_ok=False)
    log={}
    def release(history):
        sensor=decide(history)
        log['sensor']=sensor
        action=command(mode,sensor,base,shift)
        log['command_mm']=list(action)
        return initial if action==base else plan(case,angle,arm,shift,*action)
    def observe(a):
        log['settling']=window(a[-round(50000/us):])
    cwd=Path.cwd()
    try:
        os.chdir(out)
        r,f,Q,H=p.study.trial(arm,case,us/1e6,mu,angle,cache,trajectory=initial,
            edge=12+shift,branch='release',release_plan=release,observe=observe)
    finally:
        os.chdir(cwd)
    if log['settling']['resting']!=r['checks']['resting']:
        raise ValueError('Mismatched settling gate')
    if mode!='fixed' and log['sensor']['mode']=='lost':
        r['checks']['release_signal']=False
        r['passed']=False
    r.update(profile=mode,pickup_shift_mm=shift,target_mm=p.TARGET.tolist(),
             within_5mm=bool(r['final_offset_mm']<=5),**log)
    np.savez(out/'path.npz',Q=Q,H=H)
    for name,obj in [('frames',f),('result',r)]:
        (out/(name+'.json')).write_text(json.dumps(obj,indent=2 if name=='result' else None,allow_nan=False))
    print(out.name,log['sensor']['mode'],np.round(log['command_mm'],3),
          round(r['final_offset_mm'],4),[k for k,v in r['checks'].items() if not v],flush=True)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('arm',choices=['C7','R7'])
    parser.add_argument('us',type=int,choices=[100,50,25])
    parser.add_argument('mu',type=float,choices=[.65,.75,.8,.85])
    parser.add_argument('shift',type=float)
    parser.add_argument('modes',nargs='+',choices=MODES)
    parser.add_argument('--audit',action='store_true')
    a=parser.parse_args()
    cache={}
    for mode in a.modes:
        out=run(a.root.resolve(),a.arm,a.us,a.mu,a.shift,mode,cache)
        if a.audit:
            check(out)


if __name__=='__main__':
    main()

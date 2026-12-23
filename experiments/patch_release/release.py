"""Offline release sweep and causal sensor perturbations for the CAD patch bench."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'patch_feedback'))
import feedback as fb
from feedback import p,check

PROBES=('clean','delay','noise','both')
SEED=1901


def sense(rows,us,mode):
    if mode not in PROBES or len(rows)*us!=30000:
        raise ValueError('Expected exactly 30 ms of known history')
    start=0 if mode in ('delay','both') else 10000//us
    data=rows[start:start+20000//us].copy()
    if mode in ('noise','both'):
        rng=np.random.default_rng(SEED)
        data[:,3:5]+=rng.normal(0,.1,(len(data),2))
        data[:,11:13]=np.maximum(0,data[:,11:13]+rng.normal(0,.005,(len(data),2)))
    return fb.decide(data)


def extend(path):
    q,w,n,c,h=path
    def pad(a):
        return np.concatenate([a,np.repeat(a[-1:],100,axis=0)])
    return pad(q),pad(w),n+['rest']*100,pad(c),h


def run(root,arm,us,mu,shift,mesh,mode,cache):
    if mode not in PROBES and not (mode.startswith('y') and 6<=float(mode[1:])<=8):
        raise ValueError(mode)
    name=p.folder(arm,us,mu,shift,f'n{mesh}_{mode}')
    out=root/name
    out.mkdir(parents=True,exist_ok=False)
    case,angle=('short',.418) if mu==.65 else ('old',.410)
    initial=fb.plan(case,angle,arm,shift,1.,-5.)
    log={}
    traces=[]
    def release(history):
        sensor=sense(history,us,mode if mode in PROBES else 'clean')
        cmd=fb.command('hybrid',sensor,None,shift) if mode in PROBES else (-1.,-float(mode[1:]))
        log.update(sensor=sensor,command_mm=list(cmd))
        return fb.plan(case,angle,arm,shift,*cmd)
    def simulate(path,callback):
        return p.study.trial(arm,case,us/1e6,mu,angle,cache,trajectory=path,
             edge=12+shift,branch='release',release_plan=callback,observe=traces.append,
             flex_n=mesh,history_ms=30)
    cwd=Path.cwd()
    try:
        os.chdir(out)
        r,f,q,h=simulate(initial,release)
        if not r['checks']['resting']:
            longer=extend(fb.plan(case,angle,arm,shift,*log['command_mm']))
            simulate(longer,None)
            if not np.array_equal(traces[0],traces[1][:len(traces[0])]):
                raise ValueError('Extended trial does not reproduce original')
    finally:
        os.chdir(cwd)
    if mode in PROBES and log['sensor']['mode']=='lost':
        r['checks']['release_signal']=False
        r['passed']=False
    cut=initial[2].index('release')*(5000//us)
    r.update(profile=mode,pickup_shift_mm=shift,target_mm=p.TARGET.tolist(),
             within_5mm=bool(r['final_offset_mm']<=5),mesh=mesh,
             release_index=cut,seed=SEED,extended=len(traces)>1,**log)
    np.savez(out/'path.npz',Q=q,H=h)
    np.savez_compressed(out/'trace.npz',rows=traces[-1][cut-30000//us:])
    for key,obj in [('frames',f),('result',r)]:
        (out/(key+'.json')).write_text(json.dumps(obj,indent=2 if key=='result' else None,allow_nan=False))
    print('TRIAL',name,r['passed'],round(r['final_offset_mm'],4),r['command_mm'],
          [k for k,v in r['checks'].items() if not v],flush=True)
    return out


def group(root,arm,us,mu,shift,mesh,modes):
    cache={}
    dirs=[run(root,arm,us,mu,shift,mesh,mode,cache) for mode in modes]
    cache.clear()
    for path in dirs:
        check(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('arm',choices=['C7','R7'])
    parser.add_argument('us',type=int,choices=[100,50,25])
    parser.add_argument('mu',type=float,choices=[.65,.75,.8,.85])
    parser.add_argument('shift',type=float)
    parser.add_argument('mesh',type=int,choices=[7,9])
    parser.add_argument('modes',nargs='+')
    args=parser.parse_args()
    args.root=args.root.resolve()
    group(**vars(args))

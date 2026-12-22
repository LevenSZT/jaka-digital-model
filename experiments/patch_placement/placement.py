"""Placement on the original fixed target with a trajectory-only correction."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'patch_stability'))
import study
from experiment import audit, rig
from verify import verify

# Apply a smooth displacement over a portion of the nominal motion.
# Units: local mm, 5 ms ticks counted from lift onset.
PROFILES={
    'control': (0,0,44,104),
    'carry': (1.5,-5,44,104),
    'early': (1.5,-5,16,104),
    'long': (1.5,-5,16,140),
    'late': (1.5,-5,104,140),
    'half': (1,-3,16,140),
    'lift': (1.5,-5,18,44),
    'glide': (0,-5,64,140),
    'lead': (0,-5,44,104),
    'push': (0.6,-1.8,136,144),
    'soft': (0.4,-1.2,136,144),
    'pushY': (0,-2,136,144),
    'slide': (1,-3,132,146),
    'open': (0.6,-2.5,140,148),
    'openY': (0,-3,140,148),
    'common': (1,-5,140,148),
    'commonWide': (1,-7,140,148),
    'arc': (1,-5,140,148),
    'peel': (1.8,-4,140,148),
    'plain': (0,-5,140,148),
    'wide': (2,-6,140,150),
    'reach': (3,-4,140,148),
    'sweep': (1,-4,140,146),
    'extra': (1,-7,140,148),
    'across': (-1,-7,140,148),
    'more': (2,-7,140,148),
    'trim': (0,-3,44,104),
}
# Release only, parametrized grid for the local end-of-opening screen.
GRID=[
    (x,y,140,148) for x in (-2,0,2,4) for y in (-1.5,-3,-4.5)
]+[(x,y,140,152) for x in (-2,0,2,4) for y in (-3,-6)]
PROFILES.update({f'g{i}':v for i,v in enumerate(GRID)})
TARGET=np.array([21.,-32.])

def adjustment(positions,names,offset,profile):
    dx,dy,start,stop=PROFILES[profile]
    ticks=np.arange(len(names))-names.index('lift')+1
    u=np.clip((ticks-start)/(stop-start),0.,1.)
    w=u*u*(3-2*u)
    # The pregrasp follows the initial patch X. The fixed target never moves.
    positions[:,0]+=offset+w*(dx-offset)
    positions[:,1]+=w*dy
    return positions

def trajectory(arm,profile,offset,mu):
    case,angle=('old',.410) if mu==.85 or profile.startswith('common') else ('short',.418)
    z,down,rise,opening=study.CASES[case]
    adjust=lambda p,n:adjustment(p,n,offset,profile)
    path=study.plan(arm,z=z,down=down,rise=rise,angle=angle,opening=opening,adjust=adjust)
    return case,angle,path

def compute(out,arm,us,mu,offset,profile,cache):
    case,angle,path=trajectory(arm,profile,offset,mu)
    cwd=Path.cwd()
    out.mkdir(exist_ok=False,parents=True)
    try:
        os.chdir(out)
        r,f,Q,H=study.trial(arm,case,us/1e6,mu,angle,cache,trajectory=path,edge=12+offset,branch='release' if PROFILES[profile][2]>=140 else 'lower' if PROFILES[profile][2]>=104 else 'lift')
    finally:
        os.chdir(cwd)
    error=float(np.linalg.norm(np.array(f[-1]['xyz']).mean(0)[:2]-TARGET))
    if abs(error-r['final_offset_mm'])>1e-4:
        raise ValueError('Inconsistent goal')
    r.update(profile=profile,curve=PROFILES[profile],pickup_shift_mm=offset,
             target_mm=TARGET.tolist(),within_5mm=bool(r['final_offset_mm']<=5))
    np.savez(out/'path.npz',Q=Q,H=H)
    for name,obj in [('frames',f),('result',r)]:
        (out/(name+'.json')).write_text(json.dumps(obj,indent=2 if name=='result' else None,allow_nan=False))
    print(out.name,r['passed'],round(error,3),round(r['phase']['lower']['dual'],3),r['resumed'],flush=True)

def folder(arm,us,mu,offset,profile):
    return f'{arm}_{us}_{mu:.2f}_{offset:+.1f}_{profile}'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('arm',choices=['C7','R7'])
    p.add_argument('us',type=int,choices=[25,50,100])
    p.add_argument('mu',type=float,choices=[.65,.85])
    p.add_argument('offset',type=float)
    p.add_argument('profiles',nargs='+',choices=PROFILES)
    a=p.parse_args()
    root=a.root.resolve()
    cache={}
    for profile in a.profiles:
        name=folder(a.arm,a.us,a.mu,a.offset,profile)
        compute(root/name,a.arm,a.us,a.mu,a.offset,profile,cache)

if __name__=='__main__':
    main()

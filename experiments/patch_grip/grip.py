"""Physical mesh and grip experiments. Offline CAD bench, SI physics, mm results."""
from pathlib import Path
import argparse
import os
import sys
import json
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]/'patch_release'))
from release import fb,p,check
from stability import events

FIXED=(-1.,-6.95)


def trajectory(arm,shift,angle,lower,cmd,z=-2,transfer=(0,0),*,lower_x=0.,lower_y=0.,lower_wait_ms=0):
    if lower_wait_ms < 0 or lower_wait_ms % 5 or lower_wait_ms >= lower:
        raise ValueError('Correction must start on a planning tick during lowering')
    def adjust(pos,names):
        u=np.clip((np.arange(len(names))-names.index('release')+1)/8.,0.,1.)
        w=u*u*(3-2*u)
        pos[:,0]+=shift+w*(cmd[0]-shift)
        pos[:,1]+=w*cmd[1]
        if lower_x or lower_y:
            wait=lower_wait_ms//5
            t=np.clip((np.arange(len(names))-names.index('lower')+1-wait)/(lower//5-wait),0.,1.)
            pos[:,0]+=lower_x*t**3*(10-15*t+6*t*t)
            if lower_y:
                pos[:,1]+=lower_y*t**3*(10-15*t+6*t*t)
        return pos
    return p.study.plan(arm,dx=transfer[0],dy=-32+transfer[1],z=z,down=lower//5,rise=2,angle=angle,opening=17,adjust=adjust)


def execute(root,arm,us,mu,shift,n,angle,lower,profile,cache,controller=None,depth=0.,z=-2,command=FIXED,transfer=(0,0),*,lower_controller=None,lower_wait_ms=0,observation_age_ms=0,lower_solver=None,on_tick=None):
    if lower_solver is not None and lower_controller is None:
        raise ValueError('A local solver requires a lowering observation')
    if controller is not None and lower_controller is not None:
        raise ValueError('Select exactly one feedback checkpoint')
    if lower%5 or lower<=0:
        raise ValueError('Duration must be a positive multiple of 5 ms')
    name=p.folder(arm,us,mu,shift,f'n{n}_{angle:.3f}_{lower}_{profile}')
    out=root/name
    out.mkdir(exist_ok=False,parents=True)
    meta=dict(command_mm=list(command),transfer_bias_mm=list(transfer))
    path=trajectory(arm,shift+depth,angle,lower,command,z,transfer)
    rows=[]
    def decide(history):
        action,details=controller(history)
        meta.update(command_mm=list(action),sensor=details)
        return trajectory(arm,shift+depth,angle,lower,action,z,transfer)
    def at_lower(history):
        residual,details=lower_controller(history)
        x,y=(residual,0.) if np.isscalar(residual) else residual
        meta.update(lower_x_mm=x,lower_y_mm=y,lower_sensor=details)
        if lower_solver is not None:
            return lower_solver((x,y),lower_wait_ms)
        return trajectory(arm,shift+depth,angle,lower,command,z,transfer,lower_x=x,lower_y=y,
                          lower_wait_ms=lower_wait_ms)
    cwd=Path.cwd()
    try:
        os.chdir(out)
        r,f,q,h=p.study.trial(arm,'old',us/1e6,mu,angle,cache,trajectory=path,
            edge=12+shift,branch='release' if controller else 'lower',
            release_plan=decide if controller else None,observe=rows.append,
            flex_n=n,history_ms=40,lower_plan=at_lower if lower_controller else None,
            lower_wait_ms=lower_wait_ms,observation_age_ms=observation_age_ms,on_tick=on_tick)
    finally:
        os.chdir(cwd)
    if controller and meta['sensor']['mode']=='lost':
        r['checks']['release_signal']=False
        r['passed']=False
    ticks=5000//us
    boundaries={s:path[2].index(s)*ticks for s in ('hold','lift','transfer','lower','release','withdraw')}
    r.update(profile=profile,pickup_shift_mm=shift,target_mm=p.TARGET.tolist(),
             within_5mm=bool(r['final_offset_mm']<=5),mesh=n,
             grip_depth_mm=depth,params=[z,lower//5,2,17],lower_ms=lower,phase_start=boundaries,
             release_index=boundaries['release'],extended=False,**meta)
    np.savez(out/'path.npz',Q=q,H=h)
    np.savez_compressed(out/'physics.npz',rows=rows[0],controls=path[3])
    for key,obj in [('frames',f),('result',r)]:
        (out/(key+'.json')).write_text(json.dumps(obj,indent=2 if key=='result' else None,allow_nan=False))
    print('TRIAL',name,round(r['final_offset_mm'],3),round(r['phase']['lower']['dual'],4),
          [k for k,v in r['checks'].items() if not v],flush=True)
    return out


def run(root,arm,us,mu,shift,n,angle,durations,depth=0.,z=-2,command=FIXED,transfer=(0,0)):
    cache={}
    profile=f'depth{depth:+.2f}' if depth else 'fixed'
    if z!=-2:
        profile+=f'_z{z:+d}'
    if tuple(command)!=FIXED:
        profile+=f'_xy{command[0]:+g}_{command[1]:+g}'
    if any(transfer):
        profile+=f'_move{transfer[0]:+g}_{transfer[1]:+g}'
    trials=[execute(root,arm,us,mu,shift,n,angle,t,profile,cache,depth=depth,z=z,command=command,transfer=transfer) for t in durations]
    cache.clear()
    for out in trials:
        check(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('arm',choices=['C7','R7'])
    parser.add_argument('us',type=int,choices=[100,50,25])
    parser.add_argument('mu',type=float)
    parser.add_argument('shift',type=float)
    parser.add_argument('n',type=int,choices=[7,9,11])
    parser.add_argument('angle',type=float,choices=[.402,.410,.414,.418,.422,.426])
    parser.add_argument('durations',nargs='+',type=int)
    parser.add_argument('--depth',type=float,default=0.)
    parser.add_argument('--z',type=int,choices=[-2,4,8],default=-2)
    parser.add_argument('--command',type=float,nargs=2,default=FIXED)
    parser.add_argument('--transfer',type=float,nargs=2,default=(0,0))
    args=parser.parse_args()
    args.root=args.root.resolve()
    run(**vars(args))

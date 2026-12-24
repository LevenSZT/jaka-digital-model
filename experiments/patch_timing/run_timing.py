"""Run one frozen protocol case or a batch, preserving the completed source motion."""
import argparse
import sys
import time
import traceback
from pathlib import Path

from source_motion import config, source, simulate, folder, reference
from protocol import dump, matrix, specs, read, digest, inspect
from packets import packets, schedule, noisy, window, BOUNDARY, STEP, END
from adaptive import action, trajectory, FIXED, check
from verify_adaptive import verify_prefix
import numpy as np


def arrays(path):
    with np.load(path/'physics.npz') as d, np.load(path/'path.npz') as q:
        return d['rows'], q['Q'], d['controls'], q['H']


def determine(c):
    stream=packets(c)
    event=schedule(stream,c['mode'],21000 if c['fault']=='timeout' else 0)
    if c['fault']=='timeout' and c['mode']!='F':
        assert event['fallback']=='compute_timeout'
    if event['seq'] is not None:
        packet=stream[event['seq']]
        assert packet['source']<=event['arrival']<=event['decision']
        assert packet['arrival']==event['arrival']
    if event['apply'] is not None:
        assert event['complete']<=event['apply']<=END and event['apply']%STEP==0
    return stream,event


def feedback(history,c,event):
    obs=noisy(history,c['us'],event,c['seed'])
    xy,meta=action(obs,c['us'],'vector')
    return tuple(map(float,xy)),meta


def preflight(fixed, path, cut, ticks):
    q,h,phases,controls,board=path
    if not np.isfinite(q).all() or len(phases)+1!=len(q) or len(q)!=len(fixed[1]):
        raise ValueError('invalid trajectory')
    verify_prefix(fixed,(fixed[0],q,controls,board),cut,ticks)


def run(root,c,cache):
    started=time.perf_counter()
    b=source(root,c,cache)
    if c['mode']=='F':
        return b
    dest=folder(root,c)
    if (dest/'index.json').exists():
        index=read(dest/'index.json')
        if (index['case']!=c or index['protocol']!=digest(root/'protocol.json')
                or digest(dest/index['folder']/'physics.npz')!=index['physics']):
            raise ValueError('mismatched completed run')
        return dest/index['folder']
    dest.mkdir(parents=True,exist_ok=True)
    stream,event=determine(c)
    us=c['us']
    ticks=STEP//us
    base=arrays(b)
    cut=read(b/'result.json')['phase_start']['lower']
    xy=(0.,0.)
    timed={}
    if event['apply'] is not None:
        j=event['apply']//us+cut
        age=event['apply']-event['stamp']
        assert age>=0 and age%1000==0
        # Offline dry run with the received window only. Replay the decision inside
        # MuJoCo and reject any disagreement. Wall time is never simulation time.
        observed=window(base[0][:cut+event['decision']//us],cut,us,event)
        start=time.perf_counter_ns()
        try:
            xy,meta=feedback(observed,c,event)
            mid=time.perf_counter_ns()
            plan=trajectory('C7',c['shift'],.418,180,FIXED,8,(4,4),
                            lower_x=xy[0],lower_y=xy[1],lower_wait_ms=event['apply']//1000)
            finish=time.perf_counter_ns()
            timed=dict(feedback_ms=(mid-start)/1e6,plan_ms=(finish-mid)/1e6)
            preflight(base,plan,j,ticks)
        except (ValueError, np.linalg.LinAlgError) as exc:
            event.update(fallback='invalid_plan_or_signal',detail=str(exc),apply=None)
            xy=(0.,0.)
    def callback(history):
        if not np.array_equal(observed,history):
            raise ValueError('sensor window differs from received packet')
        result,signal=feedback(history,c,event)
        if result!=xy or signal!=meta:
            raise ValueError('feedback not reproducible')
        return result, signal
    choice={} if event['apply'] is None else dict(lower_controller=callback,
                lower_wait_ms=event['apply']//1000,observation_age_ms=age//1000)
    dump(dest/'events.json',dict(packets=stream,event=event,wall=timed))
    trial=simulate(dest,c,cache,**choice)
    if choice:
        al=arrays(trial)
        verify_prefix(base,al,j,ticks)
        for left,right in zip((al[1],al[2],al[3]),(plan[0],plan[3],plan[4])):
            np.testing.assert_array_equal(left,right)
    try:
        audited=check(trial)
        if not audited['passed']:
            raise ValueError('geometric margins')
    except ValueError as exc:
        if not choice:
            raise
        # Reject the speculative path. Reintegrate the unmodified, audited reference.
        event.update(fallback='invalid_geometry',detail=str(exc),apply=None,rejected=trial.name)
        xy=(0.,0.)
        trial=simulate(dest,dict(c,id=c['id']+'_fallback'),cache)
        if not check(trial)['passed']:
            raise ValueError('fallback not valid')
    al=arrays(trial)
    prefix=cut+(event['apply'] or 0)//us if any(xy) else len(base[0])
    verify_prefix(base,al,prefix,ticks)
    rec,_=inspect(trial)
    dump(dest/'events.json',dict(packets=stream,event=event,wall=timed))
    dump(dest/'index.json',dict(folder=trial.name,case=c,seconds=time.perf_counter()-started,
            prefix=prefix,correction=xy,qualified=rec['qualified'],protocol=digest(root/'protocol.json'),
            physics=digest(trial/'physics.npz'),source=reference(c)['id']))
    return trial


def batch(root,keys):
    config(root)
    cache={}
    last=None
    failed=[]
    for key in keys:
        c=matrix()[key]
        if specs(c)!=last:
            cache.clear()
        last=specs(c)
        try:
            print('BEGIN',key,flush=True)
            p=run(root,c,cache)
            print('END',key,read(p/'result.json')['final_offset_mm'],flush=True)
        except Exception:
            failed.append(key)
            traceback.print_exc()
            dump(root/('failed_'+key+'.json'),dict(case=c,error=traceback.format_exc()))
    if failed:
        raise RuntimeError(failed)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('cases',nargs='+',choices=matrix())
    args=parser.parse_args()
    batch(args.root.resolve(),args.cases)

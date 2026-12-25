"""Matched-time full MuJoCo tests and separate 5 ms budget tests. No hardware."""
import argparse
from pathlib import Path
from time import perf_counter_ns
import numpy as np

from incremental import LocalPlan, original
from run_timing import feedback, arrays, determine, verify_prefix
from source_motion import simulate, reference, folder
from packets import schedule, window
from adaptive import check
from protocol import read, dump, matrix, digest, inspect

MATCHED=('center_B','fast_B','slow_B','jitter2402_B','g11u100_B','new1_B','new3_B','jitter2401_B')
BUDGET=('center_B','reorder2401_B','loss2401_B')
CASES={key: (key,0) for key in MATCHED}
CASES.update({'budget_'+key:(key,5000) for key in BUDGET})


def archived(previous,c):
    path=folder(previous,c)
    idx=read(path/'index.json')
    if idx['case']!=c:
        raise ValueError('Case mismatch')
    return path/idx['folder']


def decision(c,cost):
    stream,old=determine(c)
    if cost==0:
        return old
    return schedule(stream,c['mode'],cost)


def single(out,previous,key,cache,model):
    name,cost=CASES[key]
    c=matrix()[name]
    event=decision(c,cost)
    us=c['us']
    fixed=archived(previous,reference(c))
    saved=archived(previous,c)
    if not read(fixed/'audit.json')['passed']:
        raise ValueError('Unverified source')
    baseline=arrays(fixed)
    np.testing.assert_array_equal(model.base[0],baseline[1])
    cut=read(fixed/'result.json')['phase_start']['lower']
    wait=(event['apply'] or 0)//1000
    if event['apply'] is not None:
        model.prepare(out/'models',wait)
    dest=out/'physical'/key
    dest.mkdir(parents=True,exist_ok=False)
    timing={}
    expected=None
    if event['apply'] is not None:
        available=baseline[0][:cut+event['decision']//us]
        expected=window(available,cut,us,event)

    def respond(history):
        np.testing.assert_array_equal(history,expected)
        timing['start']=perf_counter_ns()
        return feedback(history,c,event)

    def local(xy,ms):
        path=model.solve(xy,ms)
        elapsed=(perf_counter_ns()-timing.pop('start'))/1e6
        timing['feedback_and_plan_ms']=elapsed
        if cost and elapsed>cost/1000:
            timing['missed']=True
            return model.base
        return path

    options={}
    if expected is not None:
        options=dict(lower_wait_ms=wait,observation_age_ms=wait-event['stamp']//1000,
                     lower_controller=respond,lower_solver=local)
    path=simulate(dest,dict(c,id=key),cache,**options)
    geo=check(path)
    r=read(path/'result.json')
    rec,_=inspect(path)
    trial=arrays(path)
    if expected is None or timing.get('missed'):
        xy=(0.,0.)
        verify_prefix(baseline,trial,len(baseline[0]),5000//us)
    else:
        xy,meta=feedback(expected,c,event)
        if meta!=r['lower_sensor'] or list(xy)!=[r['lower_x_mm'],r['lower_y_mm']]:
            raise ValueError('Observation mismatch')
        verify_prefix(baseline,trial,cut+event['apply']//us,5000//us)
        np.testing.assert_array_equal(trial[1],model.solve(xy,wait)[0])
    ref=read(saved/'result.json')
    if not cost:
        if list(xy)!=[ref['lower_x_mm'],ref['lower_y_mm']]:
            raise ValueError('Reference command changed')
        q=arrays(saved)[1]
    else:
        q=original(c['shift'],wait,xy)[0]
    np.testing.assert_array_equal(trial[1][:,11:],q[:,11:])
    np.testing.assert_array_equal(trial[2],baseline[2])
    np.testing.assert_array_equal(trial[3],baseline[3])
    old=inspect(saved)[0]
    xyz=trial[0][-1,3:6]
    if abs(np.linalg.norm(xyz[:2]-[21,-32])-rec['error_mm'])>1e-9:
        raise ValueError('Bad landing metric')
    delta=np.linalg.norm(np.array(ref['end_mm'][:2])-xyz[:2])
    status=dict(id=key,source=name,cost_us=cost,folder=path.name,event=event,wall=timing,
                fallback='wall_timeout' if timing.get('missed') else event['fallback'],
                command_mm=xy,matched=not cost,old_mm=old['error_mm'],old_pass=old['qualified'],
                error_mm=rec['error_mm'],passed=rec['qualified'],failure=rec['failure'],xy_mm=xyz[:2],
                delta_mm=delta,max_dq_rad=np.max(abs(q-trial[1])),geometry=geo['passed'],
                gap_mm=geo['arm_gap_mm'],axis_mm=geo['max_rcm_mm'],fixture_mm=geo['fixture_gap_mm'],
                ratio=min(geo['ratios']),held=bool(np.all(trial[0][r['phase_start']['lift']:r['release_index'],0]==2)),
                stable=rec['stable'],overlap=rec['max_overlap_mm'],samples=geo['samples'],
                steps=r['steps'],original_sha=digest(saved/'physics.npz'),physics_sha=digest(path/'physics.npz'))
    dump(dest/'index.json',status)
    print('VERIFIED',key,rec['error_mm'],rec['failure'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('previous',type=Path)
    ap.add_argument('keys',nargs='+',choices=CASES)
    args=ap.parse_args()
    cache={}
    model=None
    for key in args.keys:
        shift=matrix()[CASES[key][0]]['shift']
        if model is None or shift!=model.shift:
            model=LocalPlan(shift)
            cache.clear()
        single(args.out.resolve(),args.previous.resolve(),key,cache,model)

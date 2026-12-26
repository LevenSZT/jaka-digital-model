"""Independently reconstruct accepted commands, rejected candidates and rest windows."""
import argparse
from pathlib import Path
import numpy as np
from station import locate
from station_cases import PRESETS, read, digest, dump, validate
from live import dispatch, planner, Monitor, outcome, RefinedPlan, ProjectedPlan
from fixed import arrays, inspect
from protocol import write_csv
from packets import window
from run_timing import feedback, verify_prefix
from experiments.patch_timing.review import extremes

CASES=('center_P','center_L','center_D','early_P','late_P','loss_P','reorder_P',
       'overrun_P','novel1_P','novel1_L','novel2_P','novel2_L')


def audit(root,key,models,jid='archive',*,standby=None,recovery=None):
    c=PRESETS[key]
    idx,path,log=locate(root,key,jid)
    rec,_=inspect(path)
    info=read(path/'result.json')
    base=arrays(validate(root,c))
    data=arrays(path)
    a,q,ctrl,h=data
    start=info['phase_start']['lower']
    stream,expected=dispatch(c)
    e=log['event']
    wall=log['wall']
    if stream!=log['packets'] or len(a)!=45250 or info['dt']!=.0001:
        raise ValueError('Unknown recording')
    command=(0.,0.)
    if not expected['fallback']:
        poll=expected['poll']
        if not expected['arrival']<=poll or poll>15000:
            raise ValueError('Observation too late')
        hist=window(a[:start+poll//100],start,100,expected)
        cmd,meta=feedback(hist,c,expected)
        if meta!=info['lower_sensor']:
            raise ValueError('Wrong window')
        delay=6000 if c['fault']=='timeout' else 0
        if (wall['injected_us']!=delay or wall['elapsed_ms']<0 or
                abs(wall['feedback_ms']+wall['plan_ms']-wall['elapsed_ms'])>1e-8):
            raise ValueError('Timing mismatch')
        us=(round(wall['elapsed_ms']*1e6)+999)//1000+delay
        tick,reason=outcome(poll,us)
        expected.update(apply=tick,fallback=reason,proposed=list(cmd),
                        complete=poll+us,compute_us=us)
        if tick is not None:
            command=cmd
            if tick>20000 or expected['complete']>tick:
                raise ValueError('Deadline violation')
    activation=expected['apply']
    use_backup=(standby is not None or recovery is not None) and activation is None
    if use_backup:
        if not expected['fallback']:
            raise ValueError('Backup without rejected feedback')
        activation=20000
        expected.update(standby_us=activation)
        if recovery is None:
            command,backup=standby(c['shift'])
        else:
            command,backup,expected['recovery']=recovery(c,stream,a[:start-50],e['recovery'])
    if (e!=expected or list(command)!=idx['correction'] or rec['qualified']!=idx['qualified']
            or idx['error_mm']!=rec['error_mm'] or idx['failure']!=rec['failure']
            or idx['prefix']!=(start+activation//100 if activation is not None else len(a))
            or [info.get('lower_x_mm',0),info.get('lower_y_mm',0)]!=list(command)
            or not rec['geometry'] or not np.isfinite(a).all()):
        raise ValueError('Event audit failed '+key)
    prefix=start+activation//100 if any(command) else len(a)
    verify_prefix(base,data,prefix,50)
    for x,y in zip((ctrl,h,q[:,11:]),(base[2],base[3],base[1][:,11:])):
        np.testing.assert_array_equal(x,y)
    wait=activation//1000 if any(command) else 0
    if use_backup:
        np.testing.assert_array_equal(q,backup[0])
    elif any(command):
        cls=RefinedPlan if c['policy']=='D' else ProjectedPlan
        name=cls,c['shift']
        if name not in models:
            models[name]=cls(c['shift'])
        model=models[name]
        model.prepare(root/'models',wait)
        chosen=planner(model,c['policy'],command,wait)
        np.testing.assert_array_equal(q,chosen[0])
    m=Monitor()
    release=info['release_index']
    for j in range(release,len(a),50):
        m.update(j//50+1,'release' if j==release else 'later',a[j:j+50])
    if m.trace!=log['rest'] or m.rest.ready!=rec['stable'] or m.rest.revocations!=idx['revoked']:
        raise ValueError('Rest mismatch')
    spec=extremes(q,h,info,command,wait//5)
    if spec['tcp_error_mm']>.001 or spec['min_margin_deg']<0 or spec['speed_ratio']>1:
        raise ValueError('Motion failed')
    geo=read(path/'audit.json')
    return dict(case=key,job=jid,arrival_us=e['arrival'],poll_us=e['poll'],elapsed_ms=wall.get('elapsed_ms'),
                injected_us=wall.get('injected_us'),scheduled_us=activation,
                action=e['fallback'] or ('corrected' if any(command) else 'zero'),
                x_cmd_mm=command[0],y_cmd_mm=command[1],verified_prefix=prefix,
                slip_mm_s=info.get('lower_sensor',{}).get('slip_mm_s'),
                error_mm=rec['error_mm'],passed=rec['qualified'],failure=rec['failure'],
                stable100=rec['stable'],revocations=rec['revoked'],gap_mm=geo['arm_gap_mm'],
                fixture_mm=geo['fixture_gap_mm'],axis_mm=geo['max_rcm_mm'],
                min_ratio=min(geo['ratios']),samples=geo['samples'],steps=len(a),**spec)


def verify(root):
    models={}
    records=[audit(root,key,models) for key in CASES]
    for job in sorted((root/'browser').glob('*/done.json')):
        record=read(job)
        records.append(audit(root,record['key'],models,job.parent.name))
    write_csv(root/'measurements.csv',records)
    rejected=[r for r in records if r['action'] not in ('corrected','zero')]
    result=dict(cases=len(CASES),browser_runs=len(records)-len(CASES),
        steps=sum(r['steps'] for r in records),samples=sum(r['samples'] for r in records),
        min_gap_mm=min(r['gap_mm'] for r in records),min_fixture_mm=min(r['fixture_mm'] for r in records),
        max_axis_mm=max(r['axis_mm'] for r in records),min_ratio=min(r['min_ratio'] for r in records),
        fallback_count=len(rejected),fallback_matches=sum(r['verified_prefix']==45250 for r in rejected))
    dump(root/'summary.json',result)
    print(result)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    verify(ap.parse_args().root.resolve())

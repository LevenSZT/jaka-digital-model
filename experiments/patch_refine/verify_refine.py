"""Check evidence from the three archives, including the physical intervention boundaries."""
from pathlib import Path
import argparse
from refine import LocalPlan, RefinedPlan, WINDOWS, original
from run_refine import MATCHED, EXTRA
from physical import archived, decision, reference
from run_timing import arrays, feedback, verify_prefix
from packets import window
from protocol import matrix, digest, read, inspect, write_csv, dump
from experiments.patch_timing.review import extremes
import numpy as np


def locate(root,key):
    parent=root/'physical'/key
    info=read(parent/'index.json')
    path=parent/info['folder']
    if info['id']!=key or info['physics_sha']!=digest(path/'physics.npz'):
        raise ValueError('Changed trial '+key)
    return info,path


def compare(out,archive,previous):
    counts=[]
    for folder,checks in [(previous,read(previous/'manifest.json')['files']),
                          (archive,read(archive/'manifest.json'))]:
        for name,sha in checks.items():
            if digest(folder/name)!=sha:
                raise ValueError('Archived file changed '+name)
        counts.append(len(checks))
    records=[]
    models={}
    for phase,key in [('replica','slow_B')]+[(p,'slow_B') for p in WINDOWS[:-1]]+[
            ('contact',k) for k in MATCHED+EXTRA]:
        c=matrix()[key]
        event=decision(c,0)
        us=c['us']
        ms=event['apply']//1000
        if c['shift'] not in models:
            models[c['shift']]=RefinedPlan(c['shift'])
        model=models[c['shift']]
        model.prepare(previous/'models',ms)
        idx,path=locate(out/phase,key)
        full=archived(archive,c)
        baseline=arrays(archived(archive,reference(c)))
        old=arrays(full)
        data=arrays(path)
        r=read(path/'result.json')
        cut=r['phase_start']['lower']
        history=window(data[0][:cut+event['decision']//us],cut,us,event)
        xy,signal=feedback(history,c,event)
        if (signal!=r['lower_sensor'] or list(xy)!=idx['command_mm'] or idx['event']!=event
                or ms>20 or idx['fallback'] or idx['original_sha']!=digest(full/'physics.npz')):
            raise ValueError('Not a matched observation')
        verify_prefix(baseline,data,cut+event['apply']//us,5000//us)
        coarse=LocalPlan.solve(model,xy,ms)
        plan=coarse if phase=='replica' else model.solve(xy,ms,phase)
        ref=original(c['shift'],ms,xy)
        np.testing.assert_array_equal(ref[0],old[1])
        for k,j in [(1,0),(2,3),(3,4)]:
            np.testing.assert_array_equal(data[k],plan[j])
        np.testing.assert_array_equal(data[1][:,11:],old[1][:,11:])
        rec,_=inspect(path)
        prev,_=inspect(full)
        geo=read(path/'audit.json')
        if not geo['passed'] or rec['qualified']!=idx['passed'] or prev['qualified']!=idx['old_pass']:
            raise ValueError('Audit mismatch')
        extra=extremes(data[1],data[3],r,xy,ms//5)
        if extra['tcp_error_mm']>.001 or extra['speed_ratio']>1 or extra['min_margin_deg']<0:
            raise ValueError('Path check')
        local=None
        if key in MATCHED:
            local,folder=locate(previous,key)
            trace=arrays(folder)
            np.testing.assert_array_equal(trace[1],coarse[0])
            if phase=='replica':
                for x,y in zip(data,trace):
                    np.testing.assert_array_equal(x,y)
            else:
                a,b=model.span(ms,phase)
                for k in (0,1):
                    np.testing.assert_array_equal(plan[k][:a],coarse[k][:a])
                    np.testing.assert_array_equal(plan[k][b:],coarse[k][b:])
                verify_prefix(trace,data,(a-1)*(5000//us),5000//us)
        s=r['phase_start']
        delta=np.linalg.norm(data[0][:,3:6]-old[0][:,3:6],axis=1)
        def first(col):
            j=np.flatnonzero(data[0][:,col]!=old[0][:,col])
            return round((int(j[0])-cut)*us/1000,5) if j.size else None
        dq=data[1]-old[1]
        active=slice(model.cut+ms//5+1,model.active+1)
        changed=np.flatnonzero(np.any(data[0]!=old[0],axis=1))
        until_return=model.active*(5000//us)
        if phase=='contact' and changed.size and changed[0]<until_return:
            raise ValueError('Unexpected difference before return: '+key)
        records.append(dict(case=key,window=phase,n=c['n'],step_us=us,wait_ms=ms,
            full_mm=prev['error_mm'],full_ok=prev['qualified'],
            local_mm=local['error_mm'] if local else None,local_ok=local['passed'] if local else None,
            measured_mm=rec['error_mm'],passed=rec['qualified'],failure=rec['failure'],
            pre_open_mm=delta[s['release']-1],pre_withdraw_mm=delta[s['withdraw']-1],
            peak_mm=delta.max(),final_gap_mm=np.linalg.norm(data[0][-1,3:5]-old[0][-1,3:5]),
            jaw_ms=first(0),plate_ms=first(7),max_dq_rad=np.max(abs(dq[active])),
            speed_delta_rad_s=np.max(abs(np.diff(dq,axis=0)))/.005,
            physics_identical=not bool(changed.size),steps=r['steps'],poses=geo['samples'],
            same_before_return=not changed.size or int(changed[0])>=until_return,
            first_change_ms=round((int(changed[0])-cut)*us/1000,5) if changed.size else None,
            changed_columns=np.flatnonzero(np.any(data[0]!=old[0],axis=0)).tolist(),
            gap_mm=geo['arm_gap_mm'],fixture_mm=geo['fixture_gap_mm'],ratio=min(geo['ratios']),
            axis_mm=geo['max_rcm_mm'],**extra))
    write_csv(out/'measurements.csv',records)
    main=[row for row in records if row['window']=='contact' and row['case'] in MATCHED]
    if len(main)!=8 or len(records)!=14:
        raise ValueError('Missing cases')
    summary=dict(verified_archives=counts,total=len(records),paired=len(main),
                 full=sum(bool(v['full_ok']) for v in main),local=sum(bool(v['local_ok']) for v in main),
                 refined=sum(bool(v['passed']) for v in main),
                 regressions=[v['case'] for v in main if v['full_ok'] and not v['passed']],
                 same_before_return=[v['case'] for v in records if v['same_before_return']],
                 exact_physics=[v['case'] for v in records if v['physics_identical']],
                 steps=sum(v['steps'] for v in records),samples=sum(v['poses'] for v in records),
                 min_gap_mm=min(v['gap_mm'] for v in records),min_fixture_mm=min(v['fixture_mm'] for v in records),
                 max_axis_mm=max(v['axis_mm'] for v in records),min_ratio=min(v['ratio'] for v in records),
                 max_speed=max(v['speed_ratio'] for v in records),max_tcp_mm=max(v['tcp_error_mm'] for v in records))
    dump(out/'summary.json',summary)
    print(summary)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('out','archive','previous'):
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    compare(a.out,a.archive,a.previous)

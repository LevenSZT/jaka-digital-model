"""Warm CPU timing, plus a causal deadline replay. Does not drive the robot."""
import argparse
import tempfile
import shutil
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from refine import RefinedPlan, LocalPlan, original
from physical import archived, decision
from adaptive import check
from compare import timing, validate
from packets import window, schedule, packets
from run_timing import arrays, feedback
from protocol import matrix, rows, read, dump, write_csv


def assess(out,archive,previous):
    models={}
    latencies=[]
    accuracy=[]
    methods=('full','local','contact','lower')
    for r in rows(archive/'runs.csv'):
        if not float(r['cx_mm']) and not float(r['cy_mm']):
            continue
        key=r['id']
        c=matrix()[key]
        shift=c['shift']
        if shift not in models:
            models[shift]=RefinedPlan(shift)
        m=models[shift]
        evt=decision(c,0)
        wait=evt['apply']//1000
        m.prepare(previous/'models',wait)
        folder=archived(archive,c)
        data,old,ctrl,h=arrays(folder)
        cut=read(folder/'result.json')['phase_start']['lower']
        samples=data[:cut+evt['decision']//c['us']]
        history=window(samples,cut,c['us'],evt)
        xy=feedback(history,c,evt)[0]
        if xy!=(float(r['cx_mm']),float(r['cy_mm'])):
            raise ValueError('Changed signal')
        def compute(method,cmd):
            if method=='full':
                return original(shift,wait,cmd)
            if method=='local':
                return LocalPlan.solve(m,cmd,wait)
            return m.solve(cmd,wait,method)
        plans={name:compute(name,xy) for name in methods}
        full=plans['full']
        np.testing.assert_array_equal(full[0],old)
        np.testing.assert_array_equal(full[3],ctrl)
        np.testing.assert_array_equal(full[4],h)
        for name in methods[1:]:
            metrics=validate(plans[name],full,m,wait)
            a,b=m.span(wait,'contact')
            dq=plans[name][0]-old
            accuracy.append(dict(case=key,method=name,wait_ms=wait,**metrics,
                contact_rad=np.max(abs(dq[a:b])),contact_exact=np.array_equal(old[a:b],plans[name][0][a:b]),
                speed_diff_rad_s=np.max(abs(np.diff(dq,axis=0)))/.005))
        stream=packets(c)
        for i in range(len(methods)):
            for name in methods[i:]+methods[:i]:
                t0=perf_counter_ns()
                packet=schedule(stream,c['mode'],0)
                hist=window(samples,cut,c['us'],packet)
                t1=perf_counter_ns()
                u,_=feedback(hist,c,packet)
                t2=perf_counter_ns()
                plan=compute(name,u)
                t3=perf_counter_ns()
                np.testing.assert_array_equal(plan[0],plans[name][0])
                if packet!=evt:
                    raise ValueError('Nonreproducible decision')
                # An offline feasibility bound, not a delayed re-execution. A later
                # application would need a new plan with that tick and a new audit.
                estimated=schedule(stream,c['mode'],int((t3-t0+999)//1000))
                latencies.append(dict(case=key,repeat=i,method=name,decision_us=evt['decision'],
                    original_apply_us=evt['apply'],earliest_tick_us=estimated['apply'],
                    same_tick=estimated['apply']==evt['apply'],blocked=bool(estimated['fallback']),
                    schedule_ms=(t1-t0)*1e-6,feedback_ms=(t2-t1)*1e-6,plan_ms=(t3-t2)*1e-6,
                    combined_ms=(t3-t1)*1e-6,total_ms=(t3-t0)*1e-6))
    if len(accuracy)!=54:
        raise ValueError('Wrong case count')
    summary={}
    for name in methods:
        subset=[row for row in latencies if row['method']==name]
        summary[name]=dict(timing([r['combined_ms'] for r in subset]),
            including_schedule=timing([r['total_ms'] for r in subset]),
            missed_deadline=sum(r['blocked'] for r in subset),
            same_tick=sum(r['same_tick'] for r in subset))
    write_csv(out/'timing.csv',latencies)
    write_csv(out/'accuracy.csv',accuracy)
    dump(out/'timing.json',summary)
    print(summary)


def audit_cost(out):
    """Run the post-hoc CAD and collision audit only on disposable copies."""
    records=[]
    for phase in ('replica','lower','contact'):
        parent=out/phase/'physical'/'slow_B'
        trial=parent/read(parent/'index.json')['folder']
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            folder=Path(tmp)/trial.name
            shutil.copytree(trial,folder)
            start=perf_counter_ns()
            geo=check(folder)
            seconds=(perf_counter_ns()-start)*1e-9
            if not geo['passed'] or geo!=read(trial/'audit.json'):
                raise ValueError('Nonreproducible geometry audit')
            records.append(dict(window=phase,samples=geo['samples'],elapsed_s=seconds))
    write_csv(out/'audit_cost.csv',records)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('out','archive','previous'):
        ap.add_argument(name,type=Path)
    ap.add_argument('--audit-only',action='store_true')
    args=ap.parse_args()
    if args.audit_only:
        audit_cost(args.out)
    else:
        assess(args.out,args.archive,args.previous)

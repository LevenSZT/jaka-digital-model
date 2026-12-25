"""Warm replay plus out-of-sample kinematic probes, not physical acceptance."""
import argparse
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from projected import ProjectedPlan, RefinedPlan, LocalPlan
from incremental import original, SPAN, TICKS
from fixed import arrays, read, matrix, dump
from physical import archived, decision
from run_timing import feedback
from packets import schedule, packets, window
from compare import timing, validate
from protocol import rows, write_csv


def residual_max(m,plan,cmd,wait):
    k=wait//5
    x=plan[0][m.cut+k+1:m.stop+1,:11]
    target=m.target[k:]+m.ramp[wait][k+1:m.n+1,None]*(m.direction@cmd)
    r=m.residual(*m.chain.pose(x),target)
    return float(abs(r).max())


def benchmark(out,archive,models):
    out.mkdir(parents=True,exist_ok=True)
    methods=('local','lower','projected')
    solvers={}
    data=[]
    metrics=[]
    records=[r for r in rows(archive/'runs.csv') if float(r['cx_mm']) or float(r['cy_mm'])]
    if len(records)!=18:
        raise ValueError('Unknown archive')
    for record in records:
        key=record['id']
        c=matrix()[key]
        shift=c['shift']
        if shift not in solvers:
            solvers[shift]=ProjectedPlan(shift),RefinedPlan(shift)
        m,ref=solvers[shift]
        event=decision(c,0)
        stream=packets(c)
        wait=event['apply']//1000
        for planner in (m,ref):
            planner.prepare(models,wait)
        path=archived(archive,c)
        a,old,_,_=arrays(path)
        cut=read(path/'result.json')['phase_start']['lower']
        samples=a[:cut+event['decision']//c['us']]
        hist=window(samples,cut,c['us'],event)
        xy=feedback(hist,c,event)[0]
        if xy!=(float(record['cx_mm']),float(record['cy_mm'])):
            raise ValueError('Modified sensor command')
        functions={'local':lambda u:LocalPlan.solve(m,u,wait),
                   'lower':lambda u:ref.solve(u,wait,'lower'),
                   'projected':lambda u:m.solve(u,wait)}
        expected={name:fn(xy) for name,fn in functions.items()}
        full=original(shift,wait,xy)
        np.testing.assert_array_equal(old,full[0])
        metrics.append(dict(case=key,tick_ms=wait,uncorrected=residual_max(m,expected['local'],xy,wait),
            corrected=residual_max(m,expected['projected'],xy,wait),
            **validate(expected['projected'],full,m,wait)))
        for repeat in range(6):
            index=repeat%len(methods)
            for name in methods[index:]+methods[:index]:
                start=perf_counter_ns()
                ev=schedule(stream,c['mode'],0)
                observed=window(samples,cut,c['us'],ev)
                t=perf_counter_ns()
                cmd=feedback(observed,c,ev)[0]
                mid=perf_counter_ns()
                plan=functions[name](cmd)
                end=perf_counter_ns()
                np.testing.assert_array_equal(plan[0],expected[name][0])
                if ev!=event or cmd!=xy:
                    raise ValueError('Changed replay')
                delayed=schedule(stream,c['mode'],int((end-start+999)//1000))
                data.append(dict(case=key,method=name,repeat=repeat,plan_ms=(end-mid)*1e-6,
                    combined_ms=(end-t)*1e-6,total_ms=(end-start)*1e-6,
                    predicted_tick_us=delayed['apply'],miss=bool(delayed['fallback']),
                    same_tick=event['apply']==delayed['apply']))
    rng=np.random.default_rng(2701)
    m=solvers[1.1][0]
    for i in range(40):
        wait=TICKS[i%len(TICKS)]
        xy=tuple(-rng.random(2)*SPAN)
        m.prepare(models,wait)
        coarse=LocalPlan.solve(m,xy,wait)
        plan=m.solve(xy,wait)
        metrics.append(dict(case='probe_'+str(i),tick_ms=wait,uncorrected=residual_max(m,coarse,xy,wait),
            corrected=residual_max(m,plan,xy,wait),
            **validate(plan,original(m.shift,wait,xy),m,wait)))
    summary={}
    for name in methods:
        a=[r for r in data if r['method']==name]
        summary[name]=dict(**timing([r['combined_ms'] for r in a]),
            with_schedule=timing([r['total_ms'] for r in a]),late=sum(r['miss'] for r in a),
            same_tick=sum(r['same_tick'] for r in a))
    summary['accuracy']=dict(checked=len(metrics),improved=sum(r['corrected']<r['uncorrected'] for r in metrics),
        **{k:max(r[k] for r in metrics) for k in ['corrected','uncorrected','max_joint_rad','max_tcp_mm']})
    write_csv(out/'performance.csv',data)
    write_csv(out/'accuracy.csv',metrics)
    dump(out/'speed.json',summary)
    print(summary)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('out','archive','models'):
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    benchmark(a.out,a.archive,a.models)

"""Paired planning benchmarks with reconstructed, causal packets. No hardware."""
import argparse
import platform
from time import perf_counter_ns
from pathlib import Path
import numpy as np

from incremental import LocalPlan, original, DEGREE, TICKS, HERE
from physical import archived, decision
from run_timing import feedback, arrays
from protocol import read, rows, dump, digest, matrix, write_csv, ROOT
from packets import window

SEED=2501


def validate(plan, reference, model, wait):
    q,w,n,c,h=plan
    old,pose,n0,c0,h0=reference
    if n!=n0 or not np.isfinite(w).all():
        raise ValueError('Invalid schedule')
    np.testing.assert_array_equal(c,c0)
    np.testing.assert_array_equal(h,h0)
    np.testing.assert_array_equal(q[:,11:],old[:,11:])
    end=model.cut+wait//5+1
    for i in (0,1):
        np.testing.assert_array_equal(plan[i][:end],model.base[i][:end])
        np.testing.assert_array_equal(plan[i][model.end:],model.base[i][model.end:])
    tcp,_,_=model.chain.pose(q[:,:11])
    target,_,_=model.chain.pose(old[:,:11])
    metrics=dict(max_joint_rad=float(np.max(abs(q-old))),
                 max_tcp_mm=float(np.max(np.linalg.norm(tcp-target,axis=1))*1000),
                 max_wrist_mm=float(np.max(np.linalg.norm(w[:,:3,3]-pose[:,:3,3],axis=1))*1000),
                 max_orientation_fro=float(np.max(np.linalg.norm(w[:,:3,:3]-pose[:,:3,:3],axis=(1,2)))))
    if metrics['max_tcp_mm']>.001 or metrics['max_joint_rad']>.0001:
        raise ValueError(metrics)
    return metrics


def timing(values):
    a=np.array(values)
    return dict(n=len(a),median_ms=np.median(a),p95_ms=np.percentile(a,95),max_ms=a.max(),
                above_5ms=int(sum(a>5)))


def benchmark(out,prev):
    specs=matrix()
    models={}
    for shift,waits in [(1.1,TICKS),(.95,[15]),(1.15,[15])]:
        m=models[shift]=LocalPlan(shift)
        for wait in waits:
            m.prepare(out/'models',wait)
    summary=[]
    perf=[]
    for r in rows(prev/'runs.csv'):
        if not float(r['cx_mm']) and not float(r['cy_mm']):
            continue
        key=r['id']
        c=specs[key]
        m=models[c['shift']]
        e=decision(c,0)
        wait=e['apply']//1000
        path=archived(prev,c)
        a,q,ctrl,h=arrays(path)
        cut=read(path/'result.json')['phase_start']['lower']
        hist=window(a[:cut+e['decision']//c['us']],cut,c['us'],e)
        xy=feedback(hist,c,e)[0]
        if xy!=(float(r['cx_mm']),float(r['cy_mm'])):
            raise ValueError(key)
        full=original(c['shift'],wait,xy)
        np.testing.assert_array_equal(full[0],q)
        np.testing.assert_array_equal(full[3],ctrl)
        np.testing.assert_array_equal(full[4],h)
        plan=m.solve(xy,wait)
        metrics=validate(plan,full,m,wait)
        summary.append(dict(case=key,shift=c['shift'],wait_ms=wait,x=xy[0],y=xy[1],**metrics))
        # One pre-warm of each above. Alternate the ordering between blocks.
        for repeat in range(3):
            methods=['full']+['incremental']*8
            for kind in (methods if repeat%2==0 else methods[::-1]):
                t=perf_counter_ns()
                u,_=feedback(hist,c,e)
                mid=perf_counter_ns()
                got=original(c['shift'],wait,u) if kind=='full' else m.solve(u,wait)
                end=perf_counter_ns()
                perf.append(dict(case=key,method=kind,feedback_ms=(mid-t)*1e-6,
                                 plan_ms=(end-mid)*1e-6,total_ms=(end-t)*1e-6))
                np.testing.assert_array_equal(got[0],(full if kind=='full' else plan)[0])
    if len(summary)!=18:
        raise ValueError('Unexpected archive')
    rng=np.random.default_rng(SEED)
    for i in range(25):
        wait=TICKS[i%5]
        xy=-rng.uniform(size=2)*[3.5,2.8]
        m=models[1.1]
        metrics=validate(m.solve(xy,wait),original(1.1,wait,xy),m,wait)
        summary.append(dict(case=f'probe_{i}',shift=1.1,wait_ms=wait,x=xy[0],y=xy[1],**metrics))
    write_csv(out/'accuracy.csv',summary)
    write_csv(out/'latency.csv',perf)
    stats={name:timing([v['total_ms'] for v in perf if v['method']==name])
           for name in ['full','incremental']}
    stats['speedup']=stats['full']['median_ms']/stats['incremental']['median_ms']
    stats['maxima']={k:max(float(r[k]) for r in summary) for k in metrics}
    stats['seed']=SEED
    stats['grid_degree']=DEGREE
    stats['python']=platform.python_version()
    stats['prep_seconds']={}
    for f in (out/'models').glob('*.npz'):
        with np.load(f) as a:
            stats['prep_seconds'][f.name]=float(a['seconds'])
    dump(out/'benchmark.json',stats)
    print(stats)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('previous',type=Path)
    args=p.parse_args()
    benchmark(args.out.resolve(),args.previous.resolve())

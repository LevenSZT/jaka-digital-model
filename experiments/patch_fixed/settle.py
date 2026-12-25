"""Additional observation only. The failed original endpoint is retained."""
from pathlib import Path
import argparse
import os
import numpy as np
from fixed import frozen, read, arrays, check, dump, digest
from release import extend, p
from stability import events


def run(out,previous,models):
    path,c,xy,plan=frozen(previous,models,'rest9')
    info=read(path/'result.json')
    old=arrays(path)
    longer=extend(plan)
    dest=out/'rest_extension'
    dest.mkdir(exist_ok=False)
    trace=[]
    cwd=Path.cwd()
    try:
        os.chdir(dest)
        r,frames,q,h=p.study.trial('C7','old',c['us']/1e6,c['mu'],.418,{},
            trajectory=longer,edge=12+c['shift'],branch='lower',observe=trace.append,
            flex_n=c['n'],history_ms=40)
    finally:
        os.chdir(cwd)
    raw=trace[0]
    for a,b in zip(old,(raw,q,longer[3],h)):
        np.testing.assert_array_equal(a,b[:len(a)])
    np.testing.assert_array_equal(q[len(old[1]):],np.repeat(q[-1:],100,axis=0))
    if info['checks']['resting'] or len(raw)!=info['steps']+5000:
        raise ValueError('Wrong diagnostic or duration')
    r.update(pickup_shift_mm=c['shift'],target_mm=info['target_mm'],mesh=c['n'],
             profile='diagnostic_500ms',lower_x_mm=xy[0],lower_y_mm=xy[1],
             within_5mm=bool(r['final_offset_mm']<=5))
    np.savez(dest/'path.npz',Q=q,H=h)
    np.savez_compressed(dest/'physics.npz',rows=raw,controls=longer[3])
    dump(dest/'frames.json',frames)
    dump(dest/'result.json',r)
    geo=check(dest)
    if not geo['passed']:
        raise ValueError('Extended geometry failed')
    stats=events(dict(info,extended=True),raw[info['release_index']-300:])
    stats.update(original_qualified=False,additional_ms=500,original_error_mm=info['final_offset_mm'],
        diagnostic_error_mm=r['final_offset_mm'],end_span_mm=np.ptp(raw[-500:,3:6],axis=0),
        verified_prefix_steps=info['steps'],physics_sha=digest(dest/'physics.npz'))
    dump(dest/'diagnostic.json',stats)
    print(stats)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('out','previous','models'):
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    run(a.out.resolve(),a.previous.resolve(),a.models.resolve())

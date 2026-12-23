"""Paired verification against a frozen reference or an in-batch fixed control."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from feedback import p, command
from report import read, measure, summary


def reference(root,previous,r):
    arm,us,mu,shift=(r[k] for k in ('arm','us','mu','shift'))
    fixed=root/p.folder(arm,us,mu,shift,'fixed')
    if fixed.is_dir():
        return fixed
    profile='openY' if mu==.65 else 'across' if shift==1.5 else 'arc'
    return previous/p.folder(arm,us,mu,shift,profile)


def compare(new,old):
    r,b=measure(new),measure(old)
    if any(r[k]!=b[k] for k in ('arm','us','mu','shift')):
        raise ValueError('Parameters differ')
    if r['geometry']=='' or b['geometry']=='':
        raise ValueError('Missing geometry audit')
    a=read(new/'result.json')
    ref=read(old/'result.json')
    if a['params']!=ref['params'] or a['angle']!=ref['angle']:
        raise ValueError('Different grasp settings')
    f,g=[read(path/'frames.json') for path in (new,old)]
    n=next(i for i,v in enumerate(f) if v['phase']=='release')
    if f[:n]!=g[:n] or g[n]['phase']!='release':
        raise ValueError(f'Physical histories differ for {new.name}')
    with np.load(new/'path.npz') as x,np.load(old/'path.npz') as y:
        if not np.array_equal(x['Q'][:n+1],y['Q'][:n+1]) or not np.array_equal(x['H'],y['H']):
            raise ValueError('Initial paths differ')
    s=a['sensor']
    if s['samples']*r['us']!=20000 or not np.allclose(
            s['error_before_mm'],np.array(f[n-1]['row'][3:5])-p.TARGET,rtol=0,atol=1e-9):
        raise ValueError('Measurement mismatch')
    dx,dy=a['command_mm']
    if (dx,dy)!=command(r['profile'],s,None,r['shift']):
        raise ValueError('Action mismatch')
    return dict(id=new.name,baseline=old.name,base_mm=b['error_mm'],new_mm=r['error_mm'],
                improvement_mm=b['error_mm']-r['error_mm'],base_pass=b['qualified'],
                new_pass=r['qualified'],failure=r['failure'],base_failure=b['failure'],
                mode=s['mode'],force_N=sum(s['normal_N']),slip_mm_s=s['slip_mm_s'],
                x_before_mm=s['error_before_mm'][0],y_before_mm=s['error_before_mm'][1],
                dx_mm=dx,dy_mm=dy,matched_frames=n)


def evaluate(root,previous):
    summary(root)
    pairs=[]
    for f in sorted(root.glob('*/result.json')):
        r=measure(f.parent)
        if r['profile']=='fixed':
            continue
        pairs.append(compare(f.parent,reference(root,previous,r)))
    with (root/'pairs.csv').open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,fieldnames=pairs[0])
        w.writeheader()
        w.writerows(pairs)
    for r in pairs:
        print(r['id'],round(r['base_mm'],3),round(r['new_mm'],3),r['failure'])
    return pairs


if __name__=='__main__':
    evaluate(Path(sys.argv[1]),Path(sys.argv[2]))

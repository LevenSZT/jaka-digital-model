"""Inspect all physics samples, preserve original decisions, and rank only complete grids."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from release import sense,PROBES,fb
from report import read,measure
from stability import events

CORE=('y6.95','y7.00','y7.05')
GRID={(arm,us) for arm in ('C7','R7') for us in (100,50,25)}


def save_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def assess(folder):
    r=read(folder/'result.json')
    rec=measure(folder)
    if rec['geometry']=='':
        raise ValueError('Missing audit: '+folder.name)
    us=rec['us']
    with np.load(folder/'trace.npz') as trace:
        a=trace['rows']
    if not np.isfinite(a).all():
        raise ValueError('Invalid physics trace')
    mode=r['profile']
    history=a[:30000//us]
    sensor=sense(history,us,mode if mode in PROBES else 'clean')
    if sensor!=r['sensor']:
        raise ValueError('Sensor selection changed')
    cmd=fb.command('hybrid',sensor,None,rec['shift']) if mode in PROBES else (-1.,-float(mode[1:]))
    if list(cmd)!=r['command_mm']:
        raise ValueError('Unexpected action')
    data=events(r,a)
    if data['plate_ms'] is None and a[0,7]:
        # Lost before the high-rate trace starts. Retain a labelled coarse estimate.
        lower=[v for v in read(folder/'frames.json') if v['phase']=='lower']
        i=next((i for i,v in enumerate(lower) if v['row'][7]),None)
        if i is not None and i>0:
            data.update(plate_ms=(i+1-len(lower))*5,
                        down_mm_s=(lower[i-1]['row'][5]-lower[i]['row'][5])*200,
                        plate_source='frame_5ms')
    data.setdefault('plate_source','physics' if data['plate_ms'] is not None else 'unknown')
    stop=30000//us+r['steps']-r['release_index']
    if not np.allclose(a[stop-1,3:6],r['end_mm'],atol=1e-8,rtol=0):
        raise ValueError('Wrong clock at original end')
    rec.update(mesh=r['mesh'],action=sensor['mode'] if mode in PROBES else 'fixed',
               slip_mm_s=sensor['slip_mm_s'],dx=cmd[0],dy=cmd[1],**data)
    return rec


def rank(rows):
    result=[]
    for mode in CORE:
        block=[r for r in rows if r['profile']==mode and r['mu']==.85 and
               r['mesh']==7 and r['shift']==1.5]
        if len(block)!=len(GRID) or {(r['arm'],r['us']) for r in block}!=GRID:
            raise ValueError('Incomplete sweep '+mode)
        count=sum(r['qualified'] and r['stable_at_end'] for r in block)
        result.append(dict(mode=mode,passed=sum(r['qualified'] for r in block),stable_pass=count,
                           worst_mm=max(r['error_mm'] for r in block),
                           mean_mm=float(np.mean([r['error_mm'] for r in block]))))
    return sorted(result,key=lambda x:(-x['stable_pass'],x['worst_mm'],x['mean_mm']))


def review(root):
    rows=[]
    histories={}
    for path in sorted(root.glob('*/result.json')):
        r=assess(path.parent)
        frames=read(path.parent/'frames.json')
        key=tuple(r[k] for k in ('arm','us','mu','shift','mesh'))
        cut=next(i for i,v in enumerate(frames) if v['phase']=='release')
        history=frames[:cut]
        if histories.setdefault(key,history)!=history:
            raise ValueError('Different histories before opening: '+r['id'])
        rows.append(r)
    save_csv(root/'runs.csv',rows)
    ranks=rank(rows)
    summary=dict(runs=len(rows),histories=len(histories),contact=sum(r['contact'] for r in rows),
                 geometry=sum(r['geometry'] for r in rows),passed=sum(r['qualified'] for r in rows),
                 stable_pass=sum(r['qualified'] and r['stable_at_end'] for r in rows),ranks=ranks)
    print(summary)
    (root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    return rows


if __name__=='__main__':
    review(Path(sys.argv[1]))

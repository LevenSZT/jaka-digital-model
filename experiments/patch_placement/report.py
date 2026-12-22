"""Summarize paired endpoints without treating a dropped patch as a success."""
import csv
import json
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def decision(r,a):
    reasons=[k for k,v in r['checks'].items() if not v]
    if not r['passed'] and not reasons:
        reasons.append('incomplete')
    if not np.isfinite(r['final_offset_mm']) or r['final_offset_mm']>5.:
        reasons.append('target')
    if not a.get('passed'):
        reasons.append('geometry' if a else 'unaudited')
    return ' '.join(reasons)

def measure(folder):
    r=read(folder/'result.json')
    f=read(folder/'frames.json')
    a=read(folder/'audit.json') if (folder/'audit.json').is_file() else {}
    pos=np.array([i['xyz'] for i in f]).mean(axis=1)
    if not np.allclose(pos[0,:2],[21+r['pickup_shift_mm'],0],atol=.01,rtol=0):
        raise ValueError('Unexpected initial position')
    if not (len(f)*.005==round(r['dt']*r['steps'],3) or abs(len(f)*.005-r['dt']*r['steps'])<1e-8):
        raise ValueError('Wrong number of frames')
    if not np.array_equal(r['target_mm'],[21,-32]):
        raise ValueError('Target changed')
    delta=pos[-1,:2]-[21,-32]
    error=r['final_offset_mm']
    if abs(np.linalg.norm(delta)-error)>1e-4:
        raise ValueError('Not the measured endpoint')
    release=next(i for i,v in enumerate(f) if v['phase']=='release')
    free=next((i for i in range(release,len(f)) if f[i]['row'][0]==0),len(f))
    if a and not np.allclose(a['measured_end_mm'],pos[-1,:2],atol=1e-5,rtol=0):
        raise ValueError('Stale geometry record')
    reason=decision(r,a)
    return dict(id=folder.name,arm=r['arm'],us=round(r['dt']*1e6),mu=r['mu'],
                shift=r['pickup_shift_mm'],profile=r['profile'],contact=r['passed'],
                failure=reason,
                geometry=a.get('passed',''),qualified=not reason,
                x_mm=pos[-1,0],y_mm=pos[-1,1],error_mm=error,
                transfer_dual=r['phase']['transfer']['dual'],lower_dual=r['phase']['lower']['dual'],
                after_open_ms=r['post_open_contact_ms'],
                retouch_frames=sum(g['row'][0]>0 for g in f[free+1:]),
                pre_release_mm=np.linalg.norm(pos[release-1,:2]-[21,-32]),
                travel_after_release_mm=np.linalg.norm(pos[-1,:2]-pos[release-1,:2]),
                peak_strain=r['peak_strain'],max_overlap_mm=r['peak_overlap_mm'],
                gap_mm=a.get('arm_gap_mm',''),fixture_mm=a.get('fixture_gap_mm',''),
                max_rcm_mm=a.get('max_rcm_mm',''),speed=a.get('speed_fraction',''),
                min_ratio=min(a.get('ratios',[''])),hinge_mm=a.get('max_hinge_mm',''))

def summary(root):
    rows=[measure(p.parent) for p in sorted(root.glob('*/result.json'))]
    if not rows:
        raise ValueError('No complete runs')
    with (root/'runs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    groups=defaultdict(list)
    for r in rows:
        groups[(r['arm'],r['mu'],r['shift'],r['profile'])].append(r)
    totals={}
    for k,rs in groups.items():
        if {r['us'] for r in rs}!={100,50,25}: continue
        xy=np.asarray([[r['x_mm'],r['y_mm']] for r in rs])
        e=[r['error_mm'] for r in rs]
        totals[str(k)]=dict(max_mm=max(e),range_mm=max(e)-min(e),
            max_endpoint_delta_mm=np.linalg.norm(xy[:,None]-xy[None,:],axis=2).max(),
            contact_pass=all(r['contact'] for r in rs),
            all_qualified=all(r['qualified'] for r in rs))
    counts=dict(runs=len(rows),contact=sum(r['contact'] for r in rows),
                audited=sum(r['geometry']!='' for r in rows),passed=sum(r['qualified'] for r in rows))
    (root/'summary.json').write_text(json.dumps(dict(counts=counts,groups=totals),indent=2))
    print(counts)
if __name__=='__main__':
    summary(Path(sys.argv[1]))

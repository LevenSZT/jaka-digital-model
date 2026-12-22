"""Read completed run folders. Audit selected joint paths independently."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

LABELS = dict(base='基线',short='仅缩短下放',low='仅降低高度',old='第15阶段',
              up='仅增加回升',flat='低位原地开钳',quick='快速开钳',slow='慢速开钳')
def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def check(path):
    from study import audit
    from verify import verify
    errors=verify(path)
    result=audit(path)
    result['max_hinge_mm']=max(errors)
    (path/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))

def measure(p):
    a=read(p/'result.json')
    f=read(p/'frames.json')
    t=np.array([i['t'] for i in f])
    if len(t)*.005 != round(a['steps']*a['dt'],3) and abs(len(t)*.005-a['steps']*a['dt'])>1.e-8:
        raise ValueError('Duration mismatch')
    if not np.array_equal(t,5*np.arange(1,len(f)+1)):
        raise ValueError('Missing frames')
    r=np.array([i['row'] for i in f])
    phases=np.array([i['phase'] for i in f])
    release=np.where(phases=='release')[0][0]
    withdraw=np.where(phases=='withdraw')[0][0]
    hold=np.where(phases=='hold')[0][-1]
    # The same material node throughout. In this segment the wrist stays parallel.
    def relative(i):
        pivot=np.array(f[i]['transforms'][0][-3:])
        return np.array(f[i]['xyz'])-pivot
    start=relative(hold)
    node=np.argmin(np.linalg.norm(start-[19,0,0],axis=1))
    delta=relative(release-1)-start
    # Include all contact samples after the first completely detached frame.
    free=np.flatnonzero((np.arange(len(r))>=release)&(r[:,0]==0))
    after=np.arange(len(r))>(free[0] if len(free) else len(r))
    target=np.array([21,-32])
    error=np.linalg.norm(r[:,3:5]-target,axis=1)
    if abs(error[-1]-a['final_offset_mm'])>1e-7:
        raise ValueError('Wrong target or replay')
    geo=read(p/'audit.json') if (p/'audit.json').is_file() else {}
    lower=a['phase']['lower']
    row=dict(id=p.name,arm=a['arm'],us=round(a['dt']*1e6),mu=a['mu'],angle=a['angle'],
             case=a['case'],z=a['params'][0],lower_ms=a['params'][1]*5,rise=a['params'][2],
             open_ms=a['params'][3]*5,contact=a['passed'],geometry=geo.get('passed',''),
             failure=' '.join(k for k,v in a['checks'].items() if not v),
             error_mm=error[-1],pre_open_mm=error[release-1],
             post_drift_mm=np.linalg.norm(r[-1,3:5]-r[release-1,3:5]),
             material_shift_mm=np.linalg.norm(delta[node]),node=int(node),
             lower_dual=lower['dual'],loss_ms=lower['first_loss_ms'],
             lower_tangent_mm=lower.get('tangent_travel_mm',''),
             recontact_samples=int(np.count_nonzero(after&(r[:,0]>0))),
             withdrawal_samples=int(np.count_nonzero(r[withdraw:,0])),
             post_open_ms=a.get('post_open_contact_ms',''),
             lift=a['lift_mm'],travel=a['travel_mm'],strain=a['peak_strain'],
             x=r[-1,3],y=r[-1,4],resumed=a['resumed'],
             arm_gap_mm=geo.get('arm_gap_mm',''),fixture_mm=geo.get('fixture_gap_mm',''),
             max_rcm_mm=geo.get('max_rcm_mm',''),min_ratio=min(geo.get('ratios',[''])))
    # Use the same time origin for every recording, including different opening times.
    points=[]
    for k in np.flatnonzero((t>=2220)&(t<=3040)):
        points.append([int(t[k]-2400),*r[k,3:6].round(3).tolist(),round(float(error[k]),3),
                       int(r[k,0]),round(float(r[k,11:13].sum()),4),str(phases[k])])
    return row,points

def summarize(root):
    rows=[];recordings={}
    for p in sorted(root.glob('*/result.json')):
        row,points=measure(p.parent)
        rows.append(row)
        recordings[p.parent.name]=dict(row=row,points=points)
    with (root/'runs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    template=Path(__file__).with_name('comparison.html').read_text(encoding='utf8')
    payload=json.dumps(dict(records=recordings,labels=LABELS),ensure_ascii=False,
                       allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    (root/'comparison.html').write_text(template.replace('/*DATA*/',payload),encoding='utf8')
    print(len(rows),'runs,',sum(r['contact'] for r in rows),'contact passes,',
          sum(r['geometry']==True for r in rows),'geometry passes')
if __name__=='__main__':
    root=Path(sys.argv[1])
    if len(sys.argv)>2:
        for key in sys.argv[2:]:
            check(root/key)
    else:
        summarize(root)


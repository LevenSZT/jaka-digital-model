"""Recheck the bundled two-object arc routes and inspect receiver capability."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.dual_lab import Lab,library


def inspect_route(key):
    lab=Lab(key)
    m=lab.m
    if not lab.arc or m.neq!=0 or m.nu!=2:
        raise ValueError('Unexpected arc model')
    actuated=set(m.jnt_bodyid[m.actuator_trnid[:,0]])
    if actuated!=lab.jaws:
        raise ValueError('Expected both actuators on left CAD jaws')
    frames=[]
    while not lab.done:
        frames.extend(lab.step())
    final=lab.result
    right=np.array([f['transforms'][lab.tool][-3:] for f in frames])
    if not np.isfinite(right).all():
        raise ValueError('Invalid right poses')
    peak=float(np.linalg.norm(right-right[0],axis=1).max()*1000)
    return dict(key=key,passed=final['passed'],reference=final['checks']['reference'],
                object0_mm=final['errors'][0],object1_mm=final['errors'][1],
                max_yaw_deg=max(map(abs,final['yaw'])),min_lift_mm=min(lab.lift),
                min_hold=min(lab.retained()),right_motion_mm=peak,
                right_contact='right_contact' in final['issues'],ms=lab.ms,
                failed_checks=' '.join(k for k,v in final['checks'].items() if not v),
                issues=' '.join(final['issues']),trace_hash=final['trace_hash'])


def bench(root):
    config=yaml.safe_load((ROOT/'configs/jaka_multi_arm_official.yaml').read_text(encoding='utf8'))
    right=config['arms']['right']
    keys=sorted(k for k,v in library()['plans'].items() if v['task']=='arc')
    rows=[]
    root.mkdir(exist_ok=False,parents=True)
    for key in keys:
        r=inspect_route(key)
        rows.append(r)
        print(key,r['passed'],r['failed_checks'],r['right_motion_mm'],flush=True)
        (root/(key+'.json')).write_text(json.dumps(r,indent=2,allow_nan=False))
    with (root/'routes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    data=dict(routes=len(rows),passed=sum(r['passed'] for r in rows),
              right_config=right['solid_tool']['kind'],jaw_actuators=dict(left=2,right=0),
              receiver_verified=False,transfer_ready=False)
    (root/'bench.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')


if __name__=='__main__':
    bench(Path(sys.argv[1]))

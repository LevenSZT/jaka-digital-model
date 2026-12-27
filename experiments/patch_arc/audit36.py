"""Cross-check exported command traces. No physics rerun or model edits."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def inspect(path):
    trial=json.loads(path.read_text(encoding='utf8'))
    start=np.array(trial['start'])
    q=start.copy()
    t=trial['start_ms']
    audits=[]
    for entry in trial['inputs']:
        knots=np.array(entry['knots'])
        np.testing.assert_array_equal(knots[0],q)
        np.testing.assert_array_equal(knots[:,11:],np.tile(start[11:],(len(knots),1)))
        q=knots[-1]
        np.testing.assert_array_equal(q,entry['q'])
        if entry['ms']<=t:
            raise ValueError('Non-monotone input times')
        t=entry['ms']
        a=entry['audit']
        audits.append(a)
        if 'opening' in a:
            audits.append(a['opening'])
    for a in audits:
        if (not a['min_margin_deg']>=2-1e-8 or not a['arm_speed_ratio']<=1
                or not a['angle_deg']<=1 or not a['gap_mm']>=2
                or not a['min_ratio']>=.01):
            raise ValueError(f'{path}: invalid audit')
        if trial['mode']=='verify' and not a['exact_mm']>=a['gap_mm']-1e-6:
            raise ValueError(f'{path}: invalid distance bound')
    all_checks=[trial['approach'],*audits]
    result=trial.get('result')
    if result and (result['passed']!=all(result['checks'].values()) or result['time_ms']!=t):
        raise ValueError('Inconsistent outcome')
    seen={entry['lane'] for entry in trial['inputs']}
    row=dict(case=path.stem,task=trial.get('posts','arc'),mu=trial.get('friction',.85),
             yaw_command=trial.get('angle'),green_round_trip=trial.get('green'),
             x_offset=round(trial['offset_mm'][0][0]) if 'offset_mm' in trial else None,
             passed=bool(result and result['passed']),reason=trial.get('rejected',{}).get('reason',''),
             ms=t,commands=len(trial['inputs']),path_mm=trial.get('path_mm'),
             samples=sum(a['samples'] for a in all_checks),
             max_rcm_mm=max(a['max_rcm_mm'] for a in all_checks),
             min_ratio=min(a['min_ratio'] for a in all_checks),
             min_gap_bound_mm=min(a['gap_mm'] for a in all_checks))
    for i,key in enumerate(('orange','green')):
        item=result['rings'][i] if result and i in seen else {}
        row[key+'_mm']=item.get('error_mm')
        row[key+'_deg']=item.get('yaw_deg')
        row[key+'_failed']=','.join(k for k,v in item.get('checks',{}).items() if not v)
    return row


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('cases',type=Path,nargs='+')
    args=ap.parse_args()
    rows=[inspect(p) for p in args.cases]
    with args.out.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

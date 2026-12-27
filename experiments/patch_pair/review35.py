"""Cross-check both placements at one common end time and reconstruct XYZ knots."""
import argparse
import csv
from itertools import permutations
import json
from pathlib import Path

from pair35 import Pair, np
from audit33 import audit


def verify(c,root,case):
    record=json.loads((root/(case+'.json')).read_text(encoding='utf8'))
    posts=case[-2:]
    expected=case==posts
    inputs=record['inputs']
    r=record['result']
    assert record['posts']==posts and record['mode']=='verify' and r['posts']==posts
    assert r['passed']==expected and r['first']['passed'] and len(r['checks'])==12
    assert record['bias']==(0 if expected else 4)
    assert all(r['checks'].values())==expected
    assert all(item['time_ms']==r['time_ms'] for item in r['rings'])
    assert r['error_mm']==max(item['error_mm'] for item in r['rings'])
    if not expected:
        assert [k for k,v in r['checks'].items() if not v]==['2_landing']
    assert record['start_ms']==c.ms
    np.testing.assert_array_equal(c.q,record['start'])
    np.testing.assert_array_equal(c.ports,record['ports'])
    assert [i['lane'] for i in inputs]==sorted(i['lane'] for i in inputs)
    for lane in (0,1):
        actions=[i for i in inputs if i['lane']==lane]
        assert [s['action'] for s in actions if s['action']!='move']==['close','open','finish']
        assert actions[-1]['action']=='finish'
        if not lane:
            assert actions[-1]['checkpoint']==r['first']
        assert all(s['contacts']==2 for s in actions if s['action']=='close')
        assert all(s['contacts']==0 for s in actions if s['action']=='finish')
    row=audit(c,dict(steps=inputs,key=case,result=r))
    assert row['wrist_margin_deg']>=2-1e-8
    checks=[i['audit'] for i in inputs]
    assert all(2<=a['gap_mm']<=a['exact_mm']+1e-6 and a['min_ratio']>=.01 for a in checks)
    row['lower_bound_mm']=row.pop('gap_mm')
    row['gap_mm']=min(a['exact_mm'] for a in checks)
    row['orange_before_mm']=r['first']['error_mm']
    for color,v in zip(('orange','green'),r['rings']):
        row[color+'_mm']=v['error_mm']
    row.pop('hold')
    row.pop('lift_mm')
    for idx,color in enumerate(('orange','green')):
        row[color+'_hold']=r['hold'][idx]
        row[color+'_lift_mm']=r['lift_mm'][idx]
    row['min_hold']=min(r['hold'])
    row['min_lift_mm']=min(r['lift_mm'])
    return row


def review(root):
    c=Pair()
    rows=[verify(c,root,a+b) for a,b in permutations('ABCD',2)]
    negative=verify(c,root,'missBD')
    with (root/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows([*rows,negative])
    summary=dict(count=len(rows),passed=sum(r['passed'] for r in rows),
                 max_error_mm=max(r['error_mm'] for r in rows),
                 mean_max_mm=float(np.mean([r['error_mm'] for r in rows])),
                 first_error_change_mm=max(abs(r['orange_mm']-r['orange_before_mm']) for r in rows),
                 samples=sum(r['samples'] for r in rows),geometric=sum(r['fcl_samples'] for r in rows),
                 negative_mm=negative['error_mm'])
    for k in ('left_rcm_mm','right_rcm_mm','arm_speed_ratio','max_fit_mm'):
        summary[k]=max(r[k] for r in rows)
    for k in ('arm_margin_deg','wrist_margin_deg','gap_mm','min_ratio','min_hold','min_lift_mm','min_rod_mm'):
        summary[k]=min(r[k] for r in rows)
    (root/'summary35.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    print(summary)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    review(ap.parse_args().root)

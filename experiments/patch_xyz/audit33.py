"""Reconstruct joint interpolation for dynamic XYZ commands, separate from FCL samples."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from xyz33 import Cartesian, norm
from verify33 import CASES


def audit(c, trial):
    last=c.q
    ms=c.ms
    history=[]
    for record in trial['steps']:
        knots=np.array(record['knots'])
        np.testing.assert_array_equal(last,knots[0])
        np.testing.assert_array_equal(knots[-1],record['q'])
        np.testing.assert_array_equal(knots[:,11:],np.tile(c.q[11:],(len(knots),1)))
        if record['action']=='move':
            np.testing.assert_allclose(c.tip(knots[-1])-c.tip(last),record['delta'],atol=.15,rtol=0)
            ticks=int(np.ceil(record['dt']/.001))
            assert (len(knots)-1)*ticks==record['ms']-ms
            history.extend(np.linspace(a,b,ticks,endpoint=False) for a,b in zip(knots,knots[1:]))
        else:
            np.testing.assert_array_equal(knots[0],knots[-1])
            history.append(np.tile(last,(record['ms']-ms,1)))
        last=knots[-1]
        ms=record['ms']
    x=np.vstack([*history,last])
    assert ms==trial['result']['time_ms'] and len(x)==ms-c.ms+1
    q=x[:,:11]
    left_error=norm(c.left.pose(q)[2])*1000
    g=c.study.geometry('right',last[11:])
    right_error=norm(np.cross(g['shaft_direction'],c.ports[1]-g['shaft_point']))*1000
    clearance=np.rad2deg(np.minimum(q-c.left.lo,c.left.hi-q))
    arm_ratio=(abs(np.diff(q[:,:6],axis=0))/.001/c.left.speed).max()
    if (not np.isfinite(x).all() or clearance.min()<0 or arm_ratio>1 or
            left_error.max()>3 or right_error>3):
        raise ValueError('Rejected joint path')
    a=[r['audit'] for r in trial['steps']]
    return dict(case=trial['key'],passed=trial['result']['passed'],error_mm=trial['result']['error_mm'],
                lift_mm=trial['result']['lift_mm'],hold=trial['result']['hold'],ms=ms,
                samples=len(x),left_rcm_mm=float(left_error.max()),right_rcm_mm=float(right_error),
                arm_margin_deg=float(clearance[:,:6].min()),wrist_margin_deg=float(clearance[:,6:].min()),
                wrist_at_limit=[int(i+1) for i in np.where(clearance[:,6:].min(axis=0)<1e-8)[0]],
                arm_speed_ratio=float(arm_ratio),fcl_samples=sum(r['samples'] for r in a),
                gap_mm=min(r['gap_mm'] for r in a),min_ratio=min(r['min_ratio'] for r in a),
                max_fit_mm=max(r['fit_mm'] for r in a),min_rod_mm=min(r['min_rod_mm'] for r in a))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest',type=Path)
    dest=ap.parse_args().dest
    c=Cartesian()
    rows=[audit(c,json.loads((dest/(k+'.json')).read_text(encoding='utf8'))) for k in CASES]
    with (dest/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print(rows[0])
    print(sum(r['samples'] for r in rows),sum(r['fcl_samples'] for r in rows))

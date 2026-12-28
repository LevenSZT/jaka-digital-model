"""Replay decisions and arrival schedules from saved traces, without rerunning physics."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from batch38 import ARMS, specification
from sensor38 import estimate, packets, PERIOD, MAX_AGE, MAX_WAIT, HOLD_MS, Missing, STEPS
from servo37 import correction
from audit36 import inspect


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def expected(now,lane,t):
    # Only the timestamps depend on the channel. Dummy payloads deliberately
    # prevent reconstructed positions or later ground truth entering replay.
    raw=[(i,np.zeros((2,6))) for i in range(now-MAX_AGE,now+1,PERIOD)]
    channel='mixed' if t['profile'] in ('burst','outage') else t['profile']
    return packets(raw,t['case']['seed'],lane,now,channel,t['blackout'])


def review_obs(obs,now,lane,t):
    samples=obs['samples']
    width=t['width']
    calc=estimate(samples,now,width)
    for k,v in calc.items():
        if obs[k]!=v:
            raise ValueError('Estimator mismatch')
    schedule=estimate(expected(now,lane,t),now,width)['samples']
    if [(s['capture'],s['arrival']) for s in samples]!=[(s['capture'],s['arrival']) for s in schedule]:
        raise ValueError('Capture or delivery time mismatch')
    if 'height' in obs and abs(obs['height']-(obs['z']+360.))>1e-8:
        raise ValueError('Board height mismatch')


def audit(t):
    if t['width']!=(1 if t['profile']=='clean' or t['filtering']=='latest' else 3):
        raise ValueError('Incorrect estimator')
    cmds=t['inputs']
    events=[e for c in cmds for e in c.get('feedback',[])]
    if events!=t['events']:
        raise ValueError('Incomplete controller record')
    stages=[(1,k) for k in STEPS[1:]]+[(0,k) for k in STEPS]
    now=t['start_ms']
    for i,v in enumerate(t['initial']):
        review_obs(v,now,i,t)
    j=idx=wait=total=0
    ages=[]
    while idx<len(cmds):
        cmd=cmds[idx]
        if cmd['action']=='hold':
            lane=cmd['lane']
            wait+=HOLD_MS
            total+=HOLD_MS
            if (wait>MAX_WAIT or cmd['ms']-now!=HOLD_MS or
                    cmd['wait']!=dict(stage=stages[j][1],since=now,elapsed=wait)):
                raise ValueError('Non-physical hold time')
            knots=np.array(cmd['knots'])
            np.testing.assert_array_equal(knots,np.tile(knots[0],(len(knots),1)))
            try:
                estimate(expected(now,lane,t),now,t['width'])
            except Missing:
                pass
            else:
                raise ValueError('Unexpected hold despite fresh measurements')
            idx+=1
            now=cmd['ms']
            continue
        e=events[j]
        s=e['observation']
        lane,stage=stages[j]
        if (e['first_input']!=idx or e['stage']!=stage or s['lane']!=lane or
                s['ms']!=now or now%PERIOD):
            raise ValueError('Controller event order')
        review_obs(s,now,lane,t)
        if idx and (cmds[idx-1]['tip_mm']!=s['tip'] or cmds[idx-1]['command_deg']!=s['command']):
            raise ValueError('Encoder observation mismatch')
        ages.append(s['age_ms'])
        value=correction(stage,s,now)
        if value!=e['output']:
            raise ValueError('Causal replay mismatch')
        n=e['count']
        group=cmds[idx:idx+n]
        if any(c['lane']!=lane for c in group):
            raise ValueError('Lane mismatch')
        if stage in ('turn','align','reset_yaw'):
            if n!=int(bool(value)) or n and (cmd['action']!='yaw' or cmd['delta']!=value):
                raise ValueError('Invalid turn')
        elif not group or any(c.get('waypoint',c['action'])!=stage for c in group):
            raise ValueError('Wrong stage')
        if stage in ('pick','above','drop'):
            goal=np.array(s['tip' if stage=='drop' else 'pick'])[:2]+value
            np.testing.assert_allclose(group[-1]['tip_mm'][:2],goal,atol=.15,rtol=0)
        if n:
            now=group[-1]['ms']
        if e['until']!=now:
            raise ValueError('Invalid end time')
        wait=0
        idx+=n
        j+=1
    if j!=len(events) or t['passed'] and j!=len(stages):
        raise ValueError('Truncated run')
    return total,ages


def row(path):
    t=read(path)
    r=dict(seed=t['case']['seed'],mu=t['case']['mu'],profile=t['profile'],
           filtering=t['filtering'],passed=t['passed'],failure=t.get('rejected',{}).get('reason',''))
    if 'start' not in t:
        if t['passed'] or t['rejected']['stage']!='setup':
            raise ValueError('Missing trace')
        return r
    wait,ages=audit(t)
    a=inspect(path)
    if a['passed']!=r['passed']:
        raise ValueError('Pass flag mismatch')
    r.update(wait_ms=wait,decisions=len(ages),max_age_ms=max(ages,default=None),
             peak_mm=t['peak_mm'])
    for k in ('ms','samples','max_rcm_mm','min_ratio','min_gap_bound_mm',
              'green_mm','green_deg','orange_mm','orange_deg'):
        r[k]=a[k]
    if not r['failure']:
        r['failure']=' '.join(k+'_'+a[k+'_failed'] for k in ('green','orange') if a[k+'_failed'])
    return r


def compare(root):
    plan=read(root/'paired/protocol.json')
    actual=specification(plan['cases'][0]['seed'],len(plan['cases']))
    if plan!=json.loads(json.dumps(actual)):
        raise ValueError('Source, protocol or environment changed')
    rows=[]
    for case in plan['cases']:
        for profile,method in ARMS:
            path=root/'paired'/f"{case['seed']}_{profile}_{method}.json"
            t=read(path)
            if t['case']!=case or (t['profile'],t['filtering'])!=(profile,method):
                raise ValueError('Unpaired trial')
            rows.append(row(path))
    with (root/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    for profile,method in ARMS:
        trials=[r for r in rows if (r['profile'],r['filtering'])==(profile,method)]
        print(profile,method,sum(r['passed'] for r in trials),'/',len(trials))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    compare(ap.parse_args().root)

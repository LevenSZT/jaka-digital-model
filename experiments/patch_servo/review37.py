"""Check paired trials and replay controller decisions from logged prefixes only."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from servo37 import correction, STEPS, condition, HERE
from frozen37 import freeze
from audit36 import inspect


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def replay(t,schedule):
    if 'start' not in t:
        if t['passed'] or t['rejected']['step']!='setup':
            raise ValueError('Unexpected missing trace')
        return
    cmds=t['inputs']
    events=t['events']
    order=[(1,k) for k in STEPS[1:]]+[(0,k) for k in STEPS]
    if events!=[e for cmd in cmds for e in cmd.get('feedback',[])]:
        raise ValueError('Incomplete event history')
    clock=t['start_ms']
    index=0
    for j,event in enumerate(events):
        obs=event['observation']
        stage=event['stage']
        lane=obs['lane']
        if ((lane,stage)!=order[j] or obs['ms']!=clock or event['first_input']!=index):
            raise ValueError('Invalid event order or time')
        if index:
            prev=cmds[index-1]
            if (prev['tip_mm']!=obs['tip'] or prev['command_deg']!=obs['command'] or
                    prev['yaw_deg'][lane]!=obs['yaw'] or
                    (prev['lane']==lane and prev['contacts']!=obs['contacts'])):
                raise ValueError('Observation does not match preceding command')
        if t['policy']=='servo':
            expected=correction(stage,obs,clock)
        elif t['policy']=='fixed':
            expected=(-4. if lane else 8.) if stage=='turn' else (
                4. if lane and stage=='align' else None)
        elif t['policy']=='frozen':
            expected=schedule[lane,stage]
        else:
            raise ValueError('Unknown policy')
        if event['output']!=expected:
            raise ValueError('Controller replay mismatch')
        n=event['count']
        if not 0<=n<=2 or index+n>len(cmds):
            raise ValueError('Invalid command count')
        group=cmds[index:index+n]
        if stage in ('turn','align','reset_yaw'):
            if n!=int(bool(expected)) or n and (group[0]['action']!='yaw' or group[0]['delta']!=expected):
                raise ValueError('Yaw command mismatch')
        elif not group or any(c.get('waypoint',c['action'])!=stage for c in group):
            raise ValueError('Missing or invalid stage')
        if expected is not None and stage in ('pick','above','drop'):
            tgt=np.array(obs['tip' if stage=='drop' else 'pick'])[:2]+expected
            np.testing.assert_allclose(np.array(group[-1]['tip_mm'])[:2],tgt,atol=.15,rtol=0)
        if any(c['lane']!=lane for c in group):
            raise ValueError('Wrong workpiece')
        index+=n
        if n:
            clock=cmds[index-1]['ms']
        if clock!=event['until']:
            raise ValueError('Invalid completion time')
    if index!=len(cmds) or (t['passed'] and len(events)!=len(order)):
        raise ValueError('Truncated trial')


def review(root):
    data=read(root/'paired/protocol.json')
    schedule=freeze(read(root/'pilot/servo_nominal.json'))
    for name,digest in data['source'].items():
        if sha256((HERE/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Experiment source differs from protocol')
    rows=[]
    for case in data['cases']:
        seed=case['seed']
        if case!=condition(seed):
            raise ValueError('Seed mismatch')
        initial=None
        for policy in ('fixed','frozen','servo'):
            folder='frozen' if policy=='frozen' else 'paired'
            path=root/folder/f'{policy}_{seed}.json'
            t=read(path)
            if t['policy']!=policy or t['case']!=case:
                raise ValueError('Mismatched pair')
            replay(t,schedule)
            row=dict(seed=seed,policy=policy,mu=case['mu'],passed=t['passed'],
                     failure=t.get('rejected',{}).get('reason',''))
            for color,(x,y,yaw) in zip(('orange','green'),case['offsets']):
                row.update({color+'_x_mm':x,color+'_y_mm':y,color+'_yaw0_deg':yaw})
            if 'start' in t:
                a=inspect(path)
                if a['passed']!=row['passed']:
                    raise ValueError('Inconsistent pass flag')
                if t['events']:
                    r=(t['start'],t['ports'],t['events'][0]['observation'])
                    if initial is not None and initial!=r:
                        raise ValueError('Inconsistent starting observations')
                    initial=r
                for k in ('ms','commands','samples','max_rcm_mm','min_ratio','min_gap_bound_mm',
                          'green_mm','green_deg','orange_mm','orange_deg'):
                    row[k]=a[k]
                if not row['failure']:
                    row['failure']=' '.join(k+'_'+a[k+'_failed'] for k in ('green','orange') if a[k+'_failed'])
            rows.append(row)
    with (root/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    for name in ('fixed','frozen','servo'):
        subset=[r for r in rows if r['policy']==name]
        print(name,sum(r['passed'] for r in subset),'/',len(subset))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    review(ap.parse_args().root)

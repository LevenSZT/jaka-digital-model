"""Compare matching measured outcomes, including exact distances, without rounding pass/fail."""
import argparse
import csv
from pathlib import Path
import json
import hashlib


def read(f):
    return json.loads(f.read_text(encoding='utf8'))


def export(root,source):
    rows=[]
    manifest=read(source/'manifest.json')['files']
    for path in sorted(root.glob('*_verify.json')):
        if path.name=='negative_verify.json':
            continue
        record=read(path)
        row=record['summary'].copy()
        previous=source/(row['case']+'.json')
        if hashlib.sha256(previous.read_bytes()).hexdigest()!=manifest[previous.name]:
            raise ValueError('Modified reference')
        old=read(previous)
        if record['ports']!=old['ports'] or record['params']!=old['params']:
            raise ValueError('Unmatched task')
        checks=[s['audit'] for s in record['steps']]
        if any(a['exact_mm']+1e-6<a['gap_mm'] or a['gap_mm']<2 for a in checks):
            raise ValueError('Invalid distance lower bound')
        row['bound_mm']=row.pop('gap_mm')
        row.update(old_error_mm=old['result']['error_mm'],old_passed=old['result']['passed'],
                   gap_exact_mm=min(a['exact_mm'] for a in checks),
                   required_exact=sum(a['distance_queries'] for a in checks))
        if record['result']['checks']!=old['result']['checks']:
            raise ValueError('Task verdict changed')
        rows.append(row)
    if len(rows)!=6:
        raise ValueError('Incomplete set')
    runs=[read(root/('reference_'+k+'.json')) for k in ('baseline','full','fast','verify')]
    for run in runs[1:]:
        if run['result']!=runs[1]['result'] or len(run['steps'])!=len(runs[1]['steps']):
            raise ValueError('Changed final state')
        for a,b in zip(run['steps'],runs[1]['steps']):
            if a['knots']!=b['knots'] or a['ms']!=b['ms'] or a['contacts']!=b['contacts']:
                raise ValueError('Changed path')
    bench=[]
    for r in runs[:3]:
        s=r['summary']
        bench.append(dict(mode=s['mode'],init_s=s['init_s'],commands_s=s['elapsed'],
                          total_s=s['init_s']+s['elapsed'],error_mm=s['error_mm'],
                          **{'step_'+str(i+1):v['elapsed'] for i,v in enumerate(r['steps'])}))
    for key,values in [('comparison',rows),('times',bench)]:
        with (root/(key+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            out=csv.DictWriter(f,fieldnames=list(values[0]))
            out.writeheader()
            out.writerows(values)
    print('Verified',len(rows),'trials, queries / samples:',
          sum(r['required_exact'] for r in rows),sum(r['fcl_samples'] for r in rows))
    return rows,bench


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('source',type=Path)
    args=ap.parse_args()
    export(args.root,args.source)

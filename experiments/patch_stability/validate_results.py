"""Check the offline evidence against the previous stage and all control samples."""
from pathlib import Path
import sys
import hashlib
import json
import csv
import numpy as np

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def compare(root,prior):
    common={}
    for key,name in [('base','c20'),('old','c81')]:
        for step,prefix in [(100,''),(50,'half')]:
            saved=prior/(prefix+name[1:] if prefix else name)
            current=root/f'C7_{step}_0.65_0.418_{key}'
            for item in ('Q','H'):
                with np.load(current/'path.npz') as q,np.load(saved/'path.npz') as ref:
                    np.testing.assert_array_equal(q[item],ref[item])
            a,b=read(current/'frames.json'),read(saved/'frames.json')
            assert len(a)==len(b)
            for x,y in zip(a,b):
                assert x['phase']==y['phase'] and x['t']==y['t']
                assert x['xyz']==y['xyz'] and x['jaw']==y['jaw']
                assert x['row'][:13]==y['row'][:13]
            common[current.name]=len(a)
    return common

def validate(root,prior):
    matching=compare(root,prior)
    rows=list(csv.DictReader((root/'runs.csv').open(encoding='utf-8-sig')))
    assert {r['id'] for r in rows}=={p.parent.name for p in root.glob('*/result.json')}
    verified={}
    for mu,angle,key in [(.65,.418,'short'),(.85,.410,'old')]:
        for arm in ('C7','R7'):
            selected=[]
            for us in (100,50,25):
                p=root/f'{arm}_{us}_{mu:.2f}_{angle:.3f}_{key}'
                a=read(p/'result.json')
                geo=read(p/'audit.json')
                if not (a['passed'] and geo['passed']):
                    raise ValueError(p.name)
                selected.append(a['end_mm'][:2])
            xy=np.array(selected)
            err=np.linalg.norm(xy-[21,-32],axis=1)
            verified[f'{arm}_{mu}']=dict(errors_mm=err.tolist(),spread_mm=np.ptp(err),
                max_xy_change_mm=np.linalg.norm(xy[:,None]-xy[None,:],axis=2).max())
    previous=read(prior/'manifest.json')
    for key,value in previous.items():
        if hashlib.sha256((prior/key).read_bytes()).hexdigest()!=value:
            raise ValueError(key)
    protected=read(prior/'after.json')['project']
    for p,value in protected.items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=value:
            raise ValueError(p)
    summary=dict(reproduced=matching,verified=verified,prior_files=len(previous),
                 protected_files=len(protected),runs=len(rows),
                 contact_passes=sum(r['contact']=='True' for r in rows),
                 audited=sum(bool(r['geometry']) for r in rows),
                 geometry_passes=sum(r['geometry']=='True' for r in rows))
    (root/'validation.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(summary)
if __name__=='__main__':
    validate(*map(Path,sys.argv[1:]))


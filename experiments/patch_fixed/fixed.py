"""Fixed C7 commands, independent MuJoCo integrations; no feedback retuning."""
import argparse
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'patch_refine'))
from verify_refine import locate, RefinedPlan, arrays, read, digest, dump, matrix, inspect
from source_motion import simulate
from adaptive import check

# Shared trajectory for both mesh sizes, plus two historical failure cases.
GROUPS={'common9':('center_B',9),'common11':('center_B',11),
        'native11':('g11u100_B',11),'rest9':('jitter2402_B',9)}
STEPS=(100,50,25)


def frozen(previous,models,group):
    key,n=GROUPS[group]
    idx,path=locate(previous/'contact',key)
    c=matrix()[key]
    if (c['us'],c['mu'],c['shift'],idx['apply_us'] if 'apply_us' in idx else idx['event']['apply'])!=(100,.8,1.1,10000):
        raise ValueError('Unexpected physical source')
    xy=tuple(idx['command_mm'])
    model=RefinedPlan(c['shift'])
    model.prepare(models,10)
    plan=model.solve(xy,10)
    _,q,controls,h=arrays(path)
    for a,b in zip((q,controls,h),(plan[0],plan[3],plan[4])):
        np.testing.assert_array_equal(a,b)
    return path,c,xy,plan


def run(out,previous,models,group,us):
    source,c,xy,plan=frozen(previous,models,group)
    key,n=GROUPS[group]
    name=f'{group}_{us}'
    parent=out/'physical'/name
    parent.mkdir(exist_ok=False,parents=True)
    if us==100 and n==c['n']:
        raise ValueError('Reuse the audited 100 us archive directly')
    def constant(history):
        return xy,dict(mode='frozen',source=key)
    def apply(cmd,wait):
        if tuple(cmd)!=xy or wait!=10:
            raise ValueError('Fixed command changed')
        return plan
    path=simulate(parent,dict(c,id=name,n=n,us=us),{},lower_controller=constant,
                  lower_wait_ms=10,observation_age_ms=10,lower_solver=apply)
    _,q,controls,h=arrays(path)
    for a,b in zip((q,controls,h),(plan[0],plan[3],plan[4])):
        np.testing.assert_array_equal(a,b)
    geo=check(path)
    rec,_=inspect(path)
    if not geo['passed']:
        raise ValueError('Geometry failure')
    dump(parent/'index.json',dict(id=name,folder=path.name,source=key,us=us,n=n,
            command_mm=xy,physics_sha=digest(path/'physics.npz'),
            path_sha=digest(path/'path.npz'),source_sha=digest(source/'path.npz'),
            passed=rec['qualified'],error_mm=rec['error_mm'],failure=rec['failure']))
    print('Verified',name,rec['error_mm'],rec['failure'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('out','previous','models'):
        ap.add_argument(name,type=Path)
    ap.add_argument('group',choices=GROUPS)
    ap.add_argument('us',type=int,choices=STEPS)
    a=ap.parse_args()
    run(a.out.resolve(),a.previous.resolve(),a.models.resolve(),a.group,a.us)

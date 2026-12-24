"""Uncorrected physical references, one per material, mesh, start and timestep."""
import sys
from time import perf_counter
from pathlib import Path
from protocol import dump, matrix, specs, read, digest
from adaptive import execute, check
from evaluate_grip import inspect


def simulate(parent,c,cache,**kw):
    return execute(parent,'C7',c['us'],c['mu'],c['shift'],c['n'],.418,180,c['id'],cache,
                   z=8,transfer=(4,4),**kw)


def reference(c):
    for key,item in matrix().items():
        if item['mode']=='F' and specs(c)==specs(item):
            return item
    return dict(c,id=c['group']+'_F',mode='F')


def folder(root,c):
    return root/'records'/c['id']


def config(root):
    if digest(root/'cases.csv')!=read(root/'protocol.json')['cases_sha256']:
        raise ValueError('Case manifest changed')


def source(root,c,cache):
    base=reference(c)
    path=folder(root,base)
    if not (path/'index.json').exists():
        t=perf_counter()
        trial=simulate(path,base,cache)
        geo=check(trial)
        r,_=inspect(trial)
        if not geo['passed']:
            raise ValueError('Invalid source motion')
        dump(path/'index.json',dict(folder=trial.name,seconds=perf_counter()-t,case=base,
                                    digest=digest(trial/'path.npz'),qualified=r['qualified']))
    ref=read(path/'index.json')
    f=path/ref['folder']
    if ref['case']!=base or ref['digest']!=digest(f/'path.npz') or not read(f/'audit.json')['passed']:
        raise ValueError('Incompatible reference')
    return f


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    config(root)
    for key in sys.argv[2:]:
        source(root,matrix()[key],{})

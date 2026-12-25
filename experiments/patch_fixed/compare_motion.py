"""Paired-time tests for single-step projection. No real-time or hardware control."""
from pathlib import Path
import argparse
import shutil
from projected import ProjectedPlan
from physical import single
from protocol import matrix, digest

KEYS=('slow_B','center_B','fast_B','jitter2402_B','new1_B','new3_B','jitter2401_B','g11u100_B')


def run(root,archive,keys):
    cache={}
    model=None
    for key in keys:
        shift=matrix()[key]['shift']
        if model is None or model.shift!=shift:
            model=ProjectedPlan(shift)
            cache.clear()
        single(root,archive,key,cache,model)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('out','archive','models'):
        ap.add_argument(name,type=Path)
    ap.add_argument('keys',nargs='+',choices=(*KEYS,'prepare'))
    a=ap.parse_args()
    root=a.out.resolve()/'projection'
    if a.keys==['prepare']:
        dest=root/'models'
        shutil.copytree(a.models,dest)
        for p in dest.glob('*.npz'):
            if digest(p)!=digest(a.models/p.name):
                raise ValueError('Model mismatch')
    elif 'prepare' in a.keys:
        ap.error('Prepare once before starting any trials')
    else:
        run(root,a.archive.resolve(),a.keys)

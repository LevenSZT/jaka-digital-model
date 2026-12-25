"""Matched C7 replay plus intervention in one phase at a time."""
import argparse
import shutil
from pathlib import Path
from refine import RefinedPlan, WINDOWS
from physical import MATCHED, CASES, single
from protocol import matrix, digest

EXTRA=('g9u50_B','g11u50_B')


class Intervention(RefinedPlan):
    def __init__(self,shift,phase):
        super().__init__(shift)
        self.phase=phase

    def solve(self,xy,wait):
        return super().solve(xy,wait,self.phase)


def run(out,archive,phase,keys):
    root=out/phase
    cache={}
    model=None
    for key in keys:
        c=matrix()[key]
        if model is None or model.shift!=c['shift']:
            model=Intervention(c['shift'],phase)
            cache.clear()
        if key in EXTRA:
            # Register archive keys only for the duration of the isolated CLI trial.
            if key in CASES:
                raise ValueError('Ambiguous archive key')
            CASES[key]=(key,0)
            try:
                single(root,archive,key,cache,model)
            finally:
                del CASES[key]
        else:
            single(root,archive,key,cache,model)


def prepare(out,previous):
    for phase in WINDOWS:
        target=out/phase/'models'
        shutil.copytree(previous/'models',target)
        for p in target.glob('*.npz'):
            if digest(p)!=digest(previous/'models'/p.name):
                raise ValueError('Model copy mismatch')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('archive',type=Path)
    ap.add_argument('previous',type=Path)
    ap.add_argument('phase',choices=(*WINDOWS,'prepare'))
    ap.add_argument('keys',nargs='*')
    a=ap.parse_args()
    if a.phase=='prepare':
        prepare(a.out,a.previous)
    elif not a.keys or not set(a.keys)<=set(MATCHED+EXTRA):
        ap.error('Choose a matched case')
    else:
        run(a.out.resolve(),a.archive.resolve(),a.phase,a.keys)

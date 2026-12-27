"""Process-local verified approach for serial, per-tab dual-ring sessions."""
import argparse
from copy import copy
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from pair35 import Pair, Balanced, assignment
from station33 import Station, lab24, check
from scripts.dual_lab import PACK, ROOT, library
from pico_teleop.webxr_server import JAKA_DESCRIPTION_ROOT
from xyz33 import clone


def signature():
    files={PACK, *(ROOT/k for k in library()['inputs'])}
    for base in (JAKA_DESCRIPTION_ROOT,ROOT/'grip_urdf',ROOT/'configs'):
        files.update(p for p in base.rglob('*') if p.suffix.lower() in
                     ('.urdf','.xacro','.stl','.obj','.dae','.yaml','.xml') and p.is_file())
    return {str(p):sha256(p.read_bytes()).digest() for p in sorted(files)}


class Factory:
    """Use only under Station.lab_lock. Mesh transforms are serial scratch space."""
    def __init__(self):
        self.template=None

    def create(self,msg):
        posts=assignment(msg.get('posts','BD'))
        t=perf_counter()
        stamp=signature()
        cold=self.template is None
        if cold:
            initial=Balanced()
            if stamp!=signature():
                raise ValueError('Model changed during initialization')
            self.stamp=stamp
            self.template=initial
        elif stamp!=self.stamp:
            raise ValueError('Model changed, restart the station')
        src=self.template
        c=Pair.__new__(Pair)
        c.__dict__.update(vars(src))
        c.lab=clone(src.lab)
        c.lab.trace=src.lab.trace[-1:]
        c.lab.targets=src.lab.targets.copy()
        c.q=src.q.copy()
        c.inputs=[]
        c.display=src.display.copy()
        c.scene=copy(src.scene)
        c.study.managers['left'].ref=None
        c.configure(posts)
        c.scene.update(warm=not cold,setup_s=perf_counter()-t)
        return c


class PairStation(Station):
    factory=Factory()
    title='左臂双环 · 选择 A–D 柱'


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--port',type=int,default=0)
    args=ap.parse_args()
    lab24.serve(args.root.resolve(),args.port,PairStation,check)

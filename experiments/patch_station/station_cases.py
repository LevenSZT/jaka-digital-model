"""Stage 28. C7 bench only. No writes to archived trials."""
from pathlib import Path
import sys
import argparse
import shutil
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'patch_fixed'))
from fixed import read, digest, dump, matrix
from source_motion import reference, source, folder
from physical import archived
from protocol import ROOT

# Preset, material, start, latency, fault, seed. P=projected, L=local, D=lower DLS.
SPEC={
    'center':(.80,1.1,10,'normal',0),
    'early':(.80,1.1,5,'normal',0),
    'late':(.80,1.1,20,'normal',0),
    'reorder':(.80,1.1,10,'reorder',2801),
    'loss':(.80,1.1,10,'loss',2801),
    'overrun':(.80,1.1,10,'timeout',0),
    'novel1':(.84,.95,10,'normal',2802),
    'novel2':(.86,1.15,10,'normal',2803),
}
PRESETS={}
for group,(mu,shift,lag,fault,seed) in SPEC.items():
    for policy in ('P','L','D'):
        key=group+'_'+policy
        PRESETS[key]=dict(matrix()['center_B'],id=key,group=group,mu=mu,shift=shift,
                          fault=fault,seed=seed,lag=lag,policy=policy,family='station')


def prepare(out,previous,models):
    dest=out/'models'
    shutil.copytree(models,dest)
    base=reference(PRESETS['center_P'])
    archived(previous,base)
    shutil.copytree(folder(previous,base),folder(out,base))
    dump(out/'protocol.json',dict(cases=PRESETS,period_us=5000,deadline_us=20000,
        models={p.name:digest(p) for p in dest.glob('*.npz')}))


def validate(root,c):
    spec=read(root/'protocol.json')
    if spec['cases']!=PRESETS or PRESETS[c['id']]!=c:
        raise ValueError('Stale cases')
    for name,expected in spec['models'].items():
        if digest(root/'models'/name)!=expected:
            raise ValueError('Changed model')
    path=archived(root,reference(PRESETS[c['group']+'_P']))
    if not read(path/'audit.json')['passed']:
        raise ValueError('Unverified baseline')
    return path


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--prepare',type=Path,nargs=2)
    ap.add_argument('--baseline',choices=['novel1','novel2'])
    a=ap.parse_args()
    if a.prepare:
        prepare(a.root.resolve(),*a.prepare)
    if a.baseline:
        source(a.root.resolve(),PRESETS[a.baseline+'_P'],{})

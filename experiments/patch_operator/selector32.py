"""C7 simulation only. Fit from completed training conditions, never from the holdout."""
from pathlib import Path
import argparse
import sys
import json
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'patch_training'))
from boundary import (PRESETS, packets, received, simulate, digest, read, dump, POLL, STEP)
from recovery import MOVES, decide, noisy
from trials import original, arrays, verify_prefix, check, inspect

CASES = dict(H1=(.8095,1.10),H2=(.8105,1.10),H3=(.8115,1.10),H4=(.8125,1.10),
             H5=(.810,1.04),H6=(.810,1.16),H7=(.812,1.04),H8=(.812,1.16))
SEEDS = tuple(range(3201,3301))
SCALE = (0.10, 4., .003, 2., 2.)
NAMES = ('slip_mm_s','slip_rate_mm_s2','force_difference_N','vx_mm_s','vy_mm_s')


def features(h):
    decide(h)
    if np.any(h[-200:,0]!=2) or (h[-200:,11:14]<0).any():
        raise ValueError('Missing contact or negative magnitude')
    recent = h[-100:].mean(axis=0)
    prior = h[-200:-100].mean(axis=0)
    delta = (recent-prior)/.01
    return np.array([recent[13],delta[13],recent[11]-recent[12],delta[3],delta[4]])


def predict(x, samples):
    if len(samples)<3 or np.shape(x)!=(5,) or not np.isfinite(x).all():
        raise ValueError('Invalid selector input')
    d2 = np.sum(((np.array([s['x'] for s in samples])-x)/SCALE)**2,axis=1)
    ids = np.argsort(d2,kind='stable')[:3]
    w = 1/(.25+d2[ids])
    costs = {k:float(np.average([samples[i]['loss'][k] for i in ids],weights=w)) for k in MOVES}
    return min(costs,key=costs.get),dict(features=x.tolist(),neighbors=[samples[i]['group'] for i in ids],
                                         costs=costs)


def observe(history,stream,seed,samples):
    p=received(stream)
    if p is None:
        raise ValueError('No unique pre-transfer packet')
    branch,detail=predict(features(noisy(history,100,p,seed)),samples)
    return MOVES[branch],dict(method=branch,**detail)


def training(sources):
    rows=[]
    for root in sources:
        hashes=read(root/'manifest.json')['files']
        def verified(f):
            if digest(f)!=hashes[f.relative_to(root).as_posix()]:
                raise ValueError('Changed source '+str(f))
            return f
        for d in sorted((root/'trials').iterdir()):
            idx=read(verified(d/'index.json'))
            path=d/idx['base']['path']
            r=read(verified(path/'result.json'))
            with np.load(verified(path/'physics.npz')) as z:
                x=features(z['rows'][23550:23950])
            rows.append(dict(group=d.name,x=x.tolist(),condition=[r['mu'],r['pickup_shift_mm']],
                        loss={k:idx[k]['error']+10*(not idx[k]['passed']) for k in MOVES}))
    if len(rows)!=15 or any(tuple(s['condition']) in CASES.values() for s in rows):
        raise ValueError('Expected 15 disjoint training conditions')
    return rows


def specification():
    return dict(stage=32, cases=CASES, scale=SCALE, names=NAMES, seeds=SEEDS, moves=MOVES,
                selector=digest(Path(__file__)), stamp_us=-5000,poll_us=15000,apply_us=20000,
                input='loss_P', mesh=9, integration_us=100, max_error_mm=5)


def freeze(root,sources):
    root.mkdir(parents=True,exist_ok=True)
    samples=training(sources)
    with (root/'model.json').open('x',encoding='utf8') as f:
        json.dump(dict(**specification(),samples=samples),f,indent=2,allow_nan=False)


def validate(root):
    data=read(root/'model.json')
    samples=data.pop('samples')
    if data!=json.loads(json.dumps(specification())):
        raise ValueError('Frozen model changed')
    return samples


def run(root,name):
    samples=validate(root)
    mu,shift=CASES[name]
    c=dict(PRESETS['loss_P'],mu=mu,shift=shift,seed=SEEDS[0])
    parent=root/'trials'/name
    parent.mkdir(exist_ok=False,parents=True)
    stream=packets(c)
    cache,index={},{}
    bank={k:original(shift,20,xy) for k,xy in MOVES.items()}
    def solve(xy,ms):
        if ms!=15:
            raise ValueError('Unexpected poll')
        return bank[next(k for k,v in MOVES.items() if v==xy)]
    for label in ('adaptive',*MOVES):
        if label in index:
            continue
        def controller(h):
            if label=='adaptive':
                return observe(h,stream,c['seed'],samples)
            return MOVES[label],{}
        path=simulate(parent,dict(c,id=name+'_'+label),cache,lower_controller=controller,
                      lower_solver=solve,lower_wait_ms=POLL//1000,observation_age_ms=(POLL+STEP)//1000)
        if not check(path)['passed']:
            raise ValueError('Geometry failed')
        info=read(path/'result.json')
        method=info['lower_sensor']['method'] if label=='adaptive' else label
        data=arrays(path)
        if not index:
            first=data
        verify_prefix(first,data,24200,50)
        plan=bank[method]
        for actual,expected in zip(data[1:],(plan[0],plan[3],plan[4])):
            np.testing.assert_array_equal(actual,expected)
        rec,_=inspect(path)
        index[method]=dict(path=path.name,passed=rec['qualified'],error=rec['error_mm'],
                           hashes={p.name:digest(p) for p in path.iterdir() if p.is_file()})
        dump(parent/'index.json',index)
        print(name,method,rec['error_mm'],rec['failure'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('case',choices=['freeze',*CASES])
    ap.add_argument('--sources',nargs=2,type=Path)
    args=ap.parse_args()
    if args.case=='freeze':
        freeze(args.root,args.sources)
    else:
        run(args.root.resolve(),args.case)

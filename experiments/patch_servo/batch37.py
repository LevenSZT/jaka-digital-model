"""Predeclare paired trials. A completed failure is a result, never a retry."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import argparse
import json
import platform
import mujoco
import numpy
import scipy
from run37 import run, POLICIES, condition


def save(path,data):
    with path.open('x',encoding='utf8') as f:
        json.dump(data,f,allow_nan=False,ensure_ascii=False)


def pair(folder,seed):
    results=[]
    for policy in POLICIES:
        data=run(policy,seed)
        save(folder/f'{policy}_{seed}.json',data)
        results.append(data['passed'])
    return seed,results


def protocol(seeds):
    return dict(cases=[condition(s) for s in seeds],policies=POLICIES,
                endpoint='Both arcs pass all 16 checks; rejections count as failures.',
                source={name:sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ('run37.py','servo37.py','batch37.py')},
                versions=dict(python=platform.python_version(),mujoco=mujoco.__version__,
                              numpy=numpy.__version__,scipy=scipy.__version__))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--first',type=int,default=37001)
    ap.add_argument('--count',type=int,default=16)
    ap.add_argument('--workers',type=int,default=8)
    args=ap.parse_args()
    if args.count<1 or args.workers<1:
        ap.error('count and workers must be positive')
    seeds=range(args.first,args.first+args.count)
    specification=protocol(seeds)
    args.folder.mkdir(parents=True,exist_ok=False)
    save(args.folder/'protocol.json',specification)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(pair,args.folder,s) for s in seeds]
        for job in as_completed(jobs):
            print('Pair complete',job.result(),flush=True)

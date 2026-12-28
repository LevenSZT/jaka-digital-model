"""Fresh paired worlds. Write the protocol before starting any trial."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import platform

import mujoco
import numpy as np
import scipy
from run38 import run, save
from sensor38 import CHANNELS, PERIOD, MAX_AGE, MAX_WAIT, HOLD_MS, SLIP_MM, HERE
from servo37 import condition

ARMS=(('clean','latest'),('mixed','median'),('stress','latest'),('stress','median'))


def sources():
    paths=['sensor38.py','run38.py','batch38.py','../patch_servo/servo37.py',
           '../patch_xyz/xyz33.py','../patch_arc/arc36.py']
    return {k:sha256((HERE/k).read_bytes()).hexdigest() for k in paths}


def specification(first,count):
    return dict(arms=ARMS,cases=[condition(i) for i in range(first,first+count)],
                scope='Simulation only. Both objects must pass all 16 checks. Stops count as failures.',
                channels=CHANNELS,period_ms=PERIOD,max_age_ms=MAX_AGE,
                max_wait_ms=MAX_WAIT,hold_ms=HOLD_MS,slip_mm=SLIP_MM,source=sources(),
                versions=dict(python=platform.python_version(),numpy=np.__version__,
                              scipy=scipy.__version__,mujoco=mujoco.__version__))


def one(folder,seed,profile,filtering):
    r=run(seed,profile,filtering)
    key=f'{seed}_{profile}_{filtering}'
    save(folder/(key+'.json'),r)
    return key,r['passed'],r.get('rejected')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--first',type=int,default=38001)
    p.add_argument('--count',type=int,default=20)
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    if min(args.count,args.workers)<1:
        p.error('Count and workers must be positive')
    plan=specification(args.first,args.count)
    args.folder.mkdir(parents=True,exist_ok=False)
    save(args.folder/'protocol.json',plan)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(one,args.folder,c['seed'],profile,filtering)
              for c in plan['cases'] for profile,filtering in ARMS]
        for job in as_completed(jobs):
            print(*job.result(),flush=True)

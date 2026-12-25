"""Independent noise seeds. Reserve one simulated tick for BOTH policies.
An offline matched experiment, not a claim that wall-clock work met its deadline.
"""
import argparse
from pathlib import Path
import numpy as np
from fixed import matrix, simulate, arrays, check, inspect, read, dump, digest
from projected import ProjectedPlan
from physical import archived, reference, decision
from run_timing import feedback, verify_prefix
from packets import window

SEEDS=(2701,2702)
POLICIES=('full','projected')


def case(seed):
    if seed not in SEEDS:
        raise ValueError('Unspecified noise')
    c=dict(matrix()['center_B'],seed=seed)
    e=decision(c,5000)
    if (e['decision'],e['apply'],e['stamp'])!=(10000,15000,0):
        raise ValueError('Wrong schedule')
    return c,e


def run(root,archive,models,seed):
    c,e=case(seed)
    base=archived(archive,reference(c))
    data=arrays(base)
    cut=read(base/'result.json')['phase_start']['lower']
    history=window(data[0][:cut+100],cut,100,e)
    cmd,sensor=feedback(history,c,e)
    def observe(a):
        np.testing.assert_array_equal(a,history)
        return feedback(a,c,e)
    model=ProjectedPlan(c['shift'])
    model.prepare(models,15)
    trials=[]
    cache={}
    for method in POLICIES:
        folder=root/'holdout'/str(seed)/method
        folder.mkdir(parents=True,exist_ok=False)
        path=simulate(folder,dict(c,id=f'{method}_{seed}'),cache,
                      lower_controller=observe,lower_solver=model.solve if method=='projected' else None,
                      lower_wait_ms=15,observation_age_ms=15)
        geo=check(path)
        trial=arrays(path)
        verify_prefix(data,trial,cut+150,50)
        if method=='projected':
            np.testing.assert_array_equal(model.solve(cmd,15)[0],trial[1])
        info=read(path/'result.json')
        if (not geo['passed'] or info['lower_sensor']!=sensor or
                [info['lower_x_mm'],info['lower_y_mm']]!=list(cmd)):
            raise ValueError('Changed trial')
        rec,_=inspect(path)
        trials.append(trial)
        dump(folder/'index.json',dict(id=method,folder=path.name,seed=seed,command=cmd,event=e,
            physics_sha=digest(path/'physics.npz'),passed=rec['qualified'],error_mm=rec['error_mm'],
            failure=rec['failure']))
        print('Verified',seed,method,rec['error_mm'],rec['failure'],flush=True)
    verify_prefix(*trials,cut+150,50)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('out','archive','models'):
        ap.add_argument(name,type=Path)
    ap.add_argument('seed',type=int,choices=SEEDS)
    a=ap.parse_args()
    run(a.out.resolve(),a.archive.resolve(),a.models.resolve(),a.seed)

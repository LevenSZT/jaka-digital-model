"""Stage 31: frozen, offline sensitivity sweep with explicit observation rejection."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'patch_recovery'))
from recovery import design, packets, PRESETS, SEQ, POLL, STEP, received, choose
from trials import run_matched, digest, read, simulate
from protocol import dump

POINTS = {f'C{i}': (i/1000, 1.10) for i in range(806,815)}
NOISE = tuple(range(3101,3201))
FAILURES = ('both_missing','backup_late')
BAND = (3.25, 3.35)


def candidate(slip):
    if not np.isfinite(slip) or slip < 0:
        raise ValueError('Invalid slip')
    return 'strong' if slip < BAND[0] else 'base' if slip >= BAND[1] else 'fixed'


def spec():
    paths = [Path(__file__), HERE.parent/'patch_recovery'/'recovery.py',
             HERE.parent/'patch_recovery'/'trials.py']
    obj = dict(design(), cases=POINTS, seeds=NOISE, faults=FAILURES, band=BAND,
               primary_case='loss_P', stage=31,
               hashes={f.name:digest(f) for f in paths})
    return json.loads(json.dumps(obj))


def validate(root):
    if read(root/'boundary.json') != spec():
        raise ValueError('Changed experiment')


def fault_stream(case, fault):
    if fault not in FAILURES:
        raise ValueError('Bad fault')
    stream = packets(case)
    stream[SEQ]['arrival'] = None if fault == 'both_missing' else POLL+1
    return stream


class Rejected(Exception):
    pass


def rejection(parent, case, cache, fault):
    stream = fault_stream(case, fault)
    blocks = []
    evidence = {}
    def tick(i, phase, block):
        blocks.append(block.copy())

    def observe(history):
        if received(stream) is not None or any(p['arrival'] is not None for p in stream[8:11]):
            raise ValueError('Unexpected delivery')
        try:
            choose(history, stream, case['seed'])
        except ValueError as exc:
            if str(exc) != 'No unique pre-transfer packet':
                raise
            evidence.update(reason=str(exc), poll_us=POLL, packets=stream, accepted=False,
                            completed=False, command=None, fault=fault)
            raise Rejected from exc
        raise ValueError('Unexpected motion')

    try:
        simulate(parent,dict(case,id=fault),cache,lower_controller=observe,
                 lower_wait_ms=POLL//1000,observation_age_ms=(POLL+STEP)//1000,on_tick=tick)
    except Rejected:
        a = np.concatenate(blocks)
        # First run starts from home, later runs share the transfer checkpoint.
        if len(a) != (24150 if fault == 'both_missing' else 150):
            raise ValueError('Unexpected rejection time')
        np.save(parent/(fault+'.npy'),a,allow_pickle=False)
        dump(parent/(fault+'.json'),dict(**evidence, recorded_steps=len(a),
             sha256=digest(parent/(fault+'.npy'))))
        return
    raise ValueError('Unexpected success')


def run(root, name):
    validate(root)
    mu, shift = POINTS[name]
    case = dict(PRESETS['loss_P'],mu=mu,shift=shift,seed=NOISE[0])
    parent = root/'rejected'/name
    parent.mkdir(parents=True,exist_ok=False)
    cache = {}
    for fault in FAILURES:
        rejection(parent,case,cache,fault)
    run_matched(root,name,POINTS[name],NOISE[0],cache)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('case',choices=['freeze',*POINTS])
    args=ap.parse_args()
    if args.case=='freeze':
        args.root.mkdir(exist_ok=True,parents=True)
        with (args.root/'boundary.json').open('x',encoding='utf8') as f:
            json.dump(spec(),f,indent=2)
    else:
        run(args.root.resolve(),args.case)

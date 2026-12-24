"""Frozen C7 offline simulation design. Command line: protocol.py NEW_ROOT."""
import csv
import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'patch_latency'))
from latency import PAIRS, POLICIES
from review_latency import archive_check
from evaluate_grip import read, write_csv, inspect
from scripts.dual_lab import library
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                              default=lambda x: x.tolist()), encoding='utf8')
    tmp.replace(path)


def matrix():
    cases = []
    def add(label, family, fault='normal', seed=0, n=9, us=100, mu=.8, shift=1.1,
            lag=10, modes='AB'):
        for mode in modes:
            cases.append(dict(id=label+'_'+mode, group=label, family=family, mode=mode,
                              fault=fault, seed=seed, n=n, us=us, mu=mu, shift=shift, lag=lag))
    for fault in ('jitter','reorder','loss','timeout'):
        for seed in range(2401,2404):
            add(f'{fault}{seed}', 'fault', fault, seed)
    for i, (shift, mu) in enumerate([(0.95,.81),(1.05,.83),(1.15,.82),
                                      (1.25,.84),(.97,.87),(1.23,.89)]):
        add('new'+str(i+1), 'unseen', 'jitter', 2411+i, mu=mu, shift=shift)
    for n in [9,11]:
        for us in [100,50,25]:
            add(f'g{n}u{us}', 'mesh', n=n, us=us, modes='FB')
    add('center','ablation',modes='ADB')
    add('fast','delay',lag=5)
    add('slow','delay',lag=20)
    return {c['id']:c for c in cases}


def specs(c):
    return (c['n'], c['us'], c['mu'], c['shift'])


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def freeze(out):
    out=out.resolve()
    if (out/'protocol.json').exists() or (out/'cases.csv').exists():
        raise FileExistsError(out)
    prev=out.parent/'space_1218_v23'
    counts={i:archive_check(out.parent/f'space_1218_v{i}') for i in (22,23)}
    study=library()
    plan=study['plans']['C7-BA01']
    ports={}
    inputs={**study['inputs']}
    for name in ('configs/dual_lab.zip','configs/rcm_constraints.yaml',
                 'configs/jaka_multi_arm_official.yaml','Jaka-sim/dual_robot_joint_state.yaml'):
        inputs[name]=digest(ROOT/name)
    for arm,key in [('C7','C7_test_v2'),('R7','test_v2')]:
        f=out.parent/'space_1218_v2'/key/'selection.json'
        ports[arm]=read(f)['ports_m']
        assert ports[arm]==study['plans'][arm+'-BA01']['ports']
        inputs[str(f)]=digest(f)
    history=set()
    for i in range(20,24):
        f=out.parent/f'space_1218_v{i}'/'runs.csv'
        inputs[str(f)]=digest(f)
        for r in rows(f):
            history.add((int(r['mesh']),int(r['us']),float(r['mu']),float(r['shift'])))
    assert all(specs(c) not in history for c in matrix().values() if c['family']=='unseen')
    assert len(rows(prev/'controls.csv'))==11 and len(rows(prev/'pairs.csv'))==13
    assert read(prev/'summary.json')['new']==30
    out.mkdir(exist_ok=True)
    write_csv(out/'cases.csv', list(matrix().values()))
    dump(out/'protocol.json',dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        python=platform.python_version(),versions={k:version(k) for k in
        ['numpy','scipy','mujoco','trimesh','python-fcl','matplotlib','pytest']},
        original_files=counts,history_specs=len(history), inputs=inputs, ports_m=ports,root_rad=plan['root'],
        order='left six, wrist five, right six; C7-BA01; left CAD jaw TCP, right hook parked; TCP not calibrated',
        mode={'F':'unchanged','A':'latest at 0','B':'boundary packet','D':'latest at 0 held until 10ms'},
        physics=dict(close_rad=.418,lower_ms=180,z_mm=8,bias_mm=[4,4],open_mm=[-1,-6.95],
                     target_mm=[21,-32],radius_mm=5,planning_us=5000),
        window='[end-40000,end) in us; 5ms packets. Sequence 8 marks transfer end. Clock offset must be calibrated.',
        faults=dict(jitter='lag + iid UniformInt[-3,3] ms',reorder='boundary 18ms, +5 packet 5ms transit',
                    loss='drop seq 8..10',timeout='21000us simulated compute',other_compute_us=0),
        noise='seed 0 none, else source-indexed normal sigma (0.1,0.1 mm,0.15 mm/s), nonnegative slip',
        latest_us=20000, fallback='unchanged verified motion; no physical acceptance implied',
        cases_sha256=digest(out/'cases.csv')))
    for name in ('cases.csv','protocol.json'):
        (out/name).chmod(0o444)


def reproduce(out):
    prev=out.parent/'space_1218_v23'
    result={}
    for mode in POLICIES:
        name=PAIRS[1].name(mode)
        new=out/'repro'/name
        old=prev/name
        record,_=inspect(new)
        ref=next(x for x in rows(prev/'runs.csv') if x['id']==name)
        for k in ['x_mm','y_mm','error_mm']:
            assert record[k]==float(ref[k]), k
        for k in ['contact','geometry','qualified']:
            assert str(record[k])==ref[k]
        for f in ('physics.npz','path.npz'):
            with np.load(new/f) as a, np.load(old/f) as b:
                for k in a.files:
                    np.testing.assert_array_equal(a[k], b[k])
        for f in ('frames.json','audit.json','result.json'):
            assert read(new/f)==read(old/f), f
        result[mode]=dict(error_mm=record['error_mm'],xy_mm=[record['x_mm'],record['y_mm']],
                          trace_exact=True,command=read(new/'result.json')['lower_sensor'])
    dump(out/'reproduced.json',result)
    print(result)


if __name__=='__main__':
    (reproduce if '--compare' in sys.argv else freeze)(Path(sys.argv[1]))

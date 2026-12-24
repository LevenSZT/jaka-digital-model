"""Reconstruct sensor timestamps and motion. Keep archive comparisons separate."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from latency import CASES, GUARDS, PAIRS, POLICIES, decide, folder, run_vector, simulate
from verify_adaptive import trace, verify_prefix, trajectory, FIXED
from evaluate_grip import read, inspect, write_csv


def archive_check(previous):
    manifest = read(previous/'manifest.json')
    for name, digest in manifest.items():
        if hashlib.sha256((previous/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Historical data changed: '+name)
    return len(manifest)


def observe(a, start, us, pair, mode):
    wait, age = pair.timing(mode)
    tick = 1000//us
    decision = start+wait*tick
    end = decision-age*tick
    if end < 40*tick or end+pair.lag*tick > decision or decision > len(a):
        raise ValueError('Observation not yet available')
    cmd, sensor = decide(a[end-40*tick:end], us, pair, mode)
    return decision, cmd, sensor


def check_case(root, pair, mode, fixed, nominal):
    path = root/pair.name(mode)
    r, _ = inspect(path)
    m = read(path/'result.json')
    n, us, mu, x = pair.spec
    if ((r['mesh'], r['us'], r['mu'], r['shift']) != pair.spec or r['arm'] != 'C7'
            or m['profile'] != pair.profile(mode) or m['params'] != [8, 36, 2, 17]
            or m['angle'] != .418 or m['command_mm'] != list(FIXED)
            or m['transfer_bias_mm'] != [4, 4] or m['grip_depth_mm'] != 0):
        raise ValueError('Unexpected trajectory parameters')
    with np.load(path/'physics.npz') as d, np.load(path/'path.npz') as k:
        a, c, q, h = d['rows'], d['controls'], k['Q'], k['H']
    s = m['phase_start']
    cut = s['lower']
    decision, xy, sensor = observe(a, cut, us, pair, mode)
    if sensor != m['lower_sensor'] or xy != (m['lower_x_mm'], m['lower_y_mm']):
        raise ValueError('Cannot reconstruct feedback')
    ticks = 5000//us
    record = (a, q, c, h)
    verify_prefix(fixed, record, decision, ticks)
    if not any(xy) and any(not np.array_equal(i,j) for i,j in zip(fixed, record)):
        raise ValueError('Changed the zero correction path')
    wait = sensor['wait_ms']
    want, _, phases, ctrl, board = trajectory('C7', x, .418, 180, FIXED, 8, (4,4),
                                lower_x=xy[0], lower_y=xy[1], lower_wait_ms=wait)
    if (len(a) != len(phases)*ticks or not np.array_equal(want, q)
            or not np.array_equal(board, h) or not np.array_equal(c, ctrl)
            or any(phases.index(k)*ticks != v for k,v in s.items())):
        raise ValueError('Kinematic command mismatch')
    if mode == 'aligned' and not pair.seed and xy != nominal:
        raise ValueError('Time alignment did not recover the nominal command')
    final = a[-100000//us:]
    stable = bool(np.all(final[:, 7] == 1) and not final[:, 0].any()
                  and np.ptp(final[:, 3:6], axis=0).max() < .2)
    if r['stable'] != stable:
        raise ValueError('Unconfirmed stability')
    r.update(case=pair.case, strategy=mode, lag_ms=pair.lag, seed=pair.seed,
             time_ms=wait, observation_end_ms=sensor['observation_end_ms'],
             matched_steps=decision, input_slip_mm_s=sensor['slip_mm_s'],
             dx_mm=xy[0], dy_mm=xy[1], command_difference_mm=np.linalg.norm(np.subtract(xy, nominal)),
             steps=len(a), samples=read(path/'audit.json')['samples'],
             uninterrupted=bool(np.all(a[s['lift']:s['release'],0]==2)),
             preopen_x=a[s['release']-1,3], preopen_y=a[s['release']-1,4])
    return r


def verify_same_tick(root, pairs):
    # Same packet timestamp and actuation tick at 18/20 ms.
    synchronized = [p for p in pairs if p['case']==1 and p['lag_ms'] in (18,20)]
    if sorted(p['lag_ms'] for p in synchronized) != [18, 20]:
        raise ValueError('Missing or duplicated 18/20 ms pair')
    for file, key in [('physics.npz','rows'),('path.npz','Q')]:
        left, right = (root / p['aligned'] / file for p in synchronized)
        with np.load(left) as a, np.load(right) as b:
            if not np.array_equal(a[key], b[key]):
                raise ValueError('Expected identical aligned 18/20 ms paths')


def evaluate(root, previous):
    count = archive_check(previous)
    expected = {folder(CASES[i], 'vector') for i in GUARDS}
    expected.update(pair.name(k) for pair in PAIRS for k in POLICIES)
    for filename in ('result.json','physics.npz','frames.json','audit.json','path.npz'):
        got = {p.parent.name for p in root.glob('*/'+filename)}
        if expected != got:
            raise ValueError(f'Coverage error in {filename}: {got ^ expected}')
    controls, runs, pairs = [], [], []
    for i, spec in enumerate(CASES):
        a, fixed = trace(previous, spec, 'fixed')
        b, actual = trace(root if i in GUARDS else previous, spec, 'vector')
        verify_prefix(fixed, actual, b['checkpoint_step'], 5000//spec[1])
        nominal = b['residual_mm'], b['residual_y_mm']
        if not any(nominal) and any(not np.array_equal(x,y) for x,y in zip(fixed, actual)):
            raise ValueError('A nominal hold changed the trajectory')
        controls.append(dict(case=i, source='current' if i in GUARDS else 'archive',
                    baseline=a['id'], vector=b['id'], mesh=b['mesh'], us=b['us'],
                    mu=b['mu'], shift=b['shift'], fixed_mm=a['error_mm'], vector_mm=b['error_mm'],
                    fixed_pass=a['qualified'], vector_pass=b['qualified'], dx=nominal[0], dy=nominal[1],
                    samples=b['samples'], steps=b['steps'], contact=b['contact'], geometry=b['geometry'],
                    uninterrupted=b['uninterrupted'], stable=b['stable'], revoked=b['revoked'],
                    max_rcm_mm=b['max_rcm_mm'], gap_mm=b['gap_mm'], max_overlap_mm=b['max_overlap_mm']))
        for pair in PAIRS:
            if pair.case != i:
                continue
            old, new = [check_case(root, pair, mode, fixed, nominal) for mode in POLICIES]
            runs.extend([old,new])
            pairs.append(dict(case=i, lag_ms=pair.lag, seed=pair.seed, us=b['us'], mu=b['mu'],
                              shift=b['shift'], nominal_mm=b['error_mm'], wait_ms=new['time_ms'],
                              stale_mm=old['error_mm'], aligned_mm=new['error_mm'],
                              gain_mm=old['error_mm']-new['error_mm'], stale_pass=old['qualified'],
                              aligned_pass=new['qualified'], stale=old['id'], aligned=new['id']))
    verify_same_tick(root, pairs)
    write_csv(root/'controls.csv', controls)
    write_csv(root/'runs.csv', runs)
    write_csv(root/'pairs.csv', pairs)
    fresh = runs+[r for r in controls if r['source']=='current']
    summary = dict(previous_files=count, new=len(fresh), nominal_pass=sum(r['vector_pass'] for r in controls),
                   steps=sum(r['steps'] for r in fresh), poses=sum(r['samples'] for r in fresh),
                   checks={k:sum(int(r[k]) for r in fresh) for k in
                           ['contact','geometry','uninterrupted','stable','revoked']},
                   min_gap_mm=min(r['gap_mm'] for r in fresh), max_rcm_mm=max(r['max_rcm_mm'] for r in fresh),
                   max_overlap_mm=max(r['max_overlap_mm'] for r in fresh))
    for name, subset in [('all',pairs), ('clean',[r for r in pairs if not r['seed']]),
                         ('noise',[r for r in pairs if r['seed']])]:
        summary[name] = dict(count=len(subset), stale=sum(r['stale_pass'] for r in subset),
                             aligned=sum(r['aligned_pass'] for r in subset),
                             mean_gain_mm=np.mean([r['gain_mm'] for r in subset]))
    (root/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf8')
    return controls, pairs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('previous', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if not args.verify:
        root.mkdir(parents=True, exist_ok=False)
        for i in GUARDS:
            run_vector(root, CASES[i], ['vector'])
        for i in sorted(set(pair.case for pair in PAIRS)):
            simulate(root, [j for j, pair in enumerate(PAIRS) if pair.case == i])
    controls, pairs = evaluate(root, args.previous)
    from latency_view import publish
    publish(root, args.previous, pairs)

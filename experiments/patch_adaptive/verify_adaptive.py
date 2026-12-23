"""Pair physical records, check causality and reconstruct all motion commands."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

from adaptive import CASES, CAL, NEW, RESOLUTION, GUARDS, BASE, FIXED, action, folder, trajectory, run
from evaluate_grip import read, inspect, write_csv

FILES = ('path.npz', 'physics.npz', 'frames.json', 'result.json', 'audit.json')
ARCHIVE = (0, 2, 9, 10)


def laws(i):
    result = ('fixed', 'feedback')
    if i in (0, 1, 2, 3, 4, 7, 9, 10):
        result += ('constant',)
    if i in (0, 1, 2, 3, 4, 5, 8):
        result += ('vector',)
    return result


def group(spec):
    return ('calibration' if spec in CAL else 'new_start' if spec in NEW else
            'resolution' if spec in RESOLUTION else 'guard')


def provenance(previous, root, copy=False):
    hashes = read(previous/'manifest.json')
    for name, digest in hashes.items():
        if hashlib.sha256((previous/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Changed historical file: '+name)
    for i in ARCHIVE:
        name = folder(CASES[i], 'fixed')
        dest = root/name
        if copy:
            dest.mkdir(exist_ok=False)
        for file in FILES:
            if copy:
                shutil.copyfile(previous/name/file, dest/file)
            if hashlib.sha256((dest/file).read_bytes()).hexdigest() != hashes[name+'/'+file]:
                raise ValueError(f'Archive mismatch: {name}/{file}')
    return len(hashes)


def verify_prefix(a, b, cut, ticks):
    if cut <= 0 or cut % ticks:
        raise ValueError('Misaligned checkpoint')
    for key, left, right, limit in zip(('physics', 'Q', 'controls', 'H'), a, b,
                                        (cut, cut//ticks+1, cut//ticks+1, 4)):
        if len(left) < limit or len(right) < limit or not np.array_equal(left[:limit], right[:limit]):
            raise ValueError(f'Changed pre-decision {key}')


def trace(root, spec, law):
    n, us, mu, shift = spec
    path = root/folder(spec, law)
    r, _ = inspect(path)
    meta = read(path/'result.json')
    with np.load(path/'path.npz') as k, np.load(path/'physics.npz') as d:
        q, h, a, controls = k['Q'], k['H'], d['rows'], d['controls']
    if ((r['mesh'], r['us'], r['mu'], r['shift']) != spec or meta['arm'] != 'C7'
            or meta['profile'] != (BASE if law == 'fixed' else law)
            or meta['params'] != [8, 36, 2, 17] or meta['angle'] != .418
            or meta['transfer_bias_mm'] != [4, 4] or meta['command_mm'] != list(FIXED)
            or meta.get('grip_depth_mm', 0.) or meta['target_mm'] != [21, -32]):
        raise ValueError('Unexpected settings in '+path.name)
    s = meta['phase_start']
    cut, ticks = s['lower'], 5000//us
    history = a[cut-40000//us:cut]
    proposed, sensor = action(history, us, 'feedback' if law == 'fixed' else law)
    dx, dy = proposed if law == 'vector' else (0. if law == 'fixed' else proposed, 0.)
    if (dx, dy) != (meta.get('lower_x_mm', 0.), meta.get('lower_y_mm', 0.)) or (law != 'fixed' and meta['lower_sensor'] != sensor):
        raise ValueError('Unable to reproduce action')
    expected_q, _, names, expected_ctrl, board = trajectory(
        'C7', shift, .418, 180, FIXED, 8, (4, 4), lower_x=dx, lower_y=dy)
    if (len(a) != ticks*len(names) or any(names.index(k)*ticks != v for k, v in s.items())
            or not np.array_equal(q, expected_q) or not np.array_equal(board, h)
            or not np.array_equal(controls, expected_ctrl)):
        raise ValueError('Joint or control trajectory changed')
    b = a[s['lift']:s['release']]
    final = a[-100000//us:]
    stable = bool(np.all(final[:, 7] == 1) and not final[:, 0].any() and np.ptp(final[:, 3:6], axis=0).max() < .2)
    if stable != r['stable']:
        raise ValueError('Unconfirmed stability')
    free = np.flatnonzero(a[s['release']:, 0] == 0)
    r.update(steps=len(a), law=law, cohort=group(spec), checkpoint_step=cut, residual_mm=dx, residual_y_mm=dy,
             x_error_mm=sensor['x_error_mm'], deflection_y_mm=sensor['deflection_y_mm'],
             slip_mm_s=sensor['slip_mm_s'], dual=sensor['dual'], gate=sensor['weight'],
             pre_open_x_mm=b[-1, 3], pre_open_y_mm=b[-1, 4],
             first_free_ms=(int(free[0])+1)*us/1000 if free.size else '',
             uninterrupted=bool(np.all(b[:, 0] == 2)), lift_mm=meta['lift_mm'],
             travel_mm=meta['travel_mm'], samples=read(path/'audit.json')['samples'])
    return r, (a, q, controls, h)


def pair(rows, i):
    a, b = rows[:2]
    comparison = {r['law']: r for r in rows}
    c = comparison.get('constant')
    v = comparison.get('vector')
    return dict(case=i, cohort=a['cohort'], mesh=a['mesh'], us=a['us'], mu=a['mu'], shift=a['shift'],
                fixed_mm=a['error_mm'], feedback_mm=b['error_mm'], gain_mm=a['error_mm']-b['error_mm'],
                vector_mm=v['error_mm'] if v else '', vector_pass=v['qualified'] if v else '',
                vector_dy_mm=v['residual_y_mm'] if v else '',
                constant_mm=c['error_mm'] if c else '', fixed_pass=a['qualified'], feedback_pass=b['qualified'],
                constant_pass=c['qualified'] if c else '', dx_mm=b['residual_mm'], slip_mm_s=b['slip_mm_s'],
                matched_steps=a['checkpoint_step'], baseline=a['id'], candidate=b['id'])


def delay_probe(i, rows, cut):
    # Only replay decisions; no delayed physical endpoints are inferred.
    us = CASES[i][1]
    for ms in (0, 5, 10, 15, 18, 20):
        end = cut-ms*1000//us
        start = end-40000//us
        if start < 0 or end > len(rows):
            raise ValueError('Incomplete observation window')
        delta, obs = action(rows[start:end], us, 'vector')
        if ms == 0:
            nominal = delta
        yield dict(case=i, lag_ms=ms, x_mm=delta[0], y_mm=delta[1],
                   command_change_mm=np.linalg.norm(np.subtract(delta, nominal)),
                   slip_mm_s=obs['slip_mm_s'], weight=obs['weight'])


def analyze(root, previous=None):
    expected = {folder(spec, law) for i, spec in enumerate(CASES) for law in laws(i)}
    for filename in FILES:
        got = {f.parent.name for f in root.glob('*/'+filename)}
        if got != expected:
            raise ValueError(f'Missing or extra {filename}: {got ^ expected}')
    history_count = provenance(previous, root) if previous else None
    rows, pairs, delayed = [], [], []
    for i, spec in enumerate(CASES):
        case = []
        for law in laws(i):
            r, record = trace(root, spec, law)
            if law == 'fixed':
                reference = record
                delayed.extend(delay_probe(i, record[0], r['checkpoint_step']))
            else:
                verify_prefix(reference, record, r['checkpoint_step'], 5000//spec[1])
                if r['residual_mm'] == 0. and any(not np.array_equal(x, y) for x, y in zip(reference, record)):
                    raise ValueError('Zero action unexpectedly changed the simulation')
            case.append(r)
        pairs.append(pair(case, i))
        rows.extend(case)
    counts = {k: sum(bool(r[k]) for r in rows) for k in
              ('geometry', 'contact', 'qualified', 'stable', 'uninterrupted')}
    out = dict(total=len(rows), previous_manifest=history_count, checks=counts,
               steps=sum(r['steps'] for r in rows), poses=sum(r['samples'] for r in rows))
    for key in ('all', 'calibration', 'new_start', 'resolution', 'guard', 'constant_subset'):
        subset = [r for r in pairs if key == 'all' or r['cohort'] == key or
                  (key == 'constant_subset' and r['constant_mm'] != '')]
        out[key] = dict(pairs=len(subset), fixed=sum(r['fixed_pass'] for r in subset),
                        feedback=sum(r['feedback_pass'] for r in subset),
                        median_gain_mm=np.median([r['gain_mm'] for r in subset]))
    out['constant_subset']['constant'] = sum(r['constant_pass'] for r in pairs if r['constant_mm'] != '')
    vector = [r for r in pairs if r['vector_mm'] != '' and r['constant_mm'] != '']
    out['vector_subset'] = {law: sum(r[law+'_pass'] for r in vector)
                            for law in ('fixed', 'constant', 'feedback', 'vector')}
    out['vector_subset']['cases'] = len(vector)
    extra = [r for r in pairs if r['vector_mm'] != '' and r['constant_mm'] == '']
    out['vector_extra'] = {law: sum(r[law+'_pass'] for r in extra)
                           for law in ('fixed', 'feedback', 'vector')}
    out['vector_extra']['cases'] = len(extra)
    write_csv(root/'delay_probe.csv', delayed)
    write_csv(root/'runs.csv', rows)
    write_csv(root/'pairs.csv', pairs)
    (root/'summary.json').write_text(json.dumps(out, indent=2, allow_nan=False), encoding='utf8')
    return pairs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--previous', type=Path)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--import-controls', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.import_controls:
        if not args.previous:
            parser.error('--import-controls needs --previous')
        root.mkdir(exist_ok=True, parents=True)
        print(provenance(args.previous, root, copy=True))
    else:
        if not args.verify:
            root.mkdir(exist_ok=False, parents=True)
            if args.previous:
                provenance(args.previous, root, copy=True)
            for i, spec in enumerate(CASES):
                choices = [k for k in laws(i) if not (args.previous and i in ARCHIVE and k == 'fixed')]
                run(root, spec, choices)
        pairs = analyze(root, args.previous)
        from show_adaptive import publish
        publish(root, pairs)

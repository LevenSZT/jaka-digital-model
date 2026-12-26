"""Read-only reconstruction of v29 command timing, motion and paired contacts."""
import argparse
from pathlib import Path
import numpy as np
from standby import FAULTS, standby, PRESETS, OFFSET
from bench29 import verify
from candidate import SECOND
from pairs import condition, response, METHODS, SPECS
from live import arrays, verify_prefix, inspect, ProjectedPlan, dispatch
from station_cases import read, digest, dump, validate
from verify_station import audit, extremes
from protocol import write_csv
from incremental import original
from packets import window


def calibrate(root):
    ends = []
    for key in ('center_P', 'novel1_P', 'novel2_P'):
        path = validate(root, PRESETS[key])
        info = read(path/'result.json')
        ends.append(np.subtract(info['target_mm'], info['end_mm'][:2]))
    return tuple(np.rint(np.mean(ends, axis=0)))


def fault_audit(root, previous):
    verify(root)
    if calibrate(root) != OFFSET:
        raise ValueError('Calibration changed')
    models = {}
    rows = []
    for key in FAULTS + ('novel1_P','center_P'):
        old = audit(previous, key, models)
        new = audit(root, key, models, standby=standby)
        if key in FAULTS:
            if (old['action'] != new['action'] or old['scheduled_us'] is not None
                    or new['scheduled_us'] != 20000 or new['verified_prefix'] != 24200):
                raise ValueError('Fault path not exercised: '+key)
        rows.append(dict(**new, old_mm=old['error_mm'], old_passed=old['passed'],
                         old_action=old['action']))
    write_csv(root/'faults.csv', rows)
    return rows


def matched(root, name, method, record, base):
    center = name == 'center'
    c = PRESETS['center_P'] if center else condition(name)
    folder = root/('candidate' if method == 'second' else 'pairs')/name
    path = folder/record['path']
    if path.resolve().parent != folder.resolve():
        raise ValueError('Changed path')
    for file in ('result.json','physics.npz','path.npz','frames.json','audit.json'):
        if digest(path/file) != record['hashes'][file]:
            raise ValueError('Changed file '+file)
    rec, _ = inspect(path)
    info = read(path/'result.json')
    geo = read(path/'audit.json')
    a, q, ctrl, h = data = arrays(path)
    cut = info['phase_start']['lower']
    if (len(a), len(q), cut, info['release_index'], info['dt'], info['mesh'],
            info['mu'], info['pickup_shift_mm'], info['angle'], info['params'],
            info['command_mm'], info['transfer_bias_mm']) != (
            45250, 906, 24000, 25800, .0001, 9, c['mu'], c['shift'], .418,
            [8,36,2,17], [-1,-6.95], [4,4]):
        raise ValueError('Unmatched physics')
    obs = window(base[0][:cut+100], cut, 100, dispatch(c)[1])
    xy, sensor = response(obs, c)
    command, wait = {'base': ((0.,0.),0), 'backup': (OFFSET,20),
                     'feedback': (xy,15), 'second': (SECOND,20)}[method]
    if (record['command'] != list(command) or record['wait'] != wait
            or record['error'] != rec['error_mm'] or record['passed'] != rec['qualified']
            or [info.get('lower_x_mm', 0.),info.get('lower_y_mm', 0.)] != list(command)
            or info.get('lower_sensor', {}) != (sensor if method == 'feedback' else {})):
        raise ValueError('Observation, decision or outcome changed')
    prefix = cut + wait*10 if any(command) else len(a)
    verify_prefix(base, data, prefix, 50)
    if method == 'feedback':
        model = ProjectedPlan(c['shift'])
        model.prepare(root/'models', wait)
        plan = model.solve(command, wait)
    else:
        plan = original(c['shift'], wait, command)
    for actual, expected in zip((q,ctrl,h,ctrl,h,q[:,11:]),
                                (plan[0],plan[3],plan[4],base[2],base[3],base[1][:,11:])):
        np.testing.assert_array_equal(actual, expected)
    spec = extremes(q, h, info, command, wait//5)
    if (not geo['passed'] or geo['arm_gap_mm'] < 2 or geo['fixture_gap_mm'] <= 0
            or min(geo['ratios']) < .01 or spec['speed_ratio'] > 1
            or spec['min_margin_deg'] < 0 or spec['tcp_error_mm'] > .001):
        raise ValueError('Geometry violation')
    return dict(group=name, method=method, shift=c['shift'], mu=c['mu'], seed=c['seed'],
                slip_mm_s=sensor['slip_mm_s'], weight=sensor['weight'], x_cmd_mm=command[0],
                y_cmd_mm=command[1], wait_ms=wait, verified_prefix=prefix, steps=len(a),
                passed=rec['qualified'], failure=rec['failure'], error_mm=rec['error_mm'],
                stable100=rec['stable'], revocations=rec['revoked'], samples=geo['samples'],
                gap_mm=geo['arm_gap_mm'], fixture_mm=geo['fixture_gap_mm'],
                axis_mm=geo['max_rcm_mm'], min_ratio=min(geo['ratios']), **spec)


def review(root, previous):
    faults = fault_audit(root, previous)
    pairs = []
    for name in SPECS:
        parent = root/'pairs'/name
        index = read(parent/'cases.json')
        base = arrays(parent/index['base']['path'])
        for method in METHODS:
            pairs.append(matched(root,name,method,index[method],base))
        record = read(root/'candidate'/name/'trial.json')
        pairs.append(matched(root,name,'second',record,base))
    center = matched(root,'center','second',read(root/'candidate/center/trial.json'),
                     arrays(validate(root, PRESETS['center_P'])))
    write_csv(root/'comparisons.csv', pairs+[center])
    rows = faults+pairs+[center]
    result = dict(runs=len(rows), fault_pass=sum(r['passed'] for r in faults[:len(FAULTS)]),
                  pair_pass={m:sum(r['passed'] for r in pairs if r['method']==m)
                             for m in (*METHODS,'second')}, center_second_mm=center['error_mm'],
                  steps=sum(r['steps'] for r in rows), samples=sum(r['samples'] for r in rows),
                  stable100=sum(r['stable100'] for r in rows),
                  revocations=sum(r['revocations'] for r in rows),
                  min_gap_mm=min(r['gap_mm'] for r in rows),
                  min_fixture_mm=min(r['fixture_mm'] for r in rows),
                  max_rcm_mm=max(r['axis_mm'] for r in rows),
                  min_ratio=min(r['min_ratio'] for r in rows),
                  max_speed_ratio=max(r['speed_ratio'] for r in rows),
                  min_margin_deg=min(r['min_margin_deg'] for r in rows))
    dump(root/'summary.json', result)
    print(result)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('station', type=Path)
    args = ap.parse_args()
    review(args.out.resolve(), args.station.resolve())

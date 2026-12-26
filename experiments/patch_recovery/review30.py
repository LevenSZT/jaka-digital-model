"""Reconstruct timing and link sensor replays to measured physics, never interpolate landings."""
import argparse
from pathlib import Path
import numpy as np
from recovery import (SPECS, SEEDS, MOVES, FAULTS, PRESETS, POLL, SEQ, END,
                      choose, packets)
from trials import validate_design
from online import verify
from live import inspect, arrays, verify_prefix
from incremental import original
from protocol import digest, dump, read, write_csv
from verify_station import audit, extremes
from packets import noisy

CONTROLS = ('center_P','novel1_P')


def independent(history, packet, seed):
    if (packet['seq'] != 7 or packet['stamp'] != -5000 or packet['boundary']
            or packet['arrival'] is None or not -5000 <= packet['arrival'] <= 15000):
        raise ValueError('Invalid timestamp or arrival')
    sample = noisy(history, 100, packet, seed)
    tail = sample[300:]
    if not np.all(tail[:,0] == 2):
        raise ValueError('Lost contact')
    slip = float(tail[:,13].mean())
    return ('base' if slip >= 3.30 else 'strong'), slip


def reconstruct(c, stream, prefix, event):
    key, slip = independent(prefix[-400:], stream[7], c['seed'])
    cost = event['selection_us']
    if type(cost) is not int or not 0 <= cost <= 5000:
        raise ValueError('Missed recovery deadline')
    cmd = MOVES[key]
    expected = dict(seq=7, arrival_us=stream[7]['arrival'], stamp_us=-5000, poll_us=15000,
                    selection_us=cost, method=key, slip_mm_s=slip)
    return cmd, original(c['shift'],20,cmd), expected


def check_station(root, keys):
    verify(root)
    validate_design(root)
    models = {}
    rows = []
    for key in keys:
        row = audit(root,key,models,recovery=reconstruct)
        log = read(root/'records'/key/'events.json')['event']
        if key in FAULTS and 'recovery' not in log:
            raise ValueError('Fault not exercised: '+key)
        details = log.get('recovery',{})
        rows.append(dict(**row, method=details.get('method','primary'),
                         backup_slip_mm_s=details.get('slip_mm_s'),
                         selection_us=details.get('selection_us')))
    return rows


def validate_trial(root, group, method, idx, base, *, condition=None, seed=SEEDS[0], observer=None):
    parent = root/'trials'/group
    path = parent/idx['path']
    if path.resolve().parent != parent.resolve():
        raise ValueError('Unexpected directory')
    for f in ('audit.json','physics.npz','path.npz','frames.json','result.json'):
        if digest(path/f) != idx['hashes'][f]:
            raise ValueError('Changed data: '+f)
    info, geo = read(path/'result.json'), read(path/'audit.json')
    rec,_ = inspect(path)
    a,q,controls,h = data = arrays(path)
    mu,shift = SPECS[group] if condition is None else condition
    if (len(a),len(q),info['phase_start']['lower'],info['release_index'],info['mu'],
        info['pickup_shift_mm'],info['dt'],info['mesh'],info['params'],info['angle'],
        info['transfer_bias_mm'],info['command_mm']) != (
            45250,906,24000,25800,mu,shift,.0001,9,[8,36,2,17],.418,[4,4],[-1,-6.95]):
        raise ValueError('Unmatched condition')
    cmd = MOVES[method]
    if (tuple([info['lower_x_mm'],info['lower_y_mm']]) != cmd or
            idx['passed'] != rec['qualified'] or idx['error'] != rec['error_mm']):
        raise ValueError('Changed outcome')
    verify_prefix(base,data,24200,50)
    plan = original(shift,20,cmd)
    for x,y in zip((q,controls,h,q[:,11:],controls,h),
                   (plan[0],plan[3],plan[4],base[1][:,11:],base[2],base[3])):
        np.testing.assert_array_equal(x,y)
    metrics = extremes(q,h,info,cmd,4)
    if (not geo['passed'] or geo['fixture_gap_mm']<=0 or geo['arm_gap_mm']<2
        or min(geo['ratios'])<.01 or metrics['min_margin_deg']<0
        or metrics['speed_ratio']>1 or metrics['tcp_error_mm']>.001):
        raise ValueError('Rejected geometry')
    online = info['profile'] == group+'_adaptive'
    if online:
        stream = packets(PRESETS['loss_P'])
        if observer is None:
            key,slip = independent(a[23550:23950],stream[7],seed)
            expected = dict(method=key,slip_mm_s=slip)
        else:
            expected = observer(a[23550:23950],stream,seed)[1]
        if method != expected['method'] or info['lower_sensor'] != expected:
            raise ValueError('Online choice does not match packet')
    elif info['lower_sensor'] or info['profile'] != group+'_'+method:
        raise ValueError('Counterfactual label changed')
    return dict(group=group, mu=mu, shift=shift, method=method, online=online,
                passed=rec['qualified'], failure=rec['failure'], error_mm=rec['error_mm'],
                stable100=rec['stable'], revocations=rec['revoked'], steps=len(a),
                samples=geo['samples'], gap_mm=geo['arm_gap_mm'], fixture_mm=geo['fixture_gap_mm'],
                min_ratio=min(geo['ratios']),axis_mm=geo['max_rcm_mm'],**metrics)


def replay(group, data, measured):
    # All five trigger paths were exercised at center. Here only packet delivery
    # and selection are replayed, conditional on the fault having occurred.
    history = data[0][23550:23950]
    out = []
    for seed in SEEDS:
        for key in FAULTS:
            stream = packets(dict(PRESETS[key],seed=seed))
            method,slip = choose(history,stream,seed)
            if (method,slip) != independent(history,stream[7],seed):
                raise ValueError('Selection differs')
            row = measured[method]
            out.append(dict(group=group, seed=seed, trigger=key, seq=SEQ,
                            arrival_us=stream[SEQ]['arrival'], poll_us=POLL,
                            effective_us=END,slip_mm_s=slip, method=method,
                            error_mm=row['error_mm'], passed=row['passed']))
    return out


def review(root):
    station = check_station(root, FAULTS+CONTROLS)
    write_csv(root/'faults.csv',station)
    trials, decisions, groups = [],[],[]
    for group in SPECS:
        parent = root/'trials'/group
        index = read(parent/'index.json')
        base = arrays(parent/index['base']['path'])
        measured = {m:validate_trial(root,group,m,index[m],base) for m in MOVES}
        if sum(r['online'] for r in measured.values()) != 1:
            raise ValueError('Missing online decision')
        trials.extend(measured.values())
        events = replay(group,base,measured)
        decisions.extend(events)
        subset = [e for e in events if e['trigger']=='loss_P']
        if any(len({e['method'] for e in events if e['seed']==s})!=1 for s in SEEDS):
            raise ValueError('Unexpected fault dependence')
        groups.append(dict(group=group,mu=SPECS[group][0],shift=SPECS[group][1],
                    **{m:r['error_mm'] for m,r in measured.items()},
                    choice=subset[0]['method'], adaptive=subset[0]['error_mm'],
                    strong_count=sum(e['method']=='strong' for e in subset),
                    success_count=sum(e['passed'] for e in subset),
                    min_slip=min(e['slip_mm_s'] for e in subset),
                    max_slip=max(e['slip_mm_s'] for e in subset)))
    write_csv(root/'physics.csv', trials)
    write_csv(root/'replay.csv', decisions)
    write_csv(root/'groups.csv', groups)
    rows = trials + station
    result = dict(runs=len(rows), represented_steps=sum(r['steps'] for r in rows),
                  samples=sum(r['samples'] for r in rows),
                  fault_pass=sum(r['passed'] for r in station[:len(FAULTS)]),
                  actions={m:sum(r['passed'] for r in trials if r['method']==m) for m in MOVES},
                  adaptive_pass=sum(r['passed'] for r in trials if r['online']),
                  replay_rows=len(decisions), paired_seeds=len(groups)*len(SEEDS),
                  paired_pass=sum(r['success_count'] for r in groups),
                  stable100=sum(r['stable100'] for r in rows),
                  revocations=sum(r['revocations'] for r in rows),
                  min_gap_mm=min(r['gap_mm'] for r in rows),
                  min_fixture_mm=min(r['fixture_mm'] for r in rows),
                  max_rcm_mm=max(r['axis_mm'] for r in rows),
                  min_ratio=min(r['min_ratio'] for r in rows),
                  max_speed_ratio=max(r['speed_ratio'] for r in rows),
                  min_margin_deg=min(r['min_margin_deg'] for r in rows))
    dump(root/'summary.json',result)
    print(result)


def browser_audit(root, jid):
    verify(root)
    validate_design(root)
    key = read(root/'browser'/jid/'done.json')['key']
    if key not in PRESETS or PRESETS[key]['lag'] < 10:
        raise ValueError('Unexpected station job')
    result = audit(root,key,{},jid,recovery=reconstruct)
    dump(root/('browser_'+jid+'.json'), result)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--browser', type=str)
    args = parser.parse_args()
    if args.browser:
        import re
        if not re.fullmatch('[0-9a-f]{16}',args.browser):
            parser.error('Expected a station job id')
        browser_audit(args.root.resolve(),args.browser)
    else:
        review(args.root.resolve())

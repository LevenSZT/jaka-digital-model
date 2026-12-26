"""Reconstruct decisions, count physical trials separately from paired sensor replays."""
import argparse
from pathlib import Path
import numpy as np
from boundary import (POINTS, NOISE, FAILURES, validate, candidate, fault_stream,
                      PRESETS, choose, packets, digest, dump, read)
from review30 import validate_trial, independent, arrays, write_csv
from recovery import MOVES


def rejection_records(root, name, base):
    parent = root/'rejected'/name
    rows = []
    for fault in FAILURES:
        rec = read(parent/(fault+'.json'))
        path = parent/(fault+'.npy')
        stream = fault_stream(PRESETS['loss_P'],fault)
        expected = 24150 if fault == 'both_missing' else 150
        if (rec['fault'] != fault or rec['poll_us'] != 15000 or rec['command'] is not None
                or rec['packets'] != stream or rec['sha256'] != digest(path)
                or rec['completed'] or rec['accepted'] or rec['recorded_steps'] != expected
                or rec['reason'] != 'No unique pre-transfer packet'
                or stream[7]['arrival'] != (None if fault == 'both_missing' else 15001)
                or any(p['arrival'] is not None for p in stream[8:11])):
            raise ValueError('Invalid rejection evidence')
        np.testing.assert_array_equal(np.load(path, allow_pickle=False),base[0][24150-expected:24150])
        rows.append(dict(group=name, fault=fault, stamp_us=-5000, arrival_us=stream[7]['arrival'],
                         poll_us=15000, verified_steps=expected, result='rejected',completed=False))
    return rows


def replay(name, base, records):
    history = base[0][23550:23950]
    stream = packets(PRESETS['loss_P'])
    rows = []
    for seed in NOISE:
        branch, slip = choose(history,stream,seed)
        if (branch,slip) != independent(history,stream[7],seed):
            raise ValueError('Inconsistent measurement')
        alt = candidate(slip)
        rows.append(dict(group=name,seed=seed,slip=slip,original=branch,alternative=alt,
                         original_ok=records[branch]['passed'],band_ok=records[alt]['passed'],
                         original_mm=records[branch]['error_mm'],band_mm=records[alt]['error_mm']))
    return rows


def summarize(name, records, rows):
    first = rows[0]
    if not records[first['original']]['online'] or sum(v['online'] for v in records.values())!=1:
        raise ValueError('Physical action mismatch')
    return dict(group=name,mu=POINTS[name][0],shift=POINTS[name][1],
                **{k:r['error_mm'] for k,r in records.items()},
                initial=first['original'],initial_mm=first['original_mm'],
                physical_pass=first['original_ok'],min_slip=min(r['slip'] for r in rows),
                max_slip=max(r['slip'] for r in rows),
                changes=sum(r['original']!=first['original'] for r in rows),
                strong_count=sum(r['original']=='strong' for r in rows),
                fixed_count=sum(r['alternative']=='fixed' for r in rows),
                original_ok=sum(r['original_ok'] for r in rows),
                band_ok=sum(r['band_ok'] for r in rows),
                all_failed=not any(r['passed'] for r in records.values()))


def review(root):
    validate(root)
    physical, groups, rejected, decisions = [], [], [], []
    for name, condition in POINTS.items():
        parent = root/'trials'/name
        index = read(parent/'index.json')
        path = parent/index['base']['path']
        if path.resolve().parent != parent.resolve() or set(index)!=set(MOVES):
            raise ValueError('Invalid trajectory index')
        base = arrays(path)
        records = {m:validate_trial(root,name,m,index[m],base,condition=condition,seed=NOISE[0])
                   for m in MOVES}
        physical.extend(records.values())
        rejected.extend(rejection_records(root,name,base))
        rows = replay(name,base,records)
        decisions.extend(rows)
        groups.append(summarize(name,records,rows))
    for key,rows in [('physics',physical),('rejected',rejected),('decisions',decisions),('groups',groups)]:
        write_csv(root/(key+'.csv'),rows)
    result = dict(traces=len(physical), rejected=len(rejected), groups=len(groups),
                  passed=sum(g['physical_pass'] for g in groups),
                  actions={m:sum(r['passed'] for r in physical if r['method']==m) for m in MOVES},
                  noise_pairs=len(decisions), baseline=sum(g['original_ok'] for g in groups),
                  alternative=sum(g['band_ok'] for g in groups),
                  switching=[g['group'] for g in groups if g['changes']],
                  unsolved=[g['group'] for g in groups if g['all_failed']],
                  stable=sum(r['stable100'] for r in physical),
                  samples=sum(r['samples'] for r in physical),
                  gap_mm=min(r['gap_mm'] for r in physical),
                  fixture_mm=min(r['fixture_mm'] for r in physical),
                  max_rcm_mm=max(r['axis_mm'] for r in physical),
                  min_ratio=min(r['min_ratio'] for r in physical),
                  min_margin_deg=min(r['min_margin_deg'] for r in physical),
                  speed_fraction=max(r['speed_ratio'] for r in physical))
    dump(root/'summary.json',result)
    print(result)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    review(ap.parse_args().root.resolve())

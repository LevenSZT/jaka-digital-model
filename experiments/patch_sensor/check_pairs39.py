"""Validate independent shards without modifying the original experiment."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from scipy.stats import binomtest

from batch38 import specification, ARMS, save
from paired39 import protocol
from review38 import compare, read, row


def plan(first, count):
    return json.loads(json.dumps(specification(first, count)))


def verify_trial(t, case, channel, method):
    if (t['case'], t['profile'], t['filtering'], t['mode']) != (case, channel, method, 'fast'):
        raise ValueError('Unmatched case, estimator or mode')
    if type(t['passed']) is not bool:
        raise ValueError('Invalid status')
    if t.get('result') is None:
        if t['passed'] or not t.get('rejected', {}).get('reason'):
            raise ValueError('Missing rejection')
        return
    checks = t['result']['checks']
    required = {f'{i}_{name}' for i in (1, 2) for name in
                ('lift','hold','seated','clearance','landing','contacts','heading','release')}
    if (set(checks) != required or any(type(v) is not bool for v in checks.values())
            or all(checks.values()) != t['passed'] or 'rejected' in t):
        raise ValueError('Invalid joint acceptance')


def assemble(base, destination):
    original, extra = base/'paired', base/'remaining'
    expected = plan(38001, 20)
    if read(original/'protocol.json') != expected or read(extra/'protocol.json') != plan(38011, 10):
        raise ValueError('Protocol mismatch')
    target = destination/'paired'
    target.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for case in expected['cases']:
        for channel, method in ARMS:
            name = f"{case['seed']}_{channel}_{method}.json"
            sources = [d/name for d in (original, extra) if (d/name).exists()]
            if len(sources) != 1:
                raise ValueError(f'Missing or duplicate: {name}')
            src, = sources
            payload = src.read_bytes()
            verify_trial(json.loads(payload), case, channel, method)
            with (target/name).open('xb') as f:
                f.write(payload)
            manifest[name] = dict(source=src.parent.name, sha256=sha256(payload).hexdigest())
    save(target/'protocol.json', expected)
    compare(destination)
    save(destination/'manifest.json', manifest)


def difference(first, second):
    if not first or set(first) != set(second):
        raise ValueError('Unpaired seeds')
    wins, losses, both, neither = [], [], [], []
    for seed in sorted(first):
        a, b = first[seed]['passed'], second[seed]['passed']
        (both if a and b else losses if a else wins if b else neither).append(seed)
    n = len(wins) + len(losses)
    summary = dict(n=len(first), median_only=wins, latest_only=losses, neither=neither,
                   both=len(both), exact_p=binomtest(len(wins), n).pvalue if n else 1.)
    if both:
        for unit in ('mm','deg'):
            def maximum(record):
                return max(abs(record[obj+'_'+unit]) for obj in ('orange','green'))
            pairs = [(maximum(first[i]), maximum(second[i])) for i in both]
            summary[unit] = dict(latest=mean(x for x,y in pairs), median=mean(y for x,y in pairs),
                                 median_better=sum(y<x for x,y in pairs))
    return summary


def analyze(base, control, destination):
    if read(control/'protocol.json') != protocol() or read(base/'paired/protocol.json') != plan(38001,20):
        raise ValueError('Protocol drift')
    destination.mkdir(parents=True, exist_ok=False)
    groups = {}
    for channel, method in (*ARMS, ('mixed','latest')):
        source = control if (channel, method) not in ARMS else base/'paired'
        group = groups[channel,method] = {}
        for case in protocol()['cases']:
            seed = case['seed']
            path = source/f'{seed}_{channel}_{method}.json'
            verify_trial(read(path), case, channel, method)
            group[seed] = row(path)
    rows = [r for group in groups.values() for r in group.values()]
    with (destination/'all.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    summary = {c:difference(groups[c,'latest'],groups[c,'median']) for c in ('mixed','stress')}
    summary['passed'] = {c+'_'+m:sum(r['passed'] for r in g.values()) for (c,m),g in groups.items()}
    save(destination/'statistics.json', summary)
    print(summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('base', type=Path)
    p.add_argument('destination', type=Path)
    p.add_argument('--control', type=Path)
    a = p.parse_args()
    if a.control:
        analyze(a.base, a.control, a.destination)
    else:
        assemble(a.base, a.destination)

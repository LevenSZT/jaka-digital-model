"""Freeze a fresh run, then integrate three matched trajectories per condition."""
import argparse
import json
from pathlib import Path
from recovery import SPECS, SEEDS, MOVES, PRESETS, design, choose, packets, POLL, STEP
from live import simulate, check, inspect, arrays, verify_prefix
from protocol import read, dump, digest
from incremental import original


def freeze(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root/'design.json').open('x',encoding='utf8') as f:
        json.dump(dict(**design(), policy_sha256=digest(Path(__file__).with_name('recovery.py'))),
                  f, indent=2)


def validate_design(root):
    saved = read(root/'design.json')
    current = dict(**design(), policy_sha256=digest(Path(__file__).with_name('recovery.py')))
    if saved != json.loads(json.dumps(current)):
        raise ValueError('Frozen experiment changed')


def run(root, name):
    validate_design(root)
    run_matched(root, name, SPECS[name], SEEDS[0], {})


def run_matched(root, name, condition, seed, cache):
    """Allow a separate frozen experiment to reuse the same transfer checkpoint."""
    mu, shift = condition
    case = dict(PRESETS['loss_P'], mu=mu, shift=shift, seed=seed)
    parent = root/'trials'/name
    parent.mkdir(parents=True, exist_ok=False)
    index = {}
    bank = {k: original(shift, 20 if any(xy) else 0, xy) for k,xy in MOVES.items()}
    stream = packets(case)
    # Exercise the actual physics callback for the first seed. Also simulate
    # counterfactual actions, so other seeds can be compared without new physics.
    def observe(history):
        method, slip = choose(history, stream, case['seed'])
        return MOVES[method], dict(method=method, slip_mm_s=slip)

    def select(xy, ms):
        if ms != POLL//1000:
            raise ValueError('Bad poll')
        return bank[next(k for k,v in MOVES.items() if v == xy)]

    for label in ('adaptive', *MOVES):
        if label in index:
            continue
        if label == 'adaptive':
            options = dict(lower_controller=observe, lower_solver=select, lower_wait_ms=POLL//1000,
                           observation_age_ms=(POLL+STEP)//1000)
        else:
            options = dict(lower_controller=lambda _: (MOVES[label],{}),
                           lower_solver=select, lower_wait_ms=POLL//1000)
        path = simulate(parent, dict(case, id=name+'_'+label), cache, **options)
        if not check(path)['passed']:
            raise ValueError('Geometry failed')
        info = read(path/'result.json')
        method = info['lower_sensor']['method'] if label == 'adaptive' else label
        data = arrays(path)
        if not index:
            first = data
        verify_prefix(first, data, 24200, 50)
        plan = bank[method]
        for actual, expected in zip(data[1:], (plan[0],plan[3],plan[4])):
            if not (actual == expected).all():
                raise ValueError('Plan mismatch')
        rec, _ = inspect(path)
        index[method] = dict(path=path.name, passed=rec['qualified'], error=rec['error_mm'],
                             hashes={p.name:digest(p) for p in path.iterdir() if p.is_file()})
        dump(parent/'index.json', index)
        print(name, method, rec['error_mm'], rec['failure'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('case', choices=['freeze', *SPECS])
    args = parser.parse_args()
    if args.case == 'freeze':
        freeze(args.root)
    else:
        run(args.root.resolve(), args.case)

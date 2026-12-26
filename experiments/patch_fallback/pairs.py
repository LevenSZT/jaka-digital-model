"""Matched C7 tests at fixed simulated times. No wall-clock deadline claims."""
import argparse
from pathlib import Path
import numpy as np
from standby import standby, PRESETS, validate
from live import dispatch, feedback, ProjectedPlan, verify_prefix, simulate, check, inspect, arrays
from protocol import dump, digest, read
from packets import window

# Frozen before running. Never select a command from a measured landing.
SPECS = {
    'A': (.79, 1.10, 2901),
    'B': (.82, 1.10, 2902),
    'C': (.81, 1.15, 2903),
    'D': (.87, .95, 2904),
}
METHODS = ('base', 'backup', 'feedback')


def condition(name):
    mu, shift, seed = SPECS[name]
    return dict(PRESETS['center_P'], mu=mu, shift=shift, seed=seed, group=name)


def response(history, c):
    event = dispatch(c)[1]
    if event['poll'] != 10000 or event['stamp'] != 0:
        raise ValueError('Expected a boundary measurement at +10 ms')
    return feedback(history, c, event)


def compare(out, station, name):
    c = condition(name)
    validate(station, PRESETS['center_P'])
    parent = out/'pairs'/name
    parent.mkdir(parents=True, exist_ok=False)
    model = ProjectedPlan(c['shift'])
    model.prepare(station/'models', 15)
    xy, queued = standby(c['shift'])
    cache = {}
    records = {}
    for method in METHODS:
        cmd = (0., 0.)
        plan = model.base
        wait = 0
        options = {}
        if method == 'backup':
            cmd, plan, wait = xy, queued, 20
            options.update(lower_controller=lambda _: (cmd, {}), lower_wait_ms=wait)
        if method == 'feedback':
            wait = 15

            def observe(history):
                nonlocal cmd, plan
                cmd, meta = response(history, c)
                plan = model.solve(cmd, wait)
                return cmd, meta
            options.update(lower_controller=observe, lower_wait_ms=10, observation_age_ms=10)
        if options:
            options['lower_solver'] = lambda coords, poll: plan
        path = simulate(parent, dict(c, id=name+'_'+method), cache, **options)
        if not check(path)['passed']:
            raise ValueError('Invalid geometry')
        data = arrays(path)
        if method == 'base':
            base = data
            cut = read(path/'result.json')['phase_start']['lower']
        verify_prefix(base, data, cut+wait*10 if any(cmd) else len(data[0]), 50)
        for actual, expected in zip(data[1:], (plan[0], plan[3], plan[4])):
            np.testing.assert_array_equal(actual, expected)
        rec, _ = inspect(path)
        records[method] = dict(path=path.name, command=cmd, wait=wait, error=rec['error_mm'],
                               passed=rec['qualified'], hashes={p.name:digest(p) for p in path.glob('*')
                                                               if p.is_file()})
        dump(parent/'cases.json', records)
        print(name, method, cmd, rec['error_mm'], rec['failure'], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('station', type=Path)
    ap.add_argument('name', choices=list(SPECS))
    args = ap.parse_args()
    compare(args.out.resolve(), args.station.resolve(), args.name)

"""Secondary exploratory candidate after seeing pair failures. Not a holdout."""
import argparse
from pathlib import Path
from pairs import condition, SPECS
from standby import PRESETS
from live import simulate, check, inspect
from protocol import dump, digest
from incremental import original

# X at the boundary of the calibrated interval, Y close to nominal feedback.
SECOND = (-3.5, -2.6)


def run(root, name):
    c = PRESETS['center_P'] if name == 'center' else condition(name)
    plan = original(c['shift'], 20, SECOND)
    dest = root/'candidate'/name
    dest.mkdir(exist_ok=False, parents=True)
    path = simulate(dest, dict(c, id=name+'_second'), {},
                    lower_controller=lambda history: (SECOND, {}),
                    lower_solver=lambda xy, ms: plan, lower_wait_ms=20)
    if not check(path)['passed']:
        raise ValueError('Invalid geometry')
    rec, _ = inspect(path)
    dump(dest/'trial.json', dict(path=path.name, command=SECOND, wait=20, error=rec['error_mm'],
                                passed=rec['qualified'], hashes={p.name:digest(p) for p in path.glob('*')
                                                               if p.is_file()}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('name', choices=['center', *SPECS])
    args = ap.parse_args()
    run(args.out.resolve(), args.name)

"""Causal, one-shot correction at the transfer / lowering boundary."""
from pathlib import Path
import argparse
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'patch_grip'))
from grip import execute, check, p, FIXED, trajectory

BASE = 'fixed_z+8_move+4_+4'
LAWS = ('feedback', 'constant', 'fixed', 'vector')
# Cases specified as (mesh, physics microseconds, flex friction, X start in mm).
CAL = [(9, 100, .80, x) for x in (1., 1.1, 1.2)]
NEW = [(9, 100, .80, x) for x in (.9, 1.3)]
RESOLUTION = [(9, u, .80, 1.1) for u in (50, 25)] + [(n, 100, .80, 1.1) for n in (7, 11)]
GUARDS = [(9, 100, m, 1.1) for m in (.85, .90)]
CASES = CAL + NEW + RESOLUTION + GUARDS


def smooth(value, lo, hi):
    t = float(np.clip((value-lo)/(hi-lo), 0., 1.))
    return t*t*(3-2*t)


def action(history, us, law='feedback'):
    if us not in (25, 50, 100) or history.shape != (40000//us, 14):
        raise ValueError('Expected 40 ms of physical observations')
    if law not in ('feedback', 'constant', 'vector') or not np.isfinite(history).all():
        raise ValueError('Unknown policy or nonfinite signal')
    a = history[-10000//us:]
    # Origin is the bench. Nominal Y travel after the +4 mm bias is -28 mm.
    x = float(a[:, 3].mean()-21.)
    dy = float(a[:, 4].mean()+28.)
    slip = float(a[:, 13].mean())
    dual = bool(np.all(a[:, 0] == 2))
    if slip < 0:
        raise ValueError('Invalid slip magnitude')
    # Bound extrapolation outside the observed transverse deflection band.
    band = smooth(dy, 4.55, 4.95)*(1-smooth(dy, 5.35, 5.75))
    w = (1-smooth(slip, 3.05, 3.30))*band
    value = -float(np.clip(1.35*x, 0., 3.5))*w if law != 'constant' else -3.
    if law == 'vector':
        y = -float(np.clip(.50*dy, 0., 2.8))*w if value else 0.
        value = (value, y) if dual else (0., 0.)
    applied = dual and bool(np.any(value))
    return (value if dual or law == 'vector' else 0.), dict(law=law, x_error_mm=x, deflection_y_mm=dy,
              slip_mm_s=slip, dual=dual, weight=w, applied=applied)


def folder(spec, law):
    n, us, mu, x = spec
    profile = BASE if law == 'fixed' else law
    return p.folder('C7', us, mu, x, f'n{n}_0.418_180_{profile}')


def run(root, spec, laws):
    n, us, mu, x = spec
    cache = {}
    paths = []
    for law in laws:
        def choose(history, kind=law):
            return action(history, us, kind)
        paths.append(execute(root, 'C7', us, mu, x, n, .418, 180,
                     BASE if law == 'fixed' else law, cache, z=8, transfer=(4, 4),
                     lower_controller=None if law == 'fixed' else choose))
    cache.clear()
    for path in paths:
        check(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('case', type=int, choices=range(len(CASES)))
    parser.add_argument('laws', nargs='+', choices=LAWS)
    args = parser.parse_args()
    run(args.root.resolve(), CASES[args.case], args.laws)

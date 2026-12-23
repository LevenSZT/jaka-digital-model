"""Stage 21. Frozen stage-20 trajectory, crossed grid and sensitivity checks."""
import argparse
from itertools import combinations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'patch_grip'))
from grip import run, p, FIXED
from evaluate_grip import inspect, read, write_csv
from experiments.rcm_patch.fixture import build, mj

SIZES = (7, 9, 11)
STEPS = (100, 50, 25)
MUS = (.80, .85, .90)
SHIFTS = (1., 1.1, 1.2)
TARGET = np.array([21., -32.])
PROFILE = 'fixed_z+8_move+4_+4'


@dataclass(frozen=True)
class Trial:
    n: int
    us: int
    mu: float = .85
    shift: float = 1.1
    depth: float = 0.

    @property
    def profile(self):
        return PROFILE if not self.depth else PROFILE.replace('fixed', f'depth{self.depth:+.2f}')

    @property
    def name(self):
        return p.folder('C7', self.us, self.mu, self.shift, f'n{self.n}_0.418_180_{self.profile}')

    def execute(self, root):
        run(root, 'C7', self.us, self.mu, self.shift, self.n, .418, [180],
            depth=self.depth, z=8, transfer=(4, 4))


def matrix():
    yield from (Trial(n, us) for n in SIZES for us in STEPS)
    yield from (Trial(9, 100, mu, x) for x in SHIFTS for mu in MUS if (mu, x) != (.85, 1.1))
    yield from (Trial(9, 100, depth=d) for d in (-.25, .25))


def mesh_checks(t):
    model = build(t.us / 1e6, edge=12+t.shift, mu=t.mu, n=t.n, rail=5.5)
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    vertices = d.flexvert_xpos * 1000
    ids = model.flex_vertbodyid
    mass = model.body_mass[ids].sum() * 1000
    grid = np.linspace(-9., 9., t.n)
    xx, yy = np.meshgrid(grid+21+t.shift, grid, indexing='ij')
    if (not np.allclose(vertices[:, :2], np.c_[xx.ravel(), yy.ravel()], atol=1e-9, rtol=0)
            or not np.isclose(mass, .144) or len(set(ids)) != t.n**2 or min(ids) <= 0
            or not np.isclose(model.flex_friction[0, 0], t.mu)
            or model.opt.timestep != t.us/1e6 or model.neq or model.nu != 2):
        raise ValueError(f'Unexpected fixture: {t.name}')
    faces = model.flex_elem.reshape(-1, 3)
    i = np.arange(t.n**2).reshape(t.n, t.n)[:-1, :-1].ravel()
    expected = np.vstack([np.c_[i, i+t.n, i+t.n+1], np.c_[i, i+t.n+1, i+1]])
    canonical = lambda f: sorted(map(tuple, np.sort(f, axis=1)))
    if canonical(faces) != canonical(expected):
        raise ValueError('Unexpected material triangulation')
    return dict(mass_g=mass, spacing_mm=18/(t.n-1), triangles=len(faces),
                radius_mm=1000*model.flex_radius[0], iterations=model.opt.iterations)


def resample(xyz, n, count=21):
    """Piecewise linear interpolation on the verified material triangles."""
    v = np.asarray(xyz).reshape(n, n, 3)
    x, y = np.meshgrid(*([np.linspace(0, n-1, count)]*2), indexing='ij')
    i, j = np.minimum(x.astype(int), n-2), np.minimum(y.astype(int), n-2)
    a, b = (x-i)[..., None], (y-j)[..., None]
    return (v[i, j]*(1-np.maximum(a, b)) + v[i+1, j+1]*np.minimum(a, b)
            + v[i+1, j]*np.maximum(a-b, 0) + v[i, j+1]*np.maximum(b-a, 0))


def trace(folder, t):
    r, _ = inspect(folder)
    meta = read(folder/'result.json')
    if ((r['mesh'], r['us'], r['mu'], r['shift']) != (t.n, t.us, t.mu, t.shift)
            or r['arm'] != 'C7' or r['angle'] != .418 or r['depth'] != t.depth
            or meta['params'] != [8, 36, 2, 17] or meta['command_mm'] != list(FIXED)
            or meta['transfer_bias_mm'] != [4, 4] or meta['profile'] != t.profile
            or meta['target_mm'] != TARGET.tolist() or meta['resumed']):
        raise ValueError(f'Changed parameters in {folder.name}')
    with np.load(folder/'path.npz') as path, np.load(folder/'physics.npz') as raw:
        q, h, a, ctrl = path['Q'], path['H'], raw['rows'], raw['controls']
    frames = read(folder/'frames.json')
    k = 5000//t.us
    if (len(a) != (len(q)-1)*k or len(frames) != len(q)-1 or a.shape[1] != 14
            or any(f['t'] != 5*(j+1) or len(f['xyz']) != t.n**2 for j, f in enumerate(frames))
            or not np.isfinite(np.array([f['xyz'] for f in frames])).all()):
        raise ValueError('Bad time base or shape')
    names = [f['phase'] for f in frames]
    if any(names.index(key)*k != tick for key, tick in meta['phase_start'].items()):
        raise ValueError('Phase index mismatch')
    s = meta['phase_start']
    start, stop = s['lift'], s['release']
    held = a[start:stop, 0] == 2
    lost = np.flatnonzero(~held)
    first = int(lost[0]) if lost.size else None
    free = np.flatnonzero(a[stop:, 0] == 0)
    settled = a[-100000//t.us:]
    stable = (np.all(settled[:, 0] == 0) and np.all(settled[:, 7] == 1)
              and np.ptp(settled[:, 3:6], axis=0).max() < .2)
    if stable != r['stable'] or (a[stop-1, 0] == 2) != r['held_at_open']:
        raise ValueError('Contact flags disagree')
    if not np.isclose(np.linalg.norm(a[-1, 3:5]-TARGET), r['error_mm'], atol=.0001):
        raise ValueError('Endpoint does not match physics')
    # Compare contacts on the physics clock. Event coordinates and common
    # times serve different purposes; do not silently mix their timestamps.
    touch = np.flatnonzero(a[s['lower']:, 7] == 1)
    touch_at = int(touch[0])+s['lower'] if touch.size else None
    free_at = stop+int(free[0]) if free.size else None
    marks = dict(hold_end=start-1, lift_end=s['transfer']-1,
                 transfer_end=s['lower']-1, pre_open=stop-1, first_free=free_at,
                 first_plate=touch_at, opening_end=s['withdraw']-1, final=len(a)-1)
    r['events'] = []
    for key, idx in marks.items():
        record = dict(id=t.name, phase=key, relative_ms='', x_mm='', y_mm='', z_mm='',
                      contacts='', supported='', speed_xy_mm_s='')
        if idx is not None:
            start_idx = idx-2000//t.us
            record.update(relative_ms=(idx+1-stop)*t.us/1000, x_mm=a[idx, 3],
                          y_mm=a[idx, 4], z_mm=a[idx, 5], contacts=int(a[idx, 0]),
                          supported=bool(a[idx, 7]),
                          speed_xy_mm_s=np.linalg.norm(a[idx, 3:5]-a[start_idx, 3:5])/.002)
        r['events'].append(record)
    r['first_plate_relative_ms'] = '' if touch_at is None else (touch_at+1-stop)*t.us/1000
    r.update(mesh_checks(t))
    r.update(lift_mm=meta['lift_mm'], travel_mm=meta['travel_mm'],
             uninterrupted=first is None, lost_ms=len(lost)*t.us/1000,
             first_interruption=names[(first+start)//k] if first is not None else '',
             first_free_ms=(int(free[0])+1)*t.us/1000 if free.size else '',
             held_pct=100*held.mean(), release_force_N=a[stop-10000//t.us:stop, 11:13].sum(1).mean(),
             slip_integral_mm=a[start:stop, 13].sum()*t.us/1e6,
             span100_mm=np.ptp(settled[:, 3:6], axis=0).max(),
             samples=read(folder/'audit.json')['samples'])
    indices = [s['transfer']//k-1, s['lower']//k-1, stop//k-1, -1]
    shapes = np.stack([resample(frames[j]['xyz'], t.n) for j in indices])
    return r, (q, h, ctrl, names), a[k-1::k, 3:6], shapes


def check_path(reference, actual):
    if len(reference) != len(actual) or any(not np.array_equal(x, y) for x, y in zip(reference, actual)):
        raise ValueError('Changed joint path, board, controls or phase sequence')


def difference(kind, left, right):
    a, ca, sa = left
    b, cb, sb = right
    separation = np.linalg.norm(ca-cb, axis=1)
    delta = sa-sb
    rms = np.sqrt(np.mean(np.sum(delta**2, axis=-1), axis=(1, 2)))
    centered = delta-delta.mean(axis=(1, 2), keepdims=True)
    non_translation = np.sqrt(np.mean(np.sum(centered**2, axis=-1), axis=(1, 2)))
    return dict(axis=kind, source=a['id'], destination=b['id'],
                endpoint_xy_mm=np.linalg.norm(ca[-1, :2]-cb[-1, :2]),
                error_delta_mm=b['error_mm']-a['error_mm'],
                max_center_mm=separation.max(), peak_time_ms=5*(1+int(separation.argmax())),
                lift_rms_mm=rms[0], transfer_rms_mm=rms[1],
                before_open_rms_mm=rms[2], end_rms_mm=rms[3],
                before_open_centered_mm=non_translation[2], end_centered_mm=non_translation[3],
                outcome_changed=a['qualified'] != b['qualified'],
                hold_changed=a['uninterrupted'] != b['uninterrupted'])


def compare(data):
    for n in SIZES:
        for a, b in zip(STEPS, STEPS[1:]):
            yield difference('step', data[Trial(n, a)], data[Trial(n, b)])
    for us in STEPS:
        for a, b in zip(SIZES, SIZES[1:]):
            yield difference('mesh', data[Trial(a, us)], data[Trial(b, us)])


def spread(markers, data):
    """All grid comparisons are at the same 5 ms frame, not the same event index."""
    time_end = next(m['relative_ms'] for m in markers if m['phase'] == 'final')
    for us in STEPS:
        centers = np.stack([data[Trial(n, us)][1][:, :2] for n in SIZES])
        gaps = np.linalg.norm(centers-np.roll(centers, -1, axis=0), axis=2)
        for j in range(centers.shape[1]):
            yield dict(us=us, relative_ms=time_end - (centers.shape[1]-1-j)*5,
                       xy7_9_mm=gaps[0, j], xy9_11_mm=gaps[1, j], xy11_7_mm=gaps[2, j],
                       max_xy_mm=gaps[:, j].max())


def previous_check(root, previous):
    hashes = read(previous/'manifest.json')
    for name, expected in hashes.items():
        if hashlib.sha256((previous/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Previous file changed: {name}')
    repeats = []
    for us in (100, 50):
        name = Trial(9, us).name
        same = {}
        for file in ('path.npz', 'physics.npz'):
            with np.load(previous/name/file) as a, np.load(root/name/file) as b:
                if set(a.files) != set(b.files):
                    raise ValueError('Replay schema changed')
                same.update({key: np.array_equal(a[key], b[key]) for key in a.files})
        repeats.append(dict(trial=name, identical=same))
    return dict(manifest_files=len(hashes), repeats=repeats)


def envelope(rows):
    """Minimum enclosing disk of observed XY endpoints, without fitting a new motion."""
    points = np.array([[r['x_mm'], r['y_mm']] for r in rows], dtype=float)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError('Expected finite endpoints')
    # A minimum disk has either a diametrical pair or three boundary points.
    candidates = [points[0]]
    for a, b in combinations(points, 2):
        candidates.append((a+b)/2)
    for a, b, c in combinations(points, 3):
        u = np.stack([b-a, c-a])
        if abs(np.linalg.det(u)) > 1e-12:
            candidates.append(a+np.linalg.solve(2*u, (u*u).sum(1)))
    distances = np.linalg.norm(np.array(candidates)[:, None, :]-points, axis=2)
    i = int(np.argmin(distances.max(axis=1)))
    radius = distances[i].max()
    return dict(n=len(rows), center_xy_mm=candidates[i].tolist(), radius_mm=radius,
                boundary=[r['id'] for r, d in zip(rows, distances[i]) if abs(d-radius)<1e-7])


def counts(rows):
    return dict(total=len(rows), **{field: sum(bool(r[field]) for r in rows)
                for field in ('geometry', 'contact', 'qualified', 'stable', 'uninterrupted')})


def verify(root, previous=None):
    specs = list(matrix())
    expected = {t.name for t in specs}
    for file in ('path.npz', 'physics.npz', 'frames.json', 'result.json', 'audit.json'):
        found = {f.parent.name for f in root.glob('*/'+file)}
        if found != expected:
            raise ValueError(f'Incomplete or extra {file}: {found ^ expected}')
    data, refs, markers = {}, {}, []
    for t in specs:
        r, path, centers, shapes = trace(root/t.name, t)
        markers.extend(r.pop('events'))
        if t.shift+t.depth not in refs:
            q, _, phases, controls, h = p_grip_path(t)
            refs[t.shift+t.depth] = q, h, controls, phases
        check_path(refs[t.shift+t.depth], path)
        data[t] = r, centers, shapes
    pairs = list(compare(data))
    rows = [v[0] for v in data.values()]
    reference = [data[Trial(n, us)][0] for n in SIZES for us in STEPS]
    sensitivity = [data[Trial(9, 100, mu, x)][0] for x in SHIFTS for mu in MUS]
    summary = dict(overall=counts(rows), resolution=counts(reference),
                   relative_depth=counts([data[t][0] for t in specs if t.depth]),
                   sensitivity=counts(sensitivity), new_perturbations=counts(
                       [r for r in sensitivity if r['id'] != Trial(9, 100).name]),
                   steps=sum(int(5000/r['us'])*len(data[t][1]) for t, (r, _, _) in data.items()),
                   poses=sum(r['samples'] for r in rows),
                   pose_reference_verified=True, changed_outcomes=sum(d['outcome_changed'] for d in pairs))
    summary['endpoint_disks'] = dict(resolution=envelope(reference),
                                     sensitivity=envelope(sensitivity), all=envelope(rows))
    if previous is not None:
        summary['previous'] = previous_check(root, previous)
    write_csv(root/'events.csv', markers)
    write_csv(root/'spread.csv', list(spread(markers, data)))
    write_csv(root/'runs.csv', rows)
    write_csv(root/'differences.csv', pairs)
    write_csv(root/'sensitivity.csv', sensitivity)
    (root/'summary.json').write_text(json.dumps(summary, allow_nan=False, indent=2), encoding='utf8')
    print(summary, flush=True)
    return data, pairs


def p_grip_path(t):
    from grip import trajectory
    return trajectory('C7', t.shift+t.depth, .418, 180, FIXED, 8, (4, 4))


def replay(root):
    from experiments.patch_grip.replay import publish
    selection = [(Trial(n, us).name, f'{n}×{n} · {us} μs') for n in SIZES for us in STEPS]
    publish(root, selection)
    doc = (root/'replay.html').read_text(encoding='utf8')
    doc = doc.replace('下放失持与延迟补偿', '柔性片放置 · 网格与时间步对照')
    doc = doc.replace('点击「下放」检查开钳前的双瓣接触。切换到第 5、6 项比较相同延迟与噪声下的落点。',
                      '各组使用相同动作。点击「下放」「松开」「静置」后切换工况，可在相同时刻比较夹持和落点。')
    doc = doc.replace('全程双瓣接触', '下放保持双瓣')
    if 'r.command_mm.map' not in doc or '开钳 XY 参数' not in doc:
        raise ValueError('Missing replay metric in previous template')
    doc = doc.replace('开钳 XY 参数', '落点 ΔX / ΔY')
    doc = doc.replace('r.command_mm.map', 'r.target_mm.map((t,i)=>r.end_mm[i]-t).map')
    (root/'replay.html').write_text(doc, encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--previous', type=Path, help='Optional stage 20 archive directory with manifest')
    parser.add_argument('--verify', action='store_true', help='Rebuild reports from complete raw data')
    args = parser.parse_args()
    root = args.root.resolve()
    if not args.verify:
        root.mkdir(parents=True, exist_ok=False)
        for trial in matrix():
            trial.execute(root)
    data, pairs = verify(root, args.previous)
    from convergence_plot import plot
    plot(root, data, pairs, Trial)
    replay(root)

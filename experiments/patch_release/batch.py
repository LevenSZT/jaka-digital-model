"""Reproduce the offline batch in a fresh directory. No changes to the source assets."""
import argparse
import csv
import json
from pathlib import Path
from release import group,p,PROBES
from experiments.patch_release.review import review
from arc_bench import bench


def matrix():
    for arm in ('C7','R7'):
        for us in (100,50,25):
            yield arm,us,.85,1.5,7,('y7.00','y6.95','y7.05')
        yield arm,100,.85,1.5,7,('y6.90','y7.10')
        yield arm,100,.85,1.4,7,('y6.95','y7.05')
    for mu in (.85,.8):
        yield 'C7',100,mu,1.1,7,PROBES
    yield 'C7',100,.85,1.1,9,('clean','both')


def verify(root):
    expected={p.folder(arm,us,mu,x,f'n{mesh}_{mode}')
              for arm,us,mu,x,mesh,modes in matrix() for mode in modes}
    for key in ['result.json','audit.json','trace.npz','frames.json','path.npz']:
        if {f.parent.name for f in root.glob('*/'+key)}!=expected:
            raise ValueError('Unexpected file coverage for '+key)
    manifest=json.loads((root/'arc/bench.json').read_text(encoding='utf8'))
    with (root/'arc/routes.csv').open(encoding='utf-8-sig') as f:
        arcs=list(csv.DictReader(f))
    if (len(arcs)!=manifest['routes'] or len({a['key'] for a in arcs})!=16
            or sum(a['passed']=='True' for a in arcs)!=manifest['passed']):
        raise ValueError('Incomplete arc evidence')
    review(root)
    from experiments.patch_release.chart import plot
    plot(root)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    root=args.root.resolve()
    if not args.verify:
        root.mkdir(parents=True,exist_ok=False)
        for params in matrix():
            group(root,*params)
        bench(root/'arc')
    verify(root)
    if not args.verify:
        from experiments.patch_release.play import playback
        playback(root)

"""Run the complete stage in a new folder, or audit a saved stage."""
import argparse
import json
from pathlib import Path
from grip import run,p,FIXED
from policy import group
from evaluate_grip import evaluate
from receiver import assess


def fixed():
    for n in (7,9,11):
        yield dict(n=n)
    for t in (140,260):
        yield dict(durations=[t])
    for a in (.402,.418,.426):
        yield dict(angle=a)
    for d in (.75,1.5,2.25,-.75):
        yield dict(depth=d)
    for a in (.418,.422):
        yield dict(depth=.75,angle=a)
    yield dict(us=50)
    yield dict(mu=.80,n=7)
    for a in (.418,.422,.426):
        yield dict(z=4,angle=a)
    yield dict(z=8,angle=.418)
    for cmd in ((0,-5),(1,-5),(0,-6.95),(-1.5,-7.5),(-2,-7),(-1,-8),(-2,-8)):
        yield dict(z=8,angle=.418,command=cmd)
    yield dict(z=8,angle=.418,command=(0,-5),arm='R7')


    for arm,us,shift in [('C7',100,1.1),('R7',100,1.1),('C7',100,1.3),('C7',50,1.1)]:
        yield dict(z=8,angle=.418,transfer=(4,4),arm=arm,us=us,shift=shift)


def pairs():
    for mu in (.85,.80):
        yield 'C7',mu,1.1,10,0
    for arm in ('C7','R7'):
        yield arm,.85,1.3,10,2002
    for lag,seed in [(0,0),(5,2003),(15,2004),(18,2005)]:
        yield 'C7',.85,1.3,lag,seed


def matrix():
    defaults=dict(arm='C7',us=100,mu=.85,shift=1.1,n=9,angle=.410,durations=[180],
                  depth=0.,z=-2,command=FIXED)
    for spec in fixed():
        yield defaults | spec


def expected():
    for s in matrix():
        profile='fixed' if not s['depth'] else f"depth{s['depth']:+.2f}"
        if s['z']!=-2:
            profile+=f"_z{s['z']:+d}"
        x,y=s['command']
        if (x,y)!=FIXED:
            profile+=f'_xy{x:+g}_{y:+g}'
        if s.get("transfer"):
            profile+="_move+4_+4"
        yield p.folder(s['arm'],s['us'],s['mu'],s['shift'],
                       f"n{s['n']}_{s['angle']:.3f}_{s['durations'][0]}_{profile}")
    for arm,mu,shift,lag,seed in pairs():
        for kind in ('old','blend'):
            yield p.folder(arm,100,mu,shift,f'n7_0.410_180_{kind}-d{lag}-s{seed}')


def verify(root):
    names=set(expected())
    for filename in ('result.json','frames.json','path.npz','physics.npz','audit.json'):
        got={f.parent.name for f in root.glob('*/'+filename)}
        if got!=names:
            raise ValueError(f'{filename} missing or unexpected: {got ^ names}')
    rows,matched=evaluate(root)
    if len(matched)!=len(list(pairs())):
        raise ValueError('Pair count mismatch')
    (root/'receiver.json').write_text(json.dumps(assess(),indent=2,ensure_ascii=False),encoding='utf8')
    from experiments.patch_grip.grip_plot import plot
    from experiments.patch_grip.replay import publish
    plot(root,rows)
    publish(root)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    root=args.root.resolve()
    if not args.verify:
        root.mkdir(parents=True,exist_ok=False)
        for params in matrix():
            run(root,**params)
        for spec in pairs():
            group(root,*spec,('old','blend'))
    verify(root)

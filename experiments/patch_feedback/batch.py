"""Reproduce the stage 18 batch or verify coverage against the frozen matrix."""
from pathlib import Path
import argparse
from feedback import p, run, check
from settling import diagnose
from evaluate import evaluate
from feedback_plot import plot

REPLAY = [
    'C7_100_0.85_+0.8_sense','C7_100_0.80_+1.2_fixed',
    'C7_100_0.80_+1.2_sense','R7_100_0.85_+1.5_sense',
    'C7_100_0.65_+0.0_sense','C7_100_0.85_+1.2_sense',
]


def matrix():
    for arm in ('C7','R7'):
        yield arm,100,.85,.8,('sense',)
        yield arm,50,.85,.8,('fixed','sense')
        yield arm,100,.85,1.,('fixed','hybrid')
        yield arm,100,.85,1.5,('sense','hybrid')
        for us in (50,25):
            yield arm,us,.85,1.5,('sense',)
    for mu in (.8,.85):
        yield 'C7',100,mu,1.2,('fixed','sense')
    for us in (100,50):
        yield 'C7',us,.65,0.,('sense',)


def batch(root,previous,verify=False):
    if not verify:
        root.mkdir(parents=True,exist_ok=False)
        diagnose(root/'diag',previous)
        for arm,us,mu,shift,modes in matrix():
            cache={}
            for mode in modes:
                check(run(root,arm,us,mu,shift,mode,cache))
    expected={p.folder(arm,us,mu,shift,mode)
              for arm,us,mu,shift,modes in matrix() for mode in modes}
    for key in ('result.json','audit.json','path.npz','frames.json'):
        if {f.parent.name for f in root.glob('*/'+key)}!=expected:
            raise ValueError('Incomplete trial set: '+key)
    evaluate(root,previous)
    plot(root)
    if not verify:
        from playback import playback
        playback(root,REPLAY)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('previous',type=Path)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    batch(args.root.resolve(),args.previous.resolve(),args.verify)

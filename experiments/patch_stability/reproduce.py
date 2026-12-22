"""Recompute stage 16 from a clean output directory without changing old runs."""
from pathlib import Path
import sys
import subprocess

def jobs():
    for dt in (100,50,25):
        main=['old','base','short','quick']
        if dt!=25:
            main+=['flat','low','up','slow']
        yield 'C7',dt,.65,.418,main
        yield 'C7',dt,.65,.410,['old']
        yield 'C7',dt,.85,.418,['old','short'] if dt==100 else ['old']
        yield 'C7',dt,.85,.410,['old','base','flat','short'] if dt==100 else ['old']
        yield 'R7',dt,.65,.418,['short','quick','old','base'] if dt==25 else ['short','quick']
        yield 'R7',dt,.85,.410,['old']

def selected():
    for arm in ('C7','R7'):
        for dt in (100,50,25):
            yield f'{arm}_{dt}_0.65_0.418_short'
            yield f'{arm}_{dt}_0.85_0.410_old'
        yield f'{arm}_25_0.65_0.418_old'
        yield f'{arm}_25_0.65_0.418_base'

if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    root.mkdir(parents=True,exist_ok=False)
    def run(program,*args):
        file=Path(__file__).with_name(program+'.py')
        subprocess.run([sys.executable,'-B',str(file),str(root),*map(str,args)],check=True)
    for arm,dt,mu,angle,cases in jobs():
        run('study',arm,dt,mu,angle,*cases)
    run('review',*selected())
    run('review')
    run('replay')


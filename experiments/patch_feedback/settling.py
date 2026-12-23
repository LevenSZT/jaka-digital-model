"""Run the exact R7 failure through 500 ms of extra rest, retaining the original gate."""
from pathlib import Path
import sys, json, os
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'patch_placement'))
import placement as p


def window(a):
    span=np.ptp(a[:,3:6],axis=0)
    supported=int((a[:,7]==1).sum())
    return dict(samples=len(a),plate_samples=supported,span_mm=span.tolist(),
                resting=bool(supported==len(a) and max(span)<.2),
                distance_mm=float(np.linalg.norm(a[-1,3:5]-p.TARGET)))


def diagnose(out,prior):
    reference=prior/'R7_100_0.85_+1.5_across'
    old=json.loads((reference/'result.json').read_text())
    out.mkdir(exist_ok=False)
    case,angle,(q,w,n,c,h)=p.trajectory('R7','across',1.5,.85)
    def extra(a):
        return np.concatenate([a,np.repeat(a[-1:],100,axis=0)])
    trajectory=extra(q),extra(w),n+['rest']*100,extra(c),h
    def observe(a):
        stop=old['steps']
        assert len(a)==stop+5000
        windows={str(i//10):window(a[stop+i-500:stop+i]) for i in range(0,5001,500)}
        if (abs(windows['0']['distance_mm']-old['final_offset_mm'])>1e-7 or
                windows['0']['resting']!=old['checks']['resting']):
            raise ValueError("Original trial not reproduced")
        print(windows,flush=True)
        (out/'windows.json').write_text(json.dumps(windows,indent=2))
        np.savez_compressed(out/'trace.npz',rows=a[stop-500:],dt=old['dt'])
    cwd=Path.cwd()
    try:
        os.chdir(out)
        p.study.trial('R7',case,.0001,.85,angle,{},trajectory=trajectory,
                      edge=13.5,branch='release',observe=observe)
    finally:
        os.chdir(cwd)


if __name__=='__main__':
    diagnose(*[Path(k).resolve() for k in sys.argv[1:]])

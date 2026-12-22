"""Screen release motions through 80 ms of return. Do not count these as full runs."""
import sys,json,os
from pathlib import Path
from placement import trajectory,study,GRID
import numpy as np

def screen(root,us,mu,indices):
    cache={}
    root.mkdir(exist_ok=True,parents=True)
    for i in indices:
        profile=f'g{i}'
        case,angle,(q,p,n,c,h)=trajectory('C7',profile,0,mu)
        cutoff=n.index('return')+16
        # Keep physical phase names and the real continuous commands. No stationary proxy.
        short=q[:cutoff+1],p[:cutoff+1],n[:cutoff],c[:cutoff+1],h
        work=Path.cwd()
        try:
            os.chdir(root)
            r,frames,_,_=study.trial('C7',case,us/1e6,mu,angle,cache,trajectory=short,branch='release')
        finally:
            os.chdir(work)
        record=dict(profile=profile,curve=GRID[i],us=us,mu=mu,endpoint_mm=r['end_mm'],
                    preview_error_mm=r['final_offset_mm'],checks=r['checks'],post_open_ms=r['post_open_contact_ms'],
                    resumed=r['resumed'],duration_ms=5*cutoff)
        with (root/f'{us}_{mu}_{profile}.json').open('x') as f:
            json.dump(record,f,indent=2)
        print(profile,all(r['checks'].values()),round(r['final_offset_mm'],3),r['post_open_contact_ms'],r['resumed'],flush=True)
if __name__=='__main__':
    screen(Path(sys.argv[1]).resolve(),int(sys.argv[2]),float(sys.argv[3]),list(map(int,sys.argv[4:])))

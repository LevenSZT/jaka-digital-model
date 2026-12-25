"""C7 left jaw, local inverse-kinematics approximation for a fixed offline bench only."""
from pathlib import Path
import argparse
import hashlib
import sys
from time import perf_counter
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'patch_timing'))
from run_timing import trajectory, FIXED
from experiment import rig, inv, T
from protocol import dump, digest, ROOT

SPAN = np.array([3.5, 2.8])
TICKS = (0, 5, 10, 15, 20)
DEGREE = 4


def original(shift, wait=0, xy=(0., 0.)):
    return trajectory('C7',shift,.418,180,FIXED,8,(4,4),lower_wait_ms=wait,
                      lower_x=xy[0],lower_y=xy[1])


def signature(base):
    h=hashlib.sha256()
    for a in (base[0],base[1],base[3],base[4],SPAN):
        h.update(a.tobytes())
    h.update(str(base[2]).encode())
    return h.hexdigest()


def basis(xy):
    if np.shape(xy)!=(2,) or not np.isfinite(xy).all() or np.any(np.abs(xy)>SPAN) or max(xy)>0:
        raise ValueError('Outside C7 calibration box')
    return np.polynomial.chebyshev.chebvander(1+2*np.asarray(xy)/SPAN,DEGREE)


class LocalPlan:
    """Precompute a bivariate Chebyshev representation of changes to left joints.
    Earlier ticks, the parked side, jaw command and rest are copied exactly.
    """
    def __init__(self,shift):
        if not np.isfinite(shift) or not .9<=shift<=1.3:
            raise ValueError('Unknown start')
        self.shift=shift
        self.base=original(shift)
        q,w,names,cmd,h=self.base
        self.chain=rig('C7')[3]
        self.cut=names.index('lower')
        self.end=names.index('rest')
        self.active=names.index('return')
        self.back=inv(h)
        self.key=signature(self.base)
        self.coeff={}
        if (self.cut,self.active,self.end,len(q))!=(480,569,869,906):
            raise ValueError('Unexpected phases')
        self.home=q[self.cut:self.end+1,:11]
        self.tcp,self.rot,_=self.chain.pose(self.home)
        self.direction=h[:3,:2]*.001
        self.ramp={}
        for wait in TICKS:
            u=np.clip((np.arange(len(self.home))-wait//5)/(36-wait//5),0,1)
            self.ramp[wait]=u**3*(10-15*u+6*u*u)

    def fit(self,wait):
        if wait not in TICKS:
            raise ValueError('Unsupported application tick')
        x=np.polynomial.chebyshev.chebpts2(DEGREE+1)
        jobs=[]
        for a in x:
            for b in x:
                xy=(np.array([a,b])-1)*SPAN/2
                q=original(self.shift,wait,xy)[0]
                jobs.append((q[self.cut:self.end+1,:11]-self.home).ravel())
        v=np.polynomial.chebyshev.chebvander(x,DEGREE)
        return np.linalg.solve(np.kron(v,v),np.array(jobs))

    def prepare(self,directory,wait,build=False):
        if wait not in TICKS:
            raise ValueError('Unsupported application tick')
        directory.mkdir(exist_ok=True,parents=True)
        f=directory/f'c7_{self.shift}_{wait}_{DEGREE}.npz'
        if build and not f.exists():
            start=perf_counter()
            coeff=self.fit(wait)
            tmp=f.with_suffix('.tmp')
            with tmp.open('wb') as stream:
                np.savez(stream,coeff=coeff,key=self.key,wait=wait,seconds=perf_counter()-start)
            tmp.replace(f)
        with np.load(f) as data:
            coeff=data['coeff']
            if (str(data['key'])!=self.key or int(data['wait'])!=wait or
                    coeff.shape!=((DEGREE+1)**2,self.home.size) or not np.isfinite(coeff).all()):
                raise ValueError('Stale or damaged model')
            self.coeff[wait]=coeff
            return float(data['seconds'])

    def solve(self,xy,wait):
        if wait not in self.coeff:
            raise ValueError('Unprepared tick')
        vx,vy=basis(xy)
        q,w,names,c,h=self.base
        if not any(xy):
            return self.base
        delta=(np.outer(vx,vy).ravel()@self.coeff[wait]).reshape(self.home.shape)
        start=wait//5+1
        # Root and hold are never approximated.
        sl=slice(self.cut+start,self.end)
        local=slice(start,-1)
        joint=self.home[local]+delta[local]
        chain=self.chain
        if (not np.isfinite(joint).all() or np.any(joint<chain.lo) or np.any(joint>chain.hi)):
            raise ValueError('Joint limit')
        pose,R,e=chain.pose(joint)
        points=self.active-self.cut+1-start
        expected=self.tcp[local][:points]+self.ramp[wait][local][:points,None]*(self.direction@xy)
        # Guard against approximation errors relative to the uncorrected TCP.
        if (np.max(np.linalg.norm(pose[:points]-expected,axis=1))>1e-6 or
                np.max(np.linalg.norm(R[:points]-self.rot[local][:points],axis=(1,2)))>2e-5 or
                np.max(np.linalg.norm(e,axis=1))>.003):
            raise ValueError('TCP, orientation or RCM residual')
        Q,W=q.copy(),w.copy()
        Q[sl,:11]=joint
        speed=np.abs(np.diff(Q[sl.start-1:sl.stop+1,:6],axis=0))
        if np.any(speed>.005*chain.speed):
            raise ValueError('Arm velocity')
        W[sl,:3,:3]=self.back[:3,:3]@R
        W[sl,:3,3]=(pose-R@chain.grip)@self.back[:3,:3].T+self.back[:3,3]
        return Q,W,names,c,h


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('shift',type=float)
    parser.add_argument('ticks',type=int,nargs='+')
    args=parser.parse_args()
    model=LocalPlan(args.shift)
    for tick in args.ticks:
        print('prepared',args.shift,tick,model.prepare(args.directory,tick,True),flush=True)

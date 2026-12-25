"""C7 offline ablation: recompute just the contact portion with the original IK."""
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'patch_incremental'))
from incremental import LocalPlan, original
from experiment import rig, solve

WINDOWS=('lower','release','withdraw','contact')


def targets(shift,xy,wait):
    """Reconstruct the original bench offsets in mm, ticks 481..569."""
    def ramp(n):
        u=np.arange(1,n+1)/n
        return (u*u*(3-2*u))[:,None]
    offset=np.vstack(([4,-28,28]+ramp(36)*[0,0,-20],
                      [4,-28,8]+ramp(17)*[0,0,2],
                      [4,-28,10]+ramp(36)*[-22,0,0]))
    tick=np.arange(1,len(offset)+1)
    u=np.clip((tick-36)/8.,0.,1.)
    w=u*u*(3-2*u)
    offset[:,0]+=shift+w*(-1.-shift)
    offset[:,1]+=w*(-6.95)
    t=np.clip((tick-wait//5)/(36-wait//5),0.,1.)
    for i in range(2):
        offset[:,i]+=xy[i]*t**3*(10-15*t+6*t*t)
    return offset


class RefinedPlan(LocalPlan):
    def __init__(self,shift):
        super().__init__(shift)
        root=rig('C7')[2]
        self.seed=solve(self.chain,root[None,:11],self.base[4][None],[[0,0,0]])[0]
        self.open=self.base[2].index('release')
        self.withdraw=self.base[2].index('withdraw')
        if (self.open,self.withdraw)!=(516,533):
            raise ValueError('Unrecognized opening sequence')

    def span(self,wait,phase):
        start=self.cut+wait//5+1
        if phase not in WINDOWS:
            raise ValueError('Unknown window')
        return {'contact':(start,self.active+1),'lower':(start,self.open+1),
                'release':(self.open+1,self.withdraw+1),
                'withdraw':(self.withdraw+1,self.active+1)}[phase]

    def solve(self,xy,wait,phase='contact'):
        q,w,names,c,h=super().solve(xy,wait)
        a,b=self.span(wait,phase)
        if not any(xy):
            return self.base
        points=targets(self.shift,xy,wait)[a-self.cut-1:b-self.cut-1]
        x,e=solve(self.chain,np.repeat(self.seed,len(points),axis=0),
                  np.repeat(h[None],len(points),axis=0),points)
        if (not np.isfinite(x).all() or not np.isfinite(e).all() or e.max()>.001
                or np.any(x<self.chain.lo) or np.any(x>self.chain.hi)):
            raise ValueError('Contact IK residual or joint limits')
        q[a:b,:11]=x
        p,R,axis=self.chain.pose(x)
        if (np.max(np.linalg.norm(axis,axis=1))>.003 or
                np.any(abs(np.diff(q[a-1:b+1,:6],axis=0))>.005*self.chain.speed)):
            raise ValueError('RCM or velocity at contact window')
        pose=np.tile(np.eye(4),(len(x),1,1))
        pose[:,:3,:3]=R
        pose[:,:3,3]=p-R@self.chain.grip
        w[a:b]=self.back@pose
        return q,w,names,c,h

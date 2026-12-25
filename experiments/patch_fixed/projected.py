"""C7 offline, single residual correction on the not-yet-executed lowering interval."""
from fixed import RefinedPlan
from incremental import LocalPlan
from experiment import T, Rotation
import numpy as np


class ProjectedPlan(LocalPlan):
    """Use the frozen path Jacobian for a single damped correction, never a future observation."""
    def __init__(self,shift):
        super().__init__(shift)
        self.stop=self.base[2].index('release')
        self.n=self.stop-self.cut
        if self.n!=36:
            raise ValueError('Lowering interval changed')
        h=self.base[4]
        world=h@T
        self.rotation=world[:3,:3]
        t=np.arange(1,37)/36
        offsets=[4.+shift,-28.,28.]+(t*t*(3.-2.*t))[:,None]*[0.,0.,-20.]
        self.target=world[:3,3]+self.rotation@self.chain.grip+(offsets@h[:3,:3].T)*.001
        x=self.base[0][self.cut+1:self.stop+1,:11]
        def features(q):
            p,R,axis=self.chain.pose(q)
            return self.residual(p,R,axis,self.target)
        r=features(x)
        J=np.stack([(features(x+d)-r)*1e6 for d in np.eye(11)*1e-6],axis=2)
        jt=J.transpose(0,2,1)
        self.gain=np.linalg.solve(jt@J+1e-6*np.eye(11),jt)

    def residual(self,p,R,axis,target):
        rv=Rotation.from_matrix(R@self.rotation.T).as_rotvec()
        return np.column_stack((p-target,.055*rv,axis))

    def solve(self,xy,wait):
        q,w,names,c,h=super().solve(xy,wait)
        if not any(xy):
            return self.base
        k=wait//5
        sl=slice(self.cut+k+1,self.stop+1)
        t=self.ramp[wait][k+1:self.n+1,None]
        target=self.target[k:]+t*(self.direction@xy)
        x=q[sl,:11]
        r0=self.residual(*self.chain.pose(x),target)
        y=x-(self.gain[k:]@r0[:,:,None])[:,:,0]
        if (not np.isfinite(y).all() or np.any(y<self.chain.lo) or np.any(y>self.chain.hi)):
            raise ValueError('Invalid projected joints')
        p,R,axis=self.chain.pose(y)
        r1=self.residual(p,R,axis,target)
        if (not np.isfinite(r1).all() or np.max(np.abs(r1))>1e-9 or
                np.linalg.norm(r1)>np.linalg.norm(r0)+1e-12):
            raise ValueError('Inaccurate lowering projection')
        x[:]=y
        if np.any(abs(np.diff(q[sl.start-1:sl.stop+1,:6],axis=0))>.005*self.chain.speed):
            raise ValueError('Lowering speed exceeded')
        pose=np.tile(np.eye(4),(len(y),1,1))
        pose[:,:3,:3]=R
        pose[:,:3,3]=p-R@self.chain.grip
        w[sl]=self.back@pose
        return q,w,names,c,h

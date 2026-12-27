"""C7 bounded redundancy resolution. Limits on the underlying model are immutable."""
from pathlib import Path
import sys
from copy import copy
import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'patch_xyz'))
from xyz33 import Cartesian, Rejected, norm, fit

RESERVE=2.0


def restricted(chain):
    c=copy(chain)
    offset=np.r_[np.zeros(6),np.full(5,np.deg2rad(RESERVE))]
    c.lo=chain.lo+offset
    c.hi=chain.hi-offset
    return c


def rebalance(chain,seed,rotations=None):
    """Keep tip, orientation and axis residual, trading redundant joint angles."""
    c=restricted(chain)
    seed=seed.copy()
    active=((seed<c.lo)|(seed>c.hi)).any(axis=1)
    if rotations is not None:
        active[:]=True
    if not active.any():
        return seed
    q=seed[active]
    tip,R,e=c.pose(q)
    if rotations is not None:
        R=rotations

    def residual(x):
        p,r,a=c.pose(x)
        angle=Rotation.from_matrix(r@R.transpose(0,2,1)).as_rotvec()
        return np.column_stack((p-tip,a-e,.055*angle,.0005*(x-q)))

    x=q.clip(c.lo,c.hi)
    for _ in range(30):
        r=residual(x)
        J=np.stack([(residual(x+d)-r)*1e6 for d in np.eye(11)*1e-6],axis=2)
        for _ in range(12):
            jt=J.transpose(0,2,1)
            dx=np.linalg.solve(jt@J+np.eye(11)*1e-7,-jt@r[:,:,None])[:,:,0]
            block=((x<=c.lo+1e-9)&(dx<0))|((x>=c.hi-1e-9)&(dx>0))
            if not block.any():
                break
            J=np.where(block[:,None,:],0.,J)
        prev=x
        x=(x+dx).clip(c.lo,c.hi)
        if abs(x-prev).max()<1e-8:
            break
    r=residual(x)
    if (not np.isfinite(r).all() or norm(r[:,:3]).max()>.00015 or
            np.rad2deg(norm(r[:,6:9]).max()/.055)>.3):
        raise Rejected('接近位无法兼顾腕部余量与夹持姿态')
    seed[active]=x
    return seed

from clearance import ParkedStudy
from xyz33 import validate, wrist_pose


class Balanced(Cartesian):
    study_type=ParkedStudy

    def prepare_approach(self):
        # Copy only the node container; never edit an entry in the shared library.
        l=self.lab
        l.poses=l.poses.copy()
        bound=restricted(self.left)
        segments=[]
        prev=l.node
        for lane,name,moves in l.timeline:
            if name=='grasp_pose':
                break
            ids=[prev]+[k for k,_,_ in moves]
            path=np.array([l.poses[k][0] for k in ids])
            path[1:,:11]=rebalance(self.left,path[1:,:11])
            if (path[:,:11]<bound.lo-1e-9).any() or (path[:,:11]>bound.hi+1e-9).any():
                raise Rejected('接近阶段腕部余量不足')
            for k,q in zip(ids[1:],path[1:]):
                if not np.array_equal(q,l.poses[k][0]):
                    if k==l.node:
                        raise Rejected('禁止修改根姿态')
                    l.poses[k]=[q.tolist(),(self.inv@wrist_pose(self.study.state,q[:11])).tolist(),
                                l.poses[k][2]]
            prev=ids[-1]
            if len({dt for _,_,dt in moves})!=1:
                raise ValueError('Unexpected time grid')
            segments.append((lane,name,moves[0][2],path))
        self.approach=validate(self.study,(self.left,self.right),self.ports,self.board,segments)
        self.approach['knots']=[path.tolist() for *_,path in segments]
        self.approach['dt']=[dt for _,_,dt,_ in segments]

    def __init__(self,mode='fast'):
        super().__init__()
        self.mode=mode
        self.key='C7-BA01 / XYZ 34'
        if mode!='full':
            self.study.park(self.q[11:],mode=='verify')
        self.bound=restricted(self.left)
        self.scene['approach']=self.approach

    def solve_path(self,seed,displacement):
        return fit(self.bound,seed,displacement)

    def path(self,action,delta):
        gap=self.study.managers['left']
        if self.mode!='full':
            gap.begin()
        path,dt,audit=super().path(action,delta)
        if audit['min_margin_deg']<RESERVE-1e-8:
            raise Rejected('关节余量不足 2°')
        if self.mode!='full':
            audit.update(gap_bound=True,distance_queries=gap.queries)
            if self.mode=='verify':
                if len(gap.exact)!=audit['samples']:
                    raise ValueError('Incomplete distance audit')
                audit['exact_mm']=min(gap.exact)*1000
        return path,dt,audit

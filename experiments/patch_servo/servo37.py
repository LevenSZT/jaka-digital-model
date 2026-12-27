"""Command-boundary object feedback for two free C7 arcs. Simulation only."""
from copy import copy
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'patch_arc'))
from arc36 import Arc, Rejected
from pair35 import segments
from scripts.check_left_ring_physics import motion_steps

STEPS=('above','pick','close','up','turn','across','align','drop','open','retreat','reset_yaw','finish')
POLICIES=('fixed','servo')


def condition(seed):
    """Independent XY, yaw for each arc about its COM. Supports remain fixed."""
    if seed is None:
        return dict(seed=None,mu=.85,offsets=[[0.,0.,0.],[0.,0.,0.]])
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError('Invalid seed')
    rng=np.random.Generator(np.random.PCG64(seed))
    return dict(seed=seed,mu=float(rng.uniform(.74,.96)),
                offsets=(rng.uniform(-1,1,(2,3))*[.75,.75,2.5]).tolist())


def world(l,case):
    m=copy(l.m)
    if m.npair or m.neq or not np.allclose(m.geom_friction[:,0],.85):
        raise ValueError('Unexpected contact model')
    m.geom_friction[:,0]=case['mu']
    l.m=m
    l.d=mj.MjData(m)
    for rid,(dx,dy,yaw) in zip(l.rings,case['offsets']):
        j=m.body_jntadr[rid]
        if m.jnt_type[j]!=mj.mjtJoint.mjJNT_FREE:
            raise ValueError('Expected a free body')
        a=m.jnt_qposadr[j]
        q=l.d.qpos[a:a+7]
        np.testing.assert_array_equal(q[3:],[1,0,0,0])
        R=Rotation.from_euler('z',yaw,degrees=True)
        com=m.body_ipos[rid]
        q[:3]+=np.array([dx,dy,0.])*.001+com-R.apply(com)
        q[3:]=np.roll(R.as_quat(),1)
    # Set only initial conditions, before the first integration. Preview has its own clock.
    l.preview=copy(l.d)
    _,left,right=map(np.array,l.poses[l.node])
    for _ in motion_steps(m,l.preview,left,left,0.,0.,.001,(right,right)):
        pass
    return l


def limit(v,radius):
    return v*min(1.,radius/max(1e-12,np.linalg.norm(v)))


def correction(stage,s,now):
    """Pure policy. No model, test seed, friction, future frames or final scores."""
    if type(s['ms']) is not int or s['ms']!=now:
        raise Rejected('反馈过期或超前')
    if not np.isfinite([*s['tip'],*s['xy'],*s['target'],*s['pick'],*s['home'],
                        s['heading'],s['yaw'],s['command'],s['height']]).all():
        raise Rejected('无效反馈')
    if stage in ('up','turn','across','align','drop','open') and s['contacts']!=2:
        raise Rejected('双瓣接触丢失，停止推进')
    if stage in ('turn','across','align','drop') and s['height']<25:
        raise Rejected('工件未充分提起')
    green=s['lane']==1
    if stage in ('above','pick'):
        arm=np.array(s['pick'])[:2]-s['home']
        R=Rotation.from_euler('z',s['heading'],degrees=True).as_matrix()[:2,:2]
        offset=R@arm+s['xy']-np.array(s['pick'])[:2]
        if np.linalg.norm(offset)>2.:
            raise Rejected('抓取偏移超出验证范围')
        return offset.tolist()
    if stage=='turn' or stage=='align':
        # Leave room for the direction-dependent rotation during descent and release.
        target=(4. if green else -1.) if stage=='turn' else (4. if green else -4.)
        delta=target-s['yaw']
        delta=np.clip(delta,max(-8,-8-s['command']),min(8,8-s['command']))
        return float(round(delta*2)/2) if abs(delta)>=.5 else 0.
    if stage=='drop':
        # Prior from stage 36: horizontal drift between transfer and settled object.
        # Recompute the remaining error from the current COM, including any slip.
        xy=np.array(s['target'])-s['xy']-[1.85,-1.20]
        if np.linalg.norm(xy)>6:
            raise Rejected('目标偏移过大，停止下降')
        return limit(xy,3.).tolist()
    if stage=='reset_yaw' and green:
        return -s['command']
    return None


class Servo(Arc):
    def __init__(self,policy='servo',seed=None,mode='fast'):
        if policy not in POLICIES:
            raise ValueError('Unknown policy')
        self.policy=policy
        self.case=condition(seed)
        super().__init__(mode)
        self.key='C7-arc07 / 37 / '+policy
        self.scene.update(key=self.key,servo37=True,policy=policy,case=self.case)
        self.index=1
        self.offset=[0.,0.]
        self.landing=None
        self.events=[]
        self.start=self.q.copy()
        self.start_ms=self.ms

    def make_lab(self):
        return world(super().make_lab(),self.case)

    def can_yaw(self,delta):
        # Recenter only the empty, withdrawn gripper between objects.
        return self.closed or (self.state=='released' and self.lane==1 and
                self.lab.contacts==[0,0] and delta==-self.command_yaw and
                self.tip(self.q)[2]-self.pick[2]>=25.)

    def observe(self):
        l=self.lab
        i=self.lane
        rid=l.rings[i]
        pos=l.d.xipos[rid]*1000
        home=(l.m.body_pos[rid]+l.m.body_ipos[rid])*1000
        R=l.d.xmat[rid].reshape(3,3)
        return dict(ms=self.ms,lane=i,tip=self.tip(self.q).tolist(),pick=self.pick.tolist(),
                    target=(1000*l.targets[i]).tolist(),xy=pos[:2].tolist(),home=home[:2].tolist(),
                    heading=float(Rotation.from_matrix(R).as_euler('zyx',degrees=True)[0]),
                    yaw=self.yaw()[i],height=float(pos[2]-home[2]),
                    contacts=l.contacts[i],command=self.command_yaw)

    def decision(self,stage,s):
        if self.policy=='servo':
            return correction(stage,s,self.ms)
        if stage=='turn':
            return -4. if self.lane else 8.
        if stage=='align' and self.lane:
            return 4.
        return None

    def _issue(self,stage,s,value):
        if stage in ('turn','align','reset_yaw'):
            return self.attempt('yaw',value) if value else []
        if stage not in self.target():
            return self.attempt(stage)
        end=self.target()[stage].copy()
        if self.policy=='servo':
            if stage in ('above','pick'):
                self.offset=value
            if stage in ('above','pick','up','across'):
                end[:2]+=self.offset
            if stage=='drop':
                end[:2]=np.array(s['tip'][:2])+value
                self.landing=end[:2].copy()
            if stage=='retreat':
                end[:2]=self.landing
        frames=[]
        for p in segments(self.tip(self.q),end):
            frames.extend(self.attempt('move',(p-self.tip(self.q)).tolist()))
            self.inputs[-1]['waypoint']=stage
        return frames

    def advance(self):
        """Atomically commit one action, including split moves and skipped turns."""
        if self.done:
            raise Rejected('本轮已结束')
        c=copy(self)
        for key in ('inputs','display','clear','events'):
            setattr(c,key,getattr(self,key).copy())
        pending=[]
        while True:
            stage=STEPS[c.index]
            s=c.observe()
            value=c.decision(stage,s)
            before=len(c.inputs)
            frames=c._issue(stage,s,value)
            event=dict(stage=stage,observation=s,output=value,until=c.ms,
                       first_input=before,count=len(c.inputs)-before)
            c.events.append(event)
            pending.append(event)
            c.index=(c.index+1)%len(STEPS)
            if frames:
                for cmd in c.inputs[before:]:
                    np.testing.assert_array_equal(np.array(cmd['knots'])[:,11:],
                            np.tile(c.start[11:],(len(cmd['knots']),1)))
                c.inputs[-1]['feedback']=pending
                break
        self.__dict__.update(vars(c))
        return frames

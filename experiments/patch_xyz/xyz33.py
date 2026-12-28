"""C7 single-ring Cartesian lab. Only the approach uses the original timeline."""
from copy import copy, deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from scripts.dual_lab import Lab
from scripts.lab_layout import PortStudy, Chain, norm, fit, fixture, validate, Rejected
from scripts.check_left_ring_physics import wrist_pose, right_base_pose, motion_steps
from scripts.lab_display import attach_arms


def vector(v):
    if (type(v) is not list or len(v)!=3 or
        any(type(i) not in (int,float) or not -75<=i<=75 for i in v)
        or not .05<=norm(np.array(v,dtype=float))<=75):
        raise Rejected('位移长度应在 0.05 至 75 mm 之间')
    return np.array(v,dtype=float)


def clone(src):
    obj=copy(src)
    obj.d=copy(src.d)
    for k in ('lift','last_touch','issues','first_incident','two','total','stable'):
        setattr(obj,k,deepcopy(getattr(src,k)))
    obj.trace=[]
    return obj


def validate_trace(trace,time,ms):
    if not np.isfinite(trace).all() or not np.isfinite(time):
        raise Rejected('无效积分读数')
    jaws=trace[:,8:10]
    if jaws.min()<0:
        raise Rejected(f'钳瓣低于下限 {np.rad2deg(jaws.min()):.4f}°')
    if jaws.max()>np.deg2rad(25):
        raise Rejected(f'钳瓣超过上限 {np.rad2deg(jaws.max()):.4f}°')
    if abs(time-ms*.001)>1e-7:
        raise Rejected('积分时钟异常')


class Cartesian:
    study_type=PortStudy
    lane=0
    allow_hold=False

    def inside(self,end):
        return not (np.any(end-self.pick < [-68,-32,-12]) or np.any(end-self.pick > [40,80,58]))

    def prepare_approach(self):
        pass

    def solve_path(self,seed,displacement):
        return fit(self.left,seed,displacement)

    def make_lab(self):
        return Lab('C7-BA01')

    def __init__(self):
        self.lab=l=self.make_lab()
        p=l.plan
        self.study=s=self.study_type()
        ports=np.array(p['ports'])
        if any(abs(norm(s.local(pt))-1)>1e-6 for pt in ports):
            raise Rejected('RCM 不在椭球表面')
        s.set_ports(ports)
        self.ports=ports
        self.H=np.array(p['H'])
        self.inv=np.linalg.inv(self.H)
        self.board=fixture(l.m,self.H)
        root=np.array(p['root'])
        s.config['arms']['left']['instrument'].update(q=root[6:11].tolist(),gripper_opening=1.)
        self.left=Chain(s,'left',root[:6],ports[0])
        self.right=Chain(s,'right',root[11:],ports[1])
        self.scene=dict(plan={k:v for k,v in p.items() if k not in ('steps','trace_hash','root')},
                        targets=l.targets.tolist(),root=p['root'],key=l.key)
        self.prepare_approach()
        self.display=[l.frame(0,'start')]
        while l.timeline[l.index][1]!='grasp_pose':
            self.display.extend(l.step())
        if l.issues:
            raise Rejected(str(l.issues))
        attach_arms(l,self.display)
        self.q=np.array(l.poses[l.node][0])
        self.origin=self.tip(self.q)
        self.orientation=self.left.pose(self.q[None,:11])[1][0]
        self.key='C7-BA01 / XYZ'
        grasp=l.poses[l.timeline[l.index][2][-1][0]][0]
        self.pick=self.tip(np.array(grasp))
        # The landing target follows the actual offset of the grasp on the rim.
        self.delta=(l.targets[0]-np.array(p['lanes'][0]['ring'][:2]))*1000
        self.inputs=[]
        self.state='approach'
        self.closed=False
        self.done=False
        self.result=None
        self.revision=0

    @property
    def ms(self):
        return self.lab.ms

    def tip(self,q):
        tip=self.left.pose(q[None,:11])[0][0]
        return (self.inv[:3,:3]@tip+self.inv[:3,3])*1000

    def desired_rotation(self,action,delta,count):
        return self.orientation

    def path(self,action,delta):
        start=self.q
        if action=='move':
            v=vector(delta)
            end=self.tip(start)+v
            if not self.inside(end):
                raise Rejected('超出本工位 XYZ 训练范围')
            count=int(np.ceil(norm(v)/2))
            u=np.linspace(0,1,count+1)
            w=u*u*(3-2*u)
            path=np.tile(start,(count+1,1))
            path[:,:11],mm,deg=self.solve_path(path[:,:11],w[:,None]*(self.H[:3,:3]@v)*.001)
            if mm>.15 or deg>.3:
                raise Rejected(f'定位误差 {mm:.3f} mm，姿态误差 {deg:.3f}°')
            dt=.06
            label='transfer' if self.closed else 'approach'
        elif action=='hold' and self.allow_hold:
            path=np.tile(start,(2,1))
            dt=.02
            mm=deg=0.
            label='transfer' if self.closed else 'approach'
        elif action=='yaw':
            path,dt,mm,deg=self.turn_path(delta)
            label='transfer' if self.closed else 'approach'
        else:
            path=np.tile(start,(2,1))
            mm=deg=0.
            dt=.1
            label={'close':'grasp_pose','open':'lower_to_peg','finish':'approach'}[action]
        if np.any(path[:,:11]<self.left.lo) or np.any(path[:,:11]>self.left.hi):
            raise Rejected('左臂或腕部达到限位')
        audit=validate(self.study,(self.left,self.right),self.ports,self.board,[(self.lane,label,dt,path)])
        R=self.left.pose(path[:,:11])[1]
        goal=self.desired_rotation(action,delta,len(path))
        angle=float(np.rad2deg(Rotation.from_matrix(R@np.swapaxes(goal,-1,-2)).magnitude()).max())
        if angle>1:
            raise Rejected('累计姿态偏差超过 1°')
        speed=float(np.max(abs(np.diff(path[:,:6],axis=0))/(dt*self.left.speed)))
        margin=float(np.rad2deg(np.minimum(path[:,:11]-self.left.lo,
                                            self.left.hi-path[:,:11])).min())
        audit.update(fit_mm=float(mm), fit_deg=float(deg), angle_deg=angle,
                     min_margin_deg=margin,arm_speed_ratio=speed)
        return path,dt,audit

    def open_moves(self,path,dt):
        return [(1,.015,.2),(1,.005,.1),(1,.005,.2)]

    def can_yaw(self,delta):
        return self.closed and hasattr(self,'turn_path')

    def attempt(self,action,delta=None):
        lane=self.lane
        if (self.done or self.revision>=120 or
                action not in ('move','open','close','finish') and
                not (action=='hold' and self.allow_hold) and
                not (action=='yaw' and self.can_yaw(delta))
                or (action=='close' and self.state!='approach')
                or (action=='open' and not self.closed)
                or (action=='finish' and self.state!='released')):
            raise Rejected('当前阶段不能执行该操作')
        path,dt,audit=self.path(action,delta)
        l=clone(self.lab)
        poses=[[q.tolist(),self.inv@wrist_pose(self.study.state,q[:11]),
                self.inv@right_base_pose(self.study.state,q[11:])] for q in path]
        if action=='close':
            c=float(l.m.actuator_ctrlrange[0,1])
            moves=[(1,c,.5),(1,c,.2)]
        elif action=='open':
            moves=self.open_moves(path,dt)
        elif action=='finish':
            moves=[(1,l.ctrl,1.)]
        else:
            moves=[(i,l.ctrl,dt) for i in range(1,len(path))]
        t0=l.ms
        frames=[]
        j=0
        phase='transfer' if self.closed and action in ('move','yaw','hold') else action
        for i,c,duration in moves:
            for _ in motion_steps(l.m,l.d,poses[j][1],poses[i][1],l.ctrl,c,duration,
                                  (poses[j][2],poses[i][2])):
                l.ms+=1
                l._contact(lane,phase)
                if l.issues:
                    raise Rejected('物理接触冲突 '+','.join(sorted(l.issues)))
                if not np.isfinite(l.d.qpos).all() or not np.isfinite(l.d.qvel).all():
                    raise Rejected('物理积分异常')
                lift=1000*(l.d.xipos[l.rings[lane],2]-l.plan['lanes'][lane]['ring'][2])
                l.lift[lane]=max(l.lift[lane],float(lift))
                if (l.ms-t0)%40==0:
                    frames.append(l.frame(lane,phase))
            j=i
            l.ctrl=c
        if not frames or frames[-1]['ms']!=l.ms:
            frames.append(l.frame(lane,phase))
        trace=np.asarray(l.trace)
        validate_trace(trace,l.d.time,l.ms)
        prev=np.vstack((self.lab.trace[-1],trace))
        if any(norm(np.diff(prev[:,k:k+3],axis=0)).max()>=.001 for k in (0,3)):
            raise Rejected('工件位置不连续')
        if action=='close' and l.contacts[lane]!=2:
            raise Rejected('未形成双瓣接触，请调整 XYZ 后重试')
        # Give the shared display FK only the local knots for this command.
        for f in frames:
            f['ms']-=t0
        proxy=SimpleNamespace(m=l.m,poses=poses,timeline=[(lane,phase,moves)],
              plan=dict(H=self.H,steps=[(0,phase,dt,[0])],ms=l.ms-t0))
        attach_arms(proxy,frames)
        for f in frames:
            f['ms']+=t0
        if action=='close':
            self.state='holding'
            self.closed=True
        if action=='open':
            self.state='released'
            self.closed=False
        self.lab=l
        self.q=path[-1].copy()
        self.display.extend(frames)
        self.revision+=1
        self.inputs.append(dict(action=action,delta=delta,ms=l.ms,audit=audit,
                         knots=path.tolist(),dt=dt,
                         q=self.q.tolist(),tip_mm=self.tip(self.q).tolist(),contacts=l.contacts[lane],lane=lane))
        if action=='finish':
            self.done=True
            self.state='done'
            self.result=self.assess(lane)
        return frames

    def assess(self,lane):
        l=self.lab
        err=float(norm(l.d.xipos[l.rings[lane],:2]-l.targets[lane])*1000)
        checks=dict(lift=l.lift[lane]>25,hold=(l.retained()[lane] or 0)>=.95,
                    seated=l._seated(lane),clearance=l.ms-l.last_touch[lane]>=80,
                    landing=err<=1.5,contacts=not l.issues)
        return dict(passed=all(checks.values()),error_mm=err,
                    checks={k:bool(v) for k,v in checks.items()},hold=l.retained()[lane],
                    lift_mm=l.lift[lane],time_ms=l.ms)

    def target(self):
        return dict(pick=self.pick,up=self.pick+[0,0,35],
                    across=self.pick+np.r_[self.delta,35],
                    drop=self.pick+np.r_[self.delta,-4],
                    retreat=self.pick+np.r_[self.delta,21])


if __name__=='__main__':
    import time
    lab=Cartesian()
    print('start',lab.origin,lab.pick,lab.delta,flush=True)
    for key in ('pick','close','up','across','drop','open','retreat','finish'):
        t=time.perf_counter()
        if key in lab.target():
            lab.attempt('move',(lab.target()[key]-lab.tip(lab.q)).tolist())
        else:
            lab.attempt(key)
        print(key,lab.lab.contacts,lab.lab.retained(),lab.lab.lift,lab.inputs[-1]['audit'],
              round(time.perf_counter()-t,3),flush=True)
    print(lab.result)

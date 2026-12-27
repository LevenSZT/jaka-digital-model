"""Two free blunt arcs. Only the left CAD jaws move after approach."""
from pathlib import Path
from copy import copy
import sys
import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'patch_pair'))
from pair35 import Pair, Balanced, Rejected, norm
from balanced import rebalance
from xyz33 import Lab


class Arc(Balanced):
    lane=1
    posts='BD'
    waypoint=Pair.waypoint
    combined=Pair.combined

    def make_lab(self):
        return Lab('C7-arc07')

    def __init__(self,mode='fast'):
        super().__init__(mode)
        l=self.lab
        self.key='C7-arc07 / XYZ 36'
        self.scene.update(key=self.key,arc36=True)
        self.first=None
        self.command_yaw=0.
        self.clear=[None,None]
        self.picks={i:self.tip(np.array(l.poses[moves[-1][0]][0]))
                    for i,name,moves in l.timeline if name=='grasp_pose'}
        self.shifts=(l.targets-l.d.xipos[l.rings,:2])*1000
        self.select(1)

    def select(self,lane):
        self.lane=lane
        self.pick=self.picks[lane]
        self.delta=self.shifts[lane]

    def inside(self,end):
        return bool(np.all(end-self.picks[1]>=[-105,-35,-12]) and
                    np.all(end-self.picks[1]<=[35,65,58]))

    def target(self):
        goals=super().target()
        goals['above']=self.pick+[0.,0.,35.]
        goals['retreat']=self.pick+np.r_[self.delta,35]
        return goals

    def desired_rotation(self,action,delta,count):
        u=np.linspace(0,1,count)
        angles=self.command_yaw+(delta*u*u*(3-2*u) if action=='yaw' else 0.)
        return Rotation.from_euler('z',angles,degrees=True).as_matrix()@self.orientation

    def turn_path(self,delta):
        if (type(delta) not in (int,float) or not .5<=abs(delta)<=8 or
                abs(self.command_yaw+delta)>8):
            raise Rejected('单次转角 0.5–8°，累计指令限于 ±8°')
        if self.tip(self.q)[2]-self.pick[2]<25:
            raise Rejected('请提起至 25 mm 以上再转向')
        path=np.tile(self.q,(int(np.ceil(abs(delta)*2))+1,1))
        goal=self.desired_rotation('yaw',delta,len(path))
        path[1:,:11]=rebalance(self.left,path[1:,:11],goal[1:])
        tip,r,_=self.left.pose(path[:,:11])
        mm=1000*norm(tip-tip[0]).max()
        deg=np.rad2deg(Rotation.from_matrix(r@goal.transpose(0,2,1)).magnitude()).max()
        if mm>.15 or deg>.3:
            raise Rejected('转向时钳尖或姿态偏差超限')
        return path,.06,mm,deg

    def path(self,action,delta):
        if action=='open':
            # Withdraw after opening. Audit the withdrawal with open jaws.
            _,_,opening=super().path('open',None)
            trial=copy(self)
            trial.closed=False
            path,dt,audit=Balanced.path(trial,'move',[0.,0.,3.5])
            audit['opening']=opening
            return path,dt,audit
        return super().path(action,delta)

    def open_moves(self,path,dt):
        return ([(0,.015,.2),(0,.005,.1)] +
                [(i,.005,dt) for i in range(1,len(path))]+[(len(path)-1,.005,.2)])

    def yaw(self):
        l=self.lab
        r=l.d.xmat[l.rings].reshape(-1,3,3)@l.origin.transpose(0,2,1)
        return Rotation.from_matrix(r).as_euler('zyx',degrees=True)[:,0].tolist()

    def attempt(self,action,delta=None):
        frames=super().attempt(action,delta)
        if action=='yaw':
            self.command_yaw+=delta
        if action=='open':
            self.clear[self.lane]=self.ms-self.lab.last_touch[self.lane]
        self.inputs[-1].update(command_deg=self.command_yaw,yaw_deg=self.yaw())
        if action=='finish':
            if self.lane==1 and self.result['passed']:
                self.first=self.result
                self.inputs[-1]['checkpoint']=self.first
                self.done=False
                self.state='approach'
                self.result=None
                self.select(0)
            else:
                self.result=self.combined()
        return frames

    def assess(self,lane):
        r=super().assess(lane)
        yaw=self.yaw()[lane]
        r.update(yaw_deg=yaw,release_ms=self.clear[lane])
        r['checks'].update(heading=abs(yaw)<=5,landing=r['error_mm']<=3,
                           release=(self.clear[lane] or 0)>=80)
        r['passed']=all(r['checks'].values())
        return r

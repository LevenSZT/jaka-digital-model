"""Single left CAD tool, two free rings. Right arm stays parked after approach."""
from pathlib import Path
from copy import copy, deepcopy
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'patch_margin'))
from balanced import Balanced, Rejected, norm


def assignment(value):
    if (type(value) is not str or len(value)!=2 or len(set(value))!=2
            or any(x not in 'ABCD' for x in value)):
        raise Rejected('橙环和绿环须选择不同目标柱')
    return value


class Pair(Balanced):
    def __init__(self,posts='BD',mode='fast'):
        assignment(posts)
        super().__init__(mode)
        self.configure(posts)

    def configure(self,posts):
        self.posts=assignment(posts)
        self.key='C7 / '+posts+' / XYZ 35'
        l=self.lab
        l.plan=p=deepcopy(l.plan)
        p['targets']=posts
        l.wrong=[]
        for lane,dest in enumerate(posts):
            pos=l.m.geom('peg'+dest).pos[:2].copy()
            l.targets[lane]=pos
            p['lanes'][lane]['peg'][:2]=pos.tolist()
            l.wrong.append({l.m.geom('peg'+x).id for x in 'ABCD' if x!=dest})
        self.scene.update(key=self.key,targets=l.targets.tolist(),pair=True,
                          plan={k:v for k,v in p.items() if k not in ('steps','trace_hash','root')})
        self.starts=np.array([x['ring'] for x in p['lanes']])*1000
        self.first_pick=self.pick.copy()
        self.first=None
        self.select(0)

    def select(self,lane):
        self.lane=lane
        self.pick=self.first_pick+self.starts[lane]-self.starts[0]
        self.delta=self.lab.targets[lane]*1000-self.starts[lane,:2]

    def inside(self,end):
        # Cover the two pickup sites and all four pegs in board coordinates.
        return bool(np.all(end-self.first_pick>=[-95,-32,-12]) and
                    np.all(end-self.first_pick<=[77,80,58]))

    def target(self):
        goals=super().target()
        goals['retreat']=self.pick+np.r_[self.delta,33]
        goals['above']=self.pick+[0.,0.,33.]
        return goals

    def attempt(self,action,delta=None):
        frames=super().attempt(action,delta)
        if action!='finish':
            return frames
        if self.lane==0 and self.result['passed']:
            self.first=self.result
            self.inputs[-1]['checkpoint']=self.first
            self.done=False
            self.state='approach'
            self.result=None
            self.select(1)
            return frames
        self.result=self.combined()
        return frames

    def waypoint(self,name):
        valid={'approach':('above','pick'),'holding':('up','across','drop'),
               'released':('retreat',)}
        if name not in valid.get(self.state,()):
            raise Rejected('当前阶段无法前往该目标')
        start=self.tip(self.q)
        end=self.target()[name]
        if norm(end-start)<.05:
            raise Rejected('已在目标附近')
        # Each attempt replaces the physics data with a new copy. Keep the
        # command lists private too, so a failed later segment commits nothing.
        trial=copy(self)
        trial.inputs=self.inputs.copy()
        trial.display=self.display.copy()
        frames=[]
        for point in segments(start,end):
            frames.extend(trial.attempt('move',(point-trial.tip(trial.q)).tolist()))
            trial.inputs[-1]['waypoint']=name
        self.__dict__.update(vars(trial))
        return frames

    def combined(self):
        # Re-evaluate both objects in the final world, including the first placement.
        rings=[self.assess(i) for i in (0,1)]
        checks={f'{i+1}_{name}':value for i,r in enumerate(rings)
                for name,value in r['checks'].items()}
        return dict(passed=all(checks.values()),checks=checks,
                    error_mm=max(r['error_mm'] for r in rings),time_ms=self.ms,
                    hold=self.lab.retained(),lift_mm=self.lab.lift.copy(),rings=rings,
                    first=self.first,posts=self.posts)


def segments(start,end):
    count=max(1,int(np.ceil(norm(end-start)/70)))
    return np.linspace(start,end,count+1)[1:]

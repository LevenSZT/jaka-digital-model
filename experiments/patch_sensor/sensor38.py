"""Timestamped synthetic object sensor. CAD, joint encoders and safety monitors stay local."""
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'patch_servo'))
from servo37 import Servo, Rejected, STEPS, world
from scripts.dual_lab import Lab

# XY/Z sigma (mm), yaw sigma (degrees), inclusive latency range (ms), Bernoulli loss.
CHANNELS={'clean':(0.,0.,0,0,0.),'mixed':(.10,.35,8,32,.12),
          'stress':(.22,.80,30,80,.30)}
PROFILES=tuple(CHANNELS)+('burst','outage')
PERIOD=5
MAX_AGE=100
MAX_WAIT=120
HOLD_MS=20
SLIP_MM=3.


class Missing(Rejected):
    pass


def guard(contact_count,displacement,bad_ms):
    if not np.isfinite(displacement) or displacement>SLIP_MM:
        raise Rejected('工件相对腕部位移异常')
    bad_ms=0 if contact_count==2 else bad_ms+1
    if bad_ms>=5:
        raise Rejected('连续 5 ms 双瓣接触不足')
    return bad_ms


class StreamLab(Lab):
    # Replace tuples instead of mutating a shared list on a speculative lab copy.
    raw=()
    anchor=None
    bad_ms=0
    peak=0.

    def _contact(self,lane,name):
        super()._contact(lane,name)
        d=self.d
        if name in ('close','transfer'):
            w=self.m.body('wrist').id
            rel=d.xmat[w].reshape(3,3).T@(d.xipos[self.rings[lane]]-d.xpos[w])
            if name=='close':
                self.anchor=rel
                self.bad_ms=0
            else:
                slip=float(1000*np.linalg.norm(rel-self.anchor))
                self.bad_ms=guard(self.contacts[lane],slip,self.bad_ms)
                self.peak=max(self.peak,slip)
        if self.ms%PERIOD or not hasattr(self,'origin'):
            return
        r=d.xmat[self.rings].reshape(-1,3,3)
        rel=r@self.origin.transpose(0,2,1)
        heading=np.rad2deg(np.arctan2(-r[:,0,1],r[:,0,0]))
        yaw=np.rad2deg(np.arctan2(-rel[:,0,1],rel[:,0,0]))
        values=np.column_stack((d.xipos[self.rings]*1000,heading,yaw,self.contacts))
        self.raw=(*self.raw[-(MAX_AGE//PERIOD):],(self.ms,values))


def packets(raw,seed,lane,now,channel,blackout=None):
    """Randomness keyed by capture time, never by request number or policy."""
    xy,angle,dt0,dt1,loss=CHANNELS[channel]
    received=[]
    for stamp,values in raw:
        if not 0<=now-stamp<=MAX_AGE:
            continue
        if blackout and blackout[0]<=stamp<blackout[1]:
            continue
        rng=np.random.default_rng([38,2**32 if seed is None else seed,stamp,lane])
        delay=int(rng.integers(dt0,dt1+1))
        if stamp+delay>now or rng.random()<loss:
            continue
        noise=rng.normal(size=4)*[xy,xy,xy,angle]
        x,y,z,h,yaw,touch=values[lane]
        received.append(dict(capture=stamp,arrival=stamp+delay,contacts=int(touch),
                             xyz=(np.array([x,y,z])+noise[:3]).tolist(),
                             heading=float(h+noise[3]),yaw=float(yaw+noise[3])))
    return sorted(received,key=lambda p:p['arrival'])


def estimate(received,now,width):
    """Newest distinct captures first. Ignore reordering and future deliveries."""
    rows={}
    for p in received:
        stamp=p['capture']
        if (type(stamp) is int and type(p['arrival']) is int and
                now-MAX_AGE<=stamp<=p['arrival']<=now):
            rows.setdefault(stamp,p)
    if len(rows)<width:
        raise Missing('有效反馈不足')
    chosen=[rows[k] for k in sorted(rows,reverse=True)[:width]]
    numbers=np.array([[*p['xyz'],p['heading'],p['yaw']] for p in chosen])
    if not np.isfinite(numbers).all() or any(p['contacts'] not in (0,1,2) for p in chosen):
        raise Rejected('传感器读数无效')
    # Motions are confined to a small yaw range; never average across the wrap.
    if np.any(np.abs(numbers[:,3:])>90):
        raise Rejected('超出偏航观测范围')
    x,y,z,h,yaw=np.median(numbers,axis=0).tolist()
    return dict(xy=[x,y],z=z,heading=h,yaw=yaw,contacts=chosen[0]['contacts'],
                samples=chosen,age_ms=now-chosen[0]['capture'])


class Sensor(Servo):
    allow_hold=True

    def __init__(self,profile='mixed',seed=None,mode='fast',filtering='median'):
        if profile not in PROFILES or filtering not in ('median','latest'):
            raise ValueError('Invalid channel or estimator')
        self.profile=profile
        self.channel=profile if profile in CHANNELS else 'mixed'
        self.width=1 if filtering=='latest' or profile=='clean' else 3
        self.wait_ms=0
        self.blackout=None
        super().__init__('servo',seed,mode)
        self.key='C7-arc07 / 38 / '+profile+' / '+filtering
        # Replace the legacy truth-based approach offsets before any issued command.
        initial=[self.measure(i) for i in (0,1)]
        self.shifts=self.lab.targets*1000-np.array([v['xy'] for v in initial])
        self.select(1)
        self.scene.update(sensor38=True,key=self.key,profile=profile,filtering=filtering,
                          initial=initial,width=self.width)

    def make_lab(self):
        return world(StreamLab('C7-arc07'),self.case)

    def measure(self,i):
        rows=packets(self.lab.raw,self.case['seed'],i,self.ms,self.channel,self.blackout)
        return estimate(rows,self.ms,self.width)

    def observe(self):
        # ms is estimator time. Raw sample timestamps are preserved in samples.
        i=self.lane
        l=self.lab
        rid=l.rings[i]
        obs=self.measure(i)
        home=(l.m.body_pos[rid]+l.m.body_ipos[rid])*1000
        return dict(ms=self.ms,lane=i,tip=self.tip(self.q).tolist(),pick=self.pick.tolist(),
                    target=(1000*l.targets[i]).tolist(),home=home[:2].tolist(),
                    height=float(obs['z']-home[2]),command=self.command_yaw,**obs)

    def attempt(self,action,delta=None):
        start=self.ms
        frames=super().attempt(action,delta)
        if action=='close' and self.lane==1 and self.profile in ('burst','outage'):
            self.blackout=(start,self.ms+(35 if self.profile=='burst' else 500))
        return frames

    def advance(self):
        try:
            frames=super().advance()
        except Missing:
            if self.wait_ms>=MAX_WAIT:
                raise Rejected('观测中断达 120 ms，停止推进') from None
            t=self.ms
            frames=self.attempt('hold')
            self.wait_ms+=self.ms-t
            self.inputs[-1]['wait']=dict(stage=STEPS[self.index],since=t,elapsed=self.wait_ms)
            return frames
        self.wait_ms=0
        return frames

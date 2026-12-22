"""Offline URDF approach + MuJoCo patch experiment. Run from the project root.
All Cartesian action offsets use millimetres. World matrices use metres.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from functools import lru_cache
import numpy as np
import trimesh
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.lab_layout import Chain, PortStudy, Rotation
from scripts.dual_lab import library
from scripts.check_patch_pick import build as baseline_model, mj, JAWS, motion_steps
from scripts.compare_dual_rcm import ARMS
from pico_teleop.sim.instrument import instrument_geometry
from fixture import build

V = Path(__file__).resolve().parent
# The two rails change between fixtures, the CAD hinge axes do not.
m = baseline_model()
y=m.joint("jaw_c3").axis.copy()
x=np.array([0.,1.,0.]);x-=y*(x@y);x/=np.linalg.norm(x)
R=Rotation.from_rotvec([0,-.053,0]).as_matrix()@np.array([x,y,np.cross(x,y)])
T=np.eye(4);T[:3,:3]=R;T[:3,3]=-R@m.body("jaw_c3").pos
def inv(a):return np.linalg.inv(a)
@lru_cache(None)
def rig(arm):
    p=library()['plans'][arm+'-BA01']
    s=PortStudy();ports=np.array(p['ports']);s.set_ports(ports)
    root=np.array(p['root'])
    s.config['arms']['left']['instrument'].update(q=root[6:11].tolist(),gripper_opening=1.)
    return s,ports,root,Chain(s,'left',root[:6],ports[0]),Chain(s,'right',root[11:],ports[1])

def fit(l,seed,p,R,it=60,reg=.001):
    """Damped least squares with an active set for angle bounds."""
    q=seed.copy()
    def residual(x):
        u,A,e=l.pose(x)
        rv=Rotation.from_matrix(A@R.swapaxes(-1,-2)).as_rotvec()
        return np.column_stack([u-p,.055*rv,e])
    # The 55 mm lever arm turns the rotation residual into metres.
    for i in range(it):
        r=residual(q)
        if np.max(abs(r))<1e-9:break
        J=np.stack([(residual(q+d)-r)*1e6 for d in np.eye(11)*1e-6],axis=2)
        for _ in range(6):
            jt=J.transpose(0,2,1)
            dx=np.linalg.solve(jt@J+reg**2*np.eye(11), -jt@r[:,:,None])[:,:,0]
            bad=((q<=l.lo+1e-7)&(dx<0))|((q>=l.hi-1e-7)&(dx>0))
            if not bad.any():break
            J=np.where(bad[:,None,:],0.,J)
        q=np.clip(q+dx/np.maximum(1,abs(dx).max(1,keepdims=True)/.14),l.lo,l.hi)
    return q,np.linalg.norm(residual(q),axis=1)*1e3
def boards(v):
    h=np.tile(np.eye(4),(len(v),1,1))
    h[:,:3,:3]=Rotation.from_euler('z',v[:,3],degrees=True).as_matrix()
    h[:,:3,3]=v[:,:3]*.001
    return h
def solve(l,q,H,d):
    W=H@T
    W[:,:3,3]+=(H[:,:3,:3]@np.asarray(d)[:,:,None])[:,:,0]*.001
    return fit(l,q,W[:,:3,:3]@l.grip+W[:,:3,3],W[:,:3,:3])

def board(H,m):
    b=trimesh.collision.CollisionManager()
    for i in range(3):
        g=m.geom(i)
        A=H.copy();A[:3,3]+=H[:3,:3]@g.pos
        b.add_object(g.name,trimesh.creation.box(2*g.size),A)
    return b
def project(L,q):
    x=q.copy()
    def axis(q):
        M=L.fk(q)[:,-1]
        d=M[:,:3,:3]@L.point+M[:,:3,3]-L.port
        a=M[:,:3,:3]@L.direction
        return d-(d*a).sum(1)[:,None]*a
    for k in range(9):
        e=axis(x);J=np.stack([(axis(x+v)-e)*1e6 for v in np.eye(6)*1e-6],axis=2)
        dx=np.linalg.solve(J.transpose(0,2,1)@J+np.eye(6)*.002**2,-J.transpose(0,2,1)@e[:,:,None])[:,:,0]
        x+=dx
    return x
def plan(arm,dx=0,dy=-32,z=3,angle=.418,style=0,count=60,depth=0,down=44,base=(-740,-45,-390,180)):
    """Build the 5 ms joint path and FK wrist targets in bench coordinates."""
    s,ps,q,l,r=rig(arm)
    H=boards(np.array([base]))[0]
    def go(start,pts):
        x,e=solve(l,np.tile(start,(len(pts),1)),np.repeat(H[None],len(pts),axis=0),pts)
        if e.max()>.001:raise ValueError('fit '+str(e.max()))
        return np.column_stack([x,np.tile(q[11:],(len(x),1))])
    def ramp(n):
        u=np.arange(1,n+1)/n
        return u*u*(3-2*u)
    def bridge(a,b):
        n=300
        while True:
            p=a+ramp(n)[:,None]*(b-a)
            p[:-1,:6]=project(l,p[:-1,:6])
            speed=abs(np.diff(np.vstack([a,p]),axis=0)[:,:6])/.005/l.speed
            if speed.max()<=.95:return p
            n=int(np.ceil(n*speed.max()/.90))
            if n>1000:raise ValueError(speed.max())
    path=[];ctrl=[];phases=[]
    prev=np.array([-24,0,0]);c0=.005
    for name,pos,c,n in [
        ("enter",[0,0,0],.005,48),("align",[0,0,0],.29,18),
        ("close",[0,0,0],angle,4),("hold",[0,0,0],angle,6),
        ("lift",[0,0,28],angle,44),("transfer",[0 if style==2 else dx,-32 if style==2 else dy,28],angle,int(count)),
        ("lower",[dx,dy,z],angle,int(down)),
        ("release",[dx,dy,0 if style==1 else z],.005,17),
        ("withdraw",[dx-22,dy,0 if style==1 else z],.005,36)]:
        path.extend(np.array([depth,0,0])+prev+ramp(n)[:,None]*(np.array(pos)-prev))
        ctrl.extend(c0+ramp(n)*(c-c0));phases.extend([name]*n)
        prev=np.array(pos);c0=c
    x=go(q[:11],[[0,0,0]])[0]
    p=go(x[:11],[[-24+depth,0,0]]+path)
    a=bridge(q,p[0]);b=bridge(p[-1],q)
    Q=np.vstack([q,a,p[1:],b,np.tile(q,(36,1))])
    phases=['approach']*len(a)+phases+['return']*len(b)+['rest']*36
    controls=np.r_[np.full(len(a)+1,.005),ctrl,np.full(len(b)+36,.005)]
    pos,A,e=l.pose(Q[:,:11])
    W=np.tile(np.eye(4),(len(Q),1,1))
    W[:,:3,:3]=A;W[:,:3,3]=pos-A@l.grip
    speed=abs(np.diff(Q,axis=0)[:,:6])/.005/l.speed
    print(arm,len(Q),speed.max(),np.linalg.norm(e,axis=1).max(),np.minimum(Q[:,:11]-l.lo,l.hi-Q[:,:11]).min(),flush=True)
    return Q,inv(H)@W,phases,controls,H

def trial(arm,dx=0,dy=-32,z=3,dt=.0001,angle=.418,mu=.65,rail=5.5,young=40000,style=0,count=60,depth=0,n=7,down=44):
    if dt not in (.0001,.00005) or n not in (7,9) or count<2 or down<2:
        raise ValueError("Invalid solver interval, mesh or trajectory duration")
    Q,poses,names,c,H=plan(arm,dx,dy,z,angle,style,count,depth,down)
    m=build(dt,mu=mu,rail=rail,young=young,n=int(n))
    d=mj.MjData(m)
    jaws=[m.body(j).id for j in JAWS]
    addresses=[m.jnt_qposadr[m.joint(name).id] for name in JAWS]
    d.qpos[addresses]=.005
    rows=[]
    phases={}
    frames=[]
    t=0
    last=poses[0]
    ctrl=.005
    force=np.zeros(6)
    initial=m.flex_edge
    mj.mj_forward(m,d)
    lengths=lambda xyz: np.linalg.norm(xyz[initial[:,0]]-xyz[initial[:,1]],axis=1)
    rest=lengths(d.flexvert_xpos)
    strain=0.
    for j,phase in enumerate(names,1):
        if j==1 or phase!=names[j-2]:start=len(rows)
        target=poses[j]
        for _ in motion_steps(m,d,last,target,ctrl,c[j],.005):
            t+=1
            if abs(d.time-t*dt)>1e-8 or not np.isfinite(d.qpos).all() or any(a.number for a in d.warning):
                raise RuntimeError(f"solver warning or time discontinuity at {phase} / {t}")
            ids=d.contact.geom
            normals=np.zeros(2)
            surfaces=set()
            for k in np.flatnonzero((ids<0).any(axis=1)):
                geom=int(ids[k].max())
                if geom<0:
                    continue
                mj.mj_contactForce(m,d,k,force)
                if force[0]<=1e-8:
                    continue
                body=m.geom_bodyid[geom]
                if body in jaws:
                    normals[jaws.index(body)]+=force[0]
                elif body==0:
                    surfaces.add(m.geom(geom).name)
            xyz=d.flexvert_xpos*1000.
            strain=max(strain,abs(lengths(d.flexvert_xpos)/rest-1.).max())
            q=np.rad2deg(d.qpos[addresses])
            row=[int(np.count_nonzero(normals)),int((ids>=0).all(axis=1).sum()),
                 xyz[:,2].min(),*xyz.mean(0),-d.contact.dist.min(initial=0.)*1000,
                 int("plate" in surfaces),int(bool(surfaces)),q.min(),q.max(),*normals]
            rows.append(row)
            if t%round(.005/dt)==0:
                transforms=np.column_stack((d.xmat[jaws],d.xpos[jaws]*1000))
                frames.append(dict(t=round(t*dt*1000,5),phase=phase,jaw=d.qpos[addresses].tolist(),xyz=xyz.round(5).tolist(),
                                   transforms=transforms.round(8).tolist(),row=row))
        last=target
        ctrl=c[j]
        if j<len(names) and phase==names[j]:continue
        a=np.asarray(rows[start:])
        phases[phase]=dict(dual=(a[:,0]==2).mean(),minimum_jaws=a[:,0].min(),
                           last_jaws=a[-1,0],min_z_end_mm=a[-1,2],
                           center_mm=a[-1,3:6].tolist(),surface_end=bool(a[-1,8]),
                           peak_overlap_mm=a[:,6].max(),support_fraction=a[:,8].mean())
    a=np.asarray(rows)
    lift=phases["lift"]["center_mm"][2]-phases["hold"]["center_mm"][2]
    travel=phases["lift"]["center_mm"][1]-phases["transfer"]["center_mm"][1]
    end=phases["rest"]["center_mm"]
    final=a[-round(.05/dt):]
    flags=dict(closed=phases["hold"]["last_jaws"]==2,
               bilateral=all(phases[k]["dual"]>=.95 for k in ("lift","transfer","lower")),
               lift=lift>25. and phases["lift"]["min_z_end_mm"]>0,
               transport=travel>20. and phases["transfer"]["support_fraction"]==0,
               held_until_open=phases["lower"]["last_jaws"]==2,
               released=phases["release"]["last_jaws"]==0 and np.all(final[:,0]==0),
               resting=np.all(final[:,7]==1) and np.ptp(final[:,3:6],axis=0).max()<.2,
               rigid_clear=a[:,1].max()==0, overlap=a[:,6].max()<.4,
               hinge=a[:,9].min()>=0 and a[:,10].max()<=25)
    result=dict(passed=all(flags.values()),checks={k:bool(v) for k,v in flags.items()},
                dt=dt,angle=angle,mu=mu,steps=t,phase=phases,peak_strain=strain,
                lift_mm=lift,travel_mm=travel,end_mm=end,peak_overlap_mm=a[:,6].max(),
                angle_range_deg=[a[:,9].min(),a[:,10].max()],
                final_offset_mm=np.linalg.norm(np.array(end[:2])-[21,-32]))
    return result,frames,Q,H


def audit(out,rail=5.5):
    result=json.loads((out/'result.json').read_text())
    frames=json.loads((out/'frames.json').read_text())
    args=result['args'];arm=args[0]
    if len(args)>7:rail=args[7]
    s,ps,root,l,r=rig(arm)
    data=np.load(out/'path.npz')
    Q,H=data['Q'],data['H']
    B=board(H,build(rail=rail))
    if not (len(Q)==len(frames)+1 and np.allclose(Q[[0,-1]],root,atol=1e-10,rtol=0)
            and np.all(Q[:,11:]==root[11:]) and np.isfinite(Q).all()):
        raise ValueError('Broken path')
    jaw=np.vstack([[.005,.005],[f['jaw'] for f in frames]])
    lo=np.r_[l.lo,r.lo];hi=np.r_[l.hi,r.hi]
    margin=np.minimum(Q-lo,hi-Q).min()
    speed=(abs(np.diff(Q,axis=0))/.005)
    ratio=np.max(np.c_[speed[:,:6]/l.speed,speed[:,11:]/r.speed])
    if margin<0 or ratio>1 or jaw.min()<0 or jaw.max()>np.deg2rad(25):
        raise ValueError((margin,ratio,jaw.min(),jaw.max()))
    X=np.c_[Q,jaw]
    n=np.maximum(1,np.ceil(abs(np.diff(X,axis=0)).max(axis=1)/np.deg2rad(.5))).astype(int)
    states=np.vstack([X[0]]+[np.linspace(a,b,k+1)[1:] for a,b,k in zip(X,X[1:],n)])
    tips=[[],[]]
    gap=fixture=np.inf;axis=0.;rod=np.inf
    for j,row in enumerate(states):
        q=row[:17]
        setting=s.config['arms']['left']['instrument']
        setting.update(q=q[6:11].tolist(),gripper_opening=float(1-row[17]/np.deg2rad(25)))
        for i,(name,x) in enumerate(zip(ARMS,(q[:6],q[11:]))):
            reason,metrics=s.kinematics(name,x,ps[i])
            if reason:raise ValueError((j,name,reason))
            geom=s.geometry(name,x)
            tips[i].append(geom['tip'])
            axis=max(axis,metrics['rcm_m'])
            rod=min(rod,metrics['rod_margin_m'])
            if i and j:continue
            s.move_meshes(name,x)
            if not i:
                # The URDF mimic maps a single scalar to both jaws. Replay the
                # second scalar separately for asymmetric contacts in MuJoCo.
                cfg=dict(setting,gripper_opening=float(1-row[18]/np.deg2rad(25)))
                mat=instrument_geometry(cfg,geom['link6'])['chain'][JAWS[1]]
                for group in (s.managers,s.body):
                    group[name].set_transform('instrument_'+JAWS[1],mat)
            hit,pairs=s.managers[name].in_collision_other(B,return_names=True)
            if hit:raise ValueError((j,name,pairs))
            fixture=min(fixture,s.managers[name].min_distance_other(B))
        err=s.collision(ARMS)
        if err:raise ValueError((j,err,s.collision_pairs))
        gap=min(gap,s.managers['left'].min_distance_other(s.managers['right']))
    ratios=[float(chain.ratios(x,np.asarray(t)).min()) for chain,x,t in zip((l,r),(states[:,:6],states[:,11:17]),tips)]
    outcome=dict(samples=len(states),arm_gap_mm=gap*1000,fixture_gap_mm=fixture*1000,
                 min_limit_deg=np.rad2deg(margin),max_rcm_mm=axis*1000,min_rod_mm=rod*1000,
                 speed_fraction=ratio,wrist_peak_rad_s=speed[:,6:11].max(),ratios=ratios,
                 ports_m=ps.tolist(),passed=bool(min(ratios)>=.01 and gap>=.002 and fixture>0))
    print(out.name,outcome,flush=True)
    (out/'audit.json').write_text(json.dumps(outcome,indent=2,allow_nan=False))
    return outcome

def execute(out,args):
    """Never overwrite a run or mutate a saved plan."""
    out=out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    rig(args[0])
    old=Path.cwd()
    try:
        os.chdir(out)
        result,frames,Q,H=trial(*args)
    finally:
        os.chdir(old)
    result['args']=args
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    (out/'frames.json').write_text(json.dumps(frames,allow_nan=False))
    np.savez(out/'path.npz',Q=Q,H=H)
    print('Contact checks:', result['checks'], 'landing error mm',result['final_offset_mm'])
    geometry=audit(out)
    return result['passed'] and geometry['passed']

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=["C7","R7"])
    parser.add_argument("out",type=Path)
    parser.add_argument("--z",type=float,default=3,help="Wrist height at start of release, mm")
    parser.add_argument("--raise-on-open",action="store_true",help="Return to zero height during release")
    parser.add_argument("--lower-steps",type=int,default=44,help="5 ms intervals")
    parser.add_argument("--rail",type=float,default=5.5,help="Half rail spacing, mm")
    parser.add_argument("--dt",type=float,choices=[.0001,.00005],default=.0001)
    parser.add_argument("--angle",type=float,default=.418)
    parser.add_argument("--mu",type=float,default=.65)
    parser.add_argument("--young",type=float,default=40000)
    parser.add_argument("--grid",type=int,choices=[7,9],default=7)
    a=parser.parse_args()
    passed=execute(a.out,[a.arm,0,-32,a.z,a.dt,a.angle,a.mu,a.rail,a.young,
                          int(a.raise_on_open),60,0,a.grid,a.lower_steps])
    sys.exit(0 if passed else 1)


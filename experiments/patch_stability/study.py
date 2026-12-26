"""Step-size and release study. V15 plan and trial adapted for controlled branches."""
from pathlib import Path
import sys, os, json, copy, argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"rcm_patch"))
from experiment import (mj, JAWS, motion_steps, rig, boards, solve, project, inv, build, audit)

# Values are start height (mm), 5-ms lower ticks, rise during opening (mm),
# 5-ms opening ticks. All other plan settings, including the target, stay fixed.
CASES = {
    "base": (3,44,0,17), "short": (3,36,0,17),
    "low": (-2,44,0,17), "flat": (-2,36,0,17),
    "old": (-2,36,2,17), "up": (3,44,2,17),
    "quick": (-2,36,2,9), "slow": (-2,36,2,25)
}


def plan(arm,dx=0,dy=-32,z=3,angle=.418,style=0,count=60,depth=0,down=44,rise=0,opening=17,base=(-740,-45,-390,180),*,adjust=None):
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
        ("release",[dx,dy,z+rise],.005,opening),
        ("withdraw",[dx-22,dy,z+rise],.005,36)]:
        path.extend(np.array([depth,0,0])+prev+ramp(n)[:,None]*(np.array(pos)-prev))
        ctrl.extend(c0+ramp(n)*(c-c0));phases.extend([name]*n)
        prev=np.array(pos);c0=c
    x=go(q[:11],[[0,0,0]])[0]
    offsets=[[-24+depth,0,0]]+path
    if adjust is not None:
        offsets=adjust(np.asarray(offsets,dtype=float),['approach']+phases)
    p=go(x[:11],offsets)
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


def trial(arm,case,dt,mu,angle,cache,*,trajectory=None,edge=12.,branch='lower',
          release_plan=None,observe=None,history_ms=20,flex_n=7,lower_plan=None,
          lower_wait_ms=0, observation_age_ms=0, on_tick=None):
    z,down,rise,opening=CASES[case]
    if trajectory is None:
        trajectory=plan(arm,z=z,angle=angle,down=down,rise=rise,opening=opening)
    Q,poses,names,c,H=trajectory
    cut=names.index(branch)
    if release_plan is not None and branch != 'release':
        raise ValueError('Feedback must start at the release checkpoint')
    if lower_plan is not None and branch != 'lower':
        raise ValueError('Lowering feedback must start at the lower checkpoint')
    update_plan = lower_plan if lower_plan is not None else release_plan
    if lower_wait_ms or observation_age_ms:
        if (lower_plan is None or lower_wait_ms < 0 or lower_wait_ms % 5
                or lower_wait_ms >= names.count('lower')*5
                or observation_age_ms < 0 or observation_age_ms + history_ms > cut*5+lower_wait_ms):
            raise ValueError('Invalid delayed lowering observation')
    # The shared checkpoint stays at the phase boundary. Any later callback
    # must preserve every extra joint/control tick already executed.
    decision_tick = cut + lower_wait_ms//5
    if not 0<history_ms<=cut*5 or flex_n<3:
        raise ValueError('Invalid history or mesh size')
    key=(arm,dt,mu,angle,edge,flex_n,tuple(names[:cut]),poses[:cut+1].tobytes(),c[:cut+1].tobytes())
    if key in cache:
        m,checkpoint,hist,summary,records,strain,rest=cache[key]
        d=copy.copy(checkpoint)
        rows,phases,frames=hist.copy(),summary.copy(),records.copy()
        start_tick=cut
    else:
        m=build(dt,mu=mu,rail=5.5,edge=edge,n=flex_n)
        d=mj.MjData(m)
        d.qpos[[m.jnt_qposadr[m.joint(name).id] for name in JAWS]]=.005
        mj.mj_forward(m,d)
        rows,phases,frames,strain,start_tick=[],{},[],0.,0
    jaws=[m.body(j).id for j in JAWS]
    addresses=[m.jnt_qposadr[m.joint(name).id] for name in JAWS]
    t=len(rows)
    last,ctrl=poses[start_tick],c[start_tick]
    force=np.zeros(6)
    initial=m.flex_edge
    lengths=lambda xyz: np.linalg.norm(xyz[initial[:,0]]-xyz[initial[:,1]],axis=1)
    if not start_tick:
        rest=lengths(d.flexvert_xpos)
    for j in range(start_tick+1,len(names)+1):
        phase=names[j-1]
        if j==cut+1 and not start_tick:
            cache[key]=(m,copy.copy(d),rows.copy(),phases.copy(),frames.copy(),strain,rest)
        if j==decision_tick+1 and update_plan is not None:
            # Supply only measured history. Reject any change to the executed prefix.
            end=len(rows)-round(observation_age_ms*.001/dt)
            new_q,new_poses,new_names,new_c,new_h=update_plan(np.asarray(rows[end-round(history_ms*.001/dt):end]))
            if (new_names!=names or not np.array_equal(H,new_h) or
                    any(not np.array_equal(old[:j],new[:j])
                        for old,new in ((Q,new_q),(poses,new_poses),(c,new_c)))):
                raise ValueError('Feedback changed executed motion or phase timing')
            Q,poses,c=new_q,new_poses,new_c
        if j==1 or phase!=names[j-2]:start=len(rows)
        target=poses[j]
        for _ in motion_steps(m,d,last,target,ctrl,c[j],.005):
            t+=1
            if abs(d.time-t*dt)>1e-8 or not np.isfinite(d.qpos).all() or any(a.number for a in d.warning):
                raise RuntimeError(f"solver warning or time discontinuity at {phase} / {t}")
            ids=d.contact.geom
            normals=np.zeros(2)
            surfaces=set()
            weighted_speed=0.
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
                    # The fixture uses elliptic cones. Constraint rows after
                    # the normal component are the two tangential velocities.
                    contact=d.contact[k]
                    adr=contact.efc_address
                    if adr<0 or contact.dim<3 or m.opt.cone!=mj.mjtCone.mjCONE_ELLIPTIC:
                        raise ValueError('Expected an active frictional elliptic contact')
                    weighted_speed+=force[0]*np.linalg.norm(d.efc_vel[adr+1:adr+3])
                elif body==0:
                    surfaces.add(m.geom(geom).name)
            xyz=d.flexvert_xpos*1000.
            strain=max(strain,abs(lengths(d.flexvert_xpos)/rest-1.).max())
            q=np.rad2deg(d.qpos[addresses])
            row=[int(np.count_nonzero(normals)),int((ids>=0).all(axis=1).sum()),
                 xyz[:,2].min(),*xyz.mean(0),-d.contact.dist.min(initial=0.)*1000,
                 int("plate" in surfaces),int(bool(surfaces)),q.min(),q.max(),*normals]
            row.append(1000*weighted_speed/max(normals.sum(),1e-12))
            rows.append(row)
            if t%round(.005/dt)==0:
                transforms=np.column_stack((d.xmat[jaws],d.xpos[jaws]*1000))
                frames.append(dict(t=round(t*dt*1000,5),phase=phase,jaw=d.qpos[addresses].tolist(),xyz=xyz.round(5).tolist(),
                                   transforms=transforms.round(8).tolist(),row=row))
        if on_tick is not None:
            # Only expose the completed 5 ms block, never the mutable solver state.
            on_tick(j,phase,np.asarray(rows[-round(.005/dt):]))
        last=target
        ctrl=c[j]
        if j<len(names) and phase==names[j]:continue
        a=np.asarray(rows[start:])
        phases[phase]=dict(dual=(a[:,0]==2).mean(),minimum_jaws=a[:,0].min(),
                           last_jaws=a[-1,0],min_z_end_mm=a[-1,2],
                           center_mm=a[-1,3:6].tolist(),surface_end=bool(a[-1,8]),
                           peak_overlap_mm=a[:,6].max(),support_fraction=a[:,8].mean())
    a=np.asarray(rows)
    if observe is not None:
        observe(a)
    lift=phases["lift"]["center_mm"][2]-phases["hold"]["center_mm"][2]
    travel=phases["lift"]["center_mm"][1]-phases["transfer"]["center_mm"][1]
    # A release preview stops early in the return phase and is never a full trial.
    end=phases[names[-1]]["center_mm"]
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
    result=dict(passed=names[-1]=="rest" and all(flags.values()),checks={k:bool(v) for k,v in flags.items()},
                dt=dt,angle=angle,mu=mu,steps=t,phase=phases,peak_strain=strain,
                lift_mm=lift,travel_mm=travel,end_mm=end,peak_overlap_mm=a[:,6].max(),
                angle_range_deg=[a[:,9].min(),a[:,10].max()],
                final_offset_mm=np.linalg.norm(np.array(end[:2])-[21,-32]))
    result.update(case=case,params=CASES[case],arm=arm,args=[arm,0,-32,z,dt,angle,mu,5.5],
                  resumed=bool(start_tick))
    for phase in ['lift','transfer','lower','release']:
        indices=np.flatnonzero([f['phase']==phase for f in frames])
        window=a[indices[0]*round(.005/dt):(indices[-1]+1)*round(.005/dt)]
        loss=np.flatnonzero(window[:,0]<2)
        phases[phase]['first_loss_ms']=float((loss[0]+1)*dt*1000) if loss.size else None
        phases[phase]['last_force_N']=window[-1,11:13].tolist()
        phases[phase]['tangent_travel_mm']=dt*window[:,13].sum()
    start=next(k for k,f in enumerate(frames) if f['phase']=='withdraw')*round(.005/dt)
    result['post_open_contact_ms']=float(1000*dt*np.count_nonzero(a[start:,0]))
    return result,frames,Q,H



def batch(root,arm,us,mu,angle,cases):
    root=root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    rig(arm)
    cache={}
    for case in cases:
        out=root/f'{arm}_{us}_{mu:.2f}_{angle:.3f}_{case}'
        out.mkdir(exist_ok=False)
        cwd=Path.cwd()
        try:
            os.chdir(out)
            result,frames,Q,H=trial(arm,case,us/1e6,mu,angle,cache)
        finally:
            os.chdir(cwd)
        np.savez(out/'path.npz',Q=Q,H=H)
        for name,obj in [('frames',frames),('result',result)]:
            (out/(name+'.json')).write_text(json.dumps(obj,indent=2 if name=='result' else None,allow_nan=False))
        print(out.name,result['passed'],result['final_offset_mm'],result['phase']['lower']['dual'],result['resumed'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("arm",choices=["C7","R7"])
    parser.add_argument("us",type=int,choices=[25,50,100])
    parser.add_argument("mu",type=float)
    parser.add_argument("angle",type=float)
    parser.add_argument("cases",nargs="+",choices=CASES)
    args=parser.parse_args()
    batch(**vars(args))


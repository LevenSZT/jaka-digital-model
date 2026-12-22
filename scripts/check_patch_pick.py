"""Local CAD gripper bench. Unpinned elastic patch across two rails."""
import argparse, json, os, sys, zipfile
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from pathlib import Path
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.dual_lab import PACK, library
from scripts.check_left_ring_physics import motion_steps, JAWS

def build(dt=.0001,edge=12.,mu=.65,n=7):
    library()
    with zipfile.ZipFile(PACK) as z:
        root=ET.fromstring(z.read("rings.xml"))
    root.find("option").attrib.update(timestep=str(dt),cone="elliptic",impratio="10")
    w=root.find("worldbody")
    for node in list(w):
        if node.get("name")!="wrist": w.remove(node)
    for element in w.iter("geom"):
        element.set("condim","3")
        element.set("solref",".0005 1")
        element.set("solimp",".95 .99 .0005")
    common=dict(type="box",solref=".0005 1",solimp=".95 .99 .0005")
    for side in (1,-1):
        ET.SubElement(w,"geom",name="rail"+str(side),pos=f".022 {side*.0075} -.0094",size=".012 .001 .009",**common)
    ET.SubElement(w,"geom",name="plate",pos=".020 .0 -.0214",size=".080 .070 .003",**common)
    patch=ET.SubElement(w,"flexcomp",name="patch",type="grid",dim="2",
        count=f"{n} {n} 1",spacing=".003 .003 .003",radius=".0004",
        mass=str(.0004*((n-1)/10)**2),pos=f"{(edge+1.5*(n-1))*.001} 0 0.00002")
    ET.SubElement(patch,"contact",selfcollide="auto",solref=".0005 1",solimp=".95 .99 .0005",friction=f"{mu} .005 .0001")
    ET.SubElement(patch,"edge",damping=".001")
    ET.SubElement(patch,"elasticity",young="40000",poisson=".3",damping=".00025",thickness=".0005",elastic2d="both")
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    if m.neq or m.nu != 2 or m.nflex != 1 or m.nflexvert != n*n:
        raise ValueError("Unexpected coupling or geometry")
    return m

def smooth(m,d,a,b,c0,c1,duration):
    n=round(duration/.005)
    prev=a; ctrl=c0
    for u in np.linspace(0,1,n+1)[1:]:
        f=u*u*(3-2*u)
        target=a+f*(b-a)
        c=c0+f*(c1-c0)
        yield from motion_steps(m,d,prev,target,ctrl,c,.005)
        prev,ctrl=target,c


def trial(dt=.0001, angle=.418, mu=.65):
    """Operate the wrist only. The flex coordinates are never assigned."""
    m=build(dt,mu=mu)

    d=mj.MjData(m)
    y=m.joint("jaw_c3").axis.copy()
    x=np.array([0.,1.,0.]);x-=y*(x@y);x/=np.linalg.norm(x)
    R=Rotation.from_rotvec([0,-.053,0]).as_matrix()@np.array([x,y,np.cross(x,y)])
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=np.array([0,0,0.])-R@m.body("jaw_c3").pos
    jaws=[m.body(j).id for j in JAWS]
    addresses=[m.jnt_qposadr[m.joint(name).id] for name in JAWS]
    d.qpos[addresses]=.29
    commands=[("settle",0,0,.29,.005),("close",0,0,angle,.02),("hold",0,0,angle,.03),("lift",0,28,angle,.22),("transfer",0,28,angle,.30),("lower",0,3,angle,.22),("release",0,3,.005,.085),("withdraw",-16,3,.005,.12),("rest",-16,3,.005,.18)]

    rows=[]
    phases={}
    frames=[]
    t=0
    last=T.copy()
    ctrl=.29
    force=np.zeros(6)
    initial=m.flex_edge
    mj.mj_forward(m,d)
    lengths=lambda xyz: np.linalg.norm(xyz[initial[:,0]]-xyz[initial[:,1]],axis=1)
    rest=lengths(d.flexvert_xpos)
    strain=0.
    for phase,dx,dz,c,duration in commands:
        target=T.copy()
        lateral=0 if phase in ("settle","hold","close","lift") else -.032
        target[:3,3]+=[dx*.001,lateral,dz*.001]
        start=len(rows)
        for _ in smooth(m,d,last,target,ctrl,c,duration):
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
                frames.append(dict(t=round(t*dt*1000,5),phase=phase,xyz=xyz.round(5).tolist(),
                                   transforms=transforms.round(8).tolist(),row=row))
        last=target
        ctrl=c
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
    return result,frames,m


def run(name,out):
    args={"nominal":{}, "half_step":{"dt":.00005}, "no_close":{"angle":.29},
          "light_close":{"angle":.4}, "friction":{"mu":.85}}[name]
    result,frames,_=trial(**args)
    for suffix,obj in (("",result),("_frames",frames)):
        (out/(name+suffix+".json")).write_text(json.dumps(obj,indent=None if suffix else 2,
            allow_nan=False,separators=(",",":")),encoding="utf8")
    print(name,result["passed"],result["checks"],result["lift_mm"],result["travel_mm"],
          result["end_mm"],result["angle_range_deg"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--case",choices=["nominal","half_step","no_close","light_close","friction"],
                        default="nominal")
    opts=parser.parse_args()
    dest=opts.out.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    os.chdir(dest)
    run(opts.case,dest)


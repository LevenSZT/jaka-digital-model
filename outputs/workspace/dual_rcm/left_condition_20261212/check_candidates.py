"""Compare the reconfigured approach and the connecting path from the original start."""
from concurrent.futures import ProcessPoolExecutor
from probe import load, HERE, read, write, np, measures
from screen import target
from scipy.spatial.transform import Rotation, Slerp


def evaluate(job):
    offset,mode=job
    s,original,slerp=load()
    candidate=read(HERE/f"probe_{offset}.json")
    points=np.array(candidate["points"])
    axis=np.array(candidate["summary"]["axis"])
    if mode=="approach":
        p0=target(s,axis,0.,offset)
        p1=s.goal
    else:
        p0=s.home
        p1=target(s,axis,0.,offset)
        slerp=Slerp([0.,1.],Rotation.from_matrix([s.axes,s.axes]))
        points=np.linspace(original[0],points[0],26)
        if mode=="corrected":
            for i in range(1,len(points)-1):
                p=p0+(p1-p0)*i/(len(points)-1)
                points[i]=s.task.solve(points[i],p,s.axes,1.)
    rows=[]
    for i,(a,b) in enumerate(zip(points,points[1:])):
        n=max(2,int(np.ceil(np.degrees(abs(b-a)).max()/.25)))
        for j in range(0 if i==0 else 1,n+1):
            t=(i+j/n)/(len(points)-1)
            q=a+(b-a)*j/n
            pos=p0+(p1-p0)*t
            dx,dr,rcm,r=measures(s,q,pos,slerp(t).as_matrix())
            _,_,failures=s.task.check(q,1.,s.task.ring,False)
            failure,_=s.study.kinematics("left",q[:6],s.ports[0])
            if failure:
                failures.append(failure)
            if np.linalg.norm(dx)>.0015 or np.degrees(np.linalg.norm(dr))>3:
                failures.append("grip_pose")
            rows.append(dict(t=t,rcond=r,grip_mm=1000*np.linalg.norm(dx),angle_deg=np.degrees(np.linalg.norm(dr)),
                             rcm_mm=1000*np.linalg.norm(rcm),failures=failures))
    summary=dict(offset=offset,mode=mode,samples=len(rows),min_rcond=min(r["rcond"] for r in rows),
                 peak_step_deg=np.degrees(abs(np.diff(points,axis=0))).max(),
                 failures=sorted({f for r in rows for f in r["failures"]}),
                 **{f"max_{k}":max(r[k] for r in rows) for k in ("rcm_mm","grip_mm","angle_deg")})
    write(HERE/f"{mode}_{offset}.json",dict(summary=summary,records=rows,points=points.tolist()))
    print(summary,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(evaluate,[(d,m) for d in (40,50) for m in ("approach","linear","corrected")]))

"""Retain grasp and transfer poses. Solve backwards from a shared approach waypoint."""
from concurrent.futures import ProcessPoolExecutor
from probe import HERE, load, measures, write, np

OFFSETS=(0,10,20,30,40,50)


def target(s,axis,t,offset):
    u=min(1.,t)
    return s.home+(s.goal-s.home)*t+axis*offset/1000*(1-u)


def candidate(offset):
    s,path,slerp=load()
    n=len(path)-1
    axis=s.task.pose(path[0],1.)[2]["shaft_direction"]
    # Maintain the original approach orientation schedule, ending exactly at
    # pregrasp. The full segment is replanned so no intermediate offset remains.
    points=path.copy()
    records=[]
    for i in reversed(range(n)):
        pos=target(s,axis,i/n,offset)
        axes=slerp(i/n).as_matrix()
        q=s.task.solve(points[i+1],pos,axes,1.)
        points[i]=q
        dx,dr,rcm,r=measures(s,q,pos,axes)
        records.append(dict(i=i,rcond=r,grip_mm=1000*np.linalg.norm(dx),rcm_mm=1000*np.linalg.norm(rcm),
                            angle_deg=np.degrees(np.linalg.norm(dr))))
    peak_step=np.degrees(abs(np.diff(points,axis=0))).max()
    start=s.task.pose(points[0],1.)[0]
    stats=dict(offset=offset,axis=axis.tolist(),start=start.tolist(),
               min_rcond=min(r["rcond"] for r in records),peak_step_deg=peak_step,
               max_grip_mm=max(r["grip_mm"] for r in records),max_angle_deg=max(r["angle_deg"] for r in records),
               max_rcm_mm=max(r["rcm_mm"] for r in records),
               start_joint_delta_deg=np.degrees(abs(path[0]-points[0])).max())
    write(HERE/f"probe_{offset}.json",dict(summary=stats,points=points.tolist(),records=records))
    print(offset,stats,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(candidate,OFFSETS))

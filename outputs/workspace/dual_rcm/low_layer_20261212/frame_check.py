"""Sample the archived joint interpolation at the project's 12 Hz display cadence."""
from audit_paths import OUT, SPEC, read, write, segments, PortStudy, angle_deg
import numpy as np
from scripts.record_whole_robot import FPS


def frames(study, plan, scale=1.):
    row,=plan["results"]
    times=[0.]
    points=[]
    stages=[]
    for stage,i,a,b,op0,op1,count in segments(row):
        if not points:
            points.append(np.r_[a,op0])
        if "opening_samples" in stage:
            duration=.5/count
        else:
            duration=stage["waypoint_seconds"]*(scale if stage["stage"]=="approach" else 1.)
        times.append(times[-1]+duration)
        points.append(np.r_[b,op1])
        stages.append(stage["stage"])
        if "opening_samples" in stage and i==count:
            times.append(times[-1]+.2)
            points.append(points[-1])
            stages.append(stage["stage"])
    t=np.r_[np.arange(0,times[-1]-1e-9,1/FPS),times[-1]]
    samples=np.array([np.interp(t,times,v) for v in np.array(points).T]).T
    previous={}
    records=[]
    for stamp,q in zip(t,samples):
        label=stages[min(np.searchsorted(times,stamp,side="right")-1,len(stages)-1)]
        study.config["arms"]["left"]["instrument"].update(q=q[6:11].tolist(),gripper_opening=float(q[-1]))
        for arm,angles in (("left",q[:6]),("right",q[11:17])):
            g=study.geometry(arm,angles)
            old_q,old=previous.get(arm,(angles,g))
            joint=float(np.max(np.rad2deg(abs(angles-old_q))))
            tcp=float(1000*np.linalg.norm(g["tip"]-old["tip"]))
            rotation=angle_deg(old["link6"][:3,:3],g["link6"][:3,:3])
            records.append(dict(time_s=stamp,arm=arm,stage=label,joint_deg=joint,tcp_mm=tcp,
                                rotation_deg=rotation,jump=joint>5 or tcp>10 or rotation>10))
            previous[arm]=angles,g
    return dict(approach_seconds=times[len(row["stages"][0]["path_waypoints_rad"])-1],
                duration_s=times[-1],jumps=[r for r in records if r["jump"]],
                maxima={arm:{k:max(r[k] for r in records if r["arm"]==arm)
                             for k in ("joint_deg","tcp_mm","rotation_deg")} for arm in previous})


if __name__=="__main__":
    study=PortStudy()
    rows=[]
    for suffix in ("4","7"):
        pair="refined_left_right_"+suffix
        for name in SPEC["targets_mm"]:
            plan=read(OUT/pair/name/"plan.json")
            result=frames(study,plan)
            if name=="T01":
                print(pair,result,flush=True)
            rows.append(dict(pair=pair,name=name,**result))
    write(OUT/"frame_check.json",rows)

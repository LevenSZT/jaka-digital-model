"""Dense checks on the saved joint paths, including the pose and RCM Jacobians."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from diagnose import OUT, SPEC, read, write, angle_deg, replay, PortStudy
import numpy as np
from scripts.check_moving_right_ring import insertion
from scripts.check_left_ring_task import make_fixture, RING_RADIUS, RING_TUBE, JAW_NAMES
from scripts.compare_dual_rcm import ARMS
from pico_teleop.sim.transforms import pose_matrix
from pico_teleop.sim.instrument import instrument_model
from pico_teleop.sim.urdf_model import compute_urdf_chain
import trimesh


def singular_values(study, arm, q, g, port):
    model = study.models[arm]
    base = pose_matrix(**study.config["arms"][arm]["base_pose_in_world"])
    chain = compute_urdf_chain(model,q)
    joints = model.actuated_joints
    frames = [base@chain[j.child] for j in joints]
    axes = np.array([frame[:3,:3]@j.axis/np.linalg.norm(j.axis) for frame,j in zip(frames,joints)])
    pivots = np.array([frame[:3,3] for frame in frames])
    pose = np.column_stack((np.cross(axes,g["arm_end"]-pivots),.4*axes))
    u = g["shaft_direction"]
    plane = np.linalg.svd(u.reshape(1,3))[2][1:]
    # Project the differential of the shaft residual into its transverse plane.
    foot = g["shaft_point"]+u*((port-g["shaft_point"])@u)
    task = np.column_stack((np.cross(axes,g["tip"]-pivots),-np.cross(axes,foot-pivots)@plane.T))
    ratios=[]
    for matrix in (pose,task):
        values=np.linalg.svd(matrix,compute_uv=False)
        ratios.append(float(values[-1]/values[0]))
    return ratios


def segments(row):
    last=np.r_[row["start_q_rad"],row["right_park_q_rad"]]
    for stage in row["stages"]:
        right=np.array(stage["right_path_rad"])
        if "opening_samples" in stage:
            left=np.repeat([stage["q_rad"]],len(right),axis=0)
            openings=[x["opening"] for x in stage["opening_samples"]]
        else:
            left=np.array(stage["path_waypoints_rad"])
            openings=[stage["opening"]]*len(left)
        points=np.column_stack((left,right))
        if np.max(abs(points[0]-last))>1e-10:
            raise ValueError("Joint discontinuity at "+stage["stage"])
        last=points[-1]
        for i in range(1,len(points)):
            yield stage,i,points[i-1],points[i],openings[i-1],openings[i],len(points)-1


def audit(pair,name,common=False):
    folder=OUT/pair/name
    plan=read(folder/"plan.json")
    row,=plan["results"]
    study=PortStudy()
    ports=np.array([row["rcm_m"],row["right_rcm_m"]])
    study.set_ports(ports)
    settings=study.config["arms"]["left"]["instrument"]
    wrist=instrument_model(settings["urdf"]).joint_limits
    home=study.geometry("right",row["right_park_q_rad"])
    target=np.array(plan["right_target_m"])
    ring=np.array(plan["ring_center_m"])
    peg=np.r_[plan["peg_base_m"][:2],ring[2]]
    fixture,_=make_fixture(ring,peg,np.array(study.config["rcm"]["left"]["position"])-ring)
    obj=trimesh.collision.CollisionManager()
    obj.add_object("ring",trimesh.creation.torus(RING_RADIUS,RING_TUBE))
    speed=[]
    for arm in ARMS:
        cfg=study.config["arms"][arm].get("joint_limits") or study.config["arm_common"]["joint_limits"]
        speed.extend(np.minimum(study.models[arm].joint_limits["velocity"],cfg["velocity"]))
    trace=[]
    for stage,i,a,b,op0,op1,count in segments(row):
        label=stage["stage"]
        prefix=label in ("approach","grasp_pose","geometric_grasp")
        if common!=prefix:
            if "ring_end_m" in stage:
                ring=np.array(stage["ring_end_m"])
            continue
        delta=b-a
        joint_delta=np.r_[delta[:6],delta[11:]]
        peak_deg=float(np.rad2deg(abs(joint_delta).max()))
        speed_ratio=float(np.max(abs(joint_delta)/speed)/stage["waypoint_seconds"]) if "waypoint_seconds" in stage else 0.
        steps=max(1,int(np.ceil(np.rad2deg(np.max(abs(delta)))/.25)))
        for step in range(0 if i==1 else 1,steps+1):
            alpha=step/steps
            t=(i-1+alpha)/count
            q=a+alpha*delta
            settings.update(q=q[6:11].tolist(),gripper_opening=op0+alpha*(op1-op0))
            if "ring_start_m" in stage:
                ring=(1-t)*np.asarray(stage["ring_start_m"])+t*np.asarray(stage["ring_end_m"])
            transform=np.eye(4)
            transform[:3,3]=ring
            obj.set_transform("ring",transform)
            failures=[]
            item=dict(stage=label,waypoint=i,fraction=t,arm_step_deg=peak_deg,arm_speed_ratio=speed_ratio,
                      wrist_step_deg=float(np.rad2deg(np.max(abs(delta[6:11])))))
            if np.any(q[6:11]<wrist["lower"][:5]) or np.any(q[6:11]>wrist["upper"][:5]):
                failures.append("wrist_limit")
            for arm,angles,port in zip(ARMS,(q[:6],q[11:]),ports):
                desired=None
                if arm=="right":
                    desired=home["tip"]+insertion(label,t)*(target-home["tip"])
                failure,stats=study.kinematics(arm,angles,port,desired)
                if failure:
                    failures.append(arm+":"+failure)
                study.move_meshes(arm,angles)
                g=study.geometry(arm,angles)
                pose,task=singular_values(study,arm,angles,g,port)
                if step==0:
                    np.testing.assert_allclose(task,study.task_condition(arm,angles,port),atol=1e-7)
                item[arm+"_pose"]=pose
                item[arm+"_task"]=task
                item[arm+"_rcm_mm"]=1000*stats["rcm_m"]
                if arm=="right":
                    item["angle_deg"]=angle_deg(home["link6"][:3,:3],g["link6"][:3,:3])
                    item["tip_error_mm"]=1000*stats["tip_m"]
            failure=study.collision(ARMS)
            if failure:
                failures.append(failure)
            left,right=(study.managers[arm] for arm in ARMS)
            item["gap_mm"]=1000*left.min_distance_other(right)
            if item["gap_mm"]<2 or item["angle_deg"]>3:
                failures.append("gap_or_angle")
            if left.in_collision_other(fixture) or right.in_collision_other(fixture) or right.in_collision_other(obj):
                failures.append("fixture_or_right_ring")
            _,pairs=left.in_collision_other(obj,return_names=True)
            if any(link not in JAW_NAMES or label in ("approach","grasp_pose","retreat") for link,_ in pairs):
                failures.append("left_ring")
            if peak_deg>5 or speed_ratio>1 or min(item[arm+key] for arm in ARMS for key in ("_pose","_task"))<1e-8:
                failures.append("step_speed_or_rank")
            item["failures"]=failures
            trace.append(item)
    if common:
        write(OUT/pair/"prefix.json",trace)
        return
    write(folder/"trace.json",trace)
    trace=read(OUT/pair/"prefix.json")+trace
    failed=[s for s in trace if s["failures"]]
    trials=[] if failed else [replay(folder/"baseline.json",yaw,target) for yaw in (None,0)]
    record=dict(pair=pair,name=name,samples=len(trace),failed=len(failed),first_failure=failed[:1],
                min_gap_mm=min(s["gap_mm"] for s in trace),trials=trials,
                passed=bool(trials and all(t["passed"] for t in trials)))
    for key in ("angle_deg","arm_step_deg","arm_speed_ratio","wrist_step_deg","left_rcm_mm","right_rcm_mm","tip_error_mm"):
        record["peak_"+key]=max(s[key] for s in trace)
    for key in ("left_pose","right_pose","left_task","right_task"):
        worst=min(trace,key=lambda s:s[key])
        record[key]=dict(minimum=worst[key],stage=worst["stage"],waypoint=worst["waypoint"],
                         near_samples=sum(s[key]<.01 for s in trace))
    write(folder/"result.json",record)
    return record


if __name__=="__main__":
    pairs=["refined_left_right_4","refined_left_right_7"]
    names=list(SPEC["targets_mm"])
    with ProcessPoolExecutor(max_workers=6) as pool:
        checks=[]
        for pair in pairs:
            prefix=read(OUT/pair/names[0]/"plan.json")["results"][0]["stages"][:3]
            for name in names:
                plan=read(OUT/pair/name/"plan.json")
                assert prefix==plan["results"][0]["stages"][:3]
            checks.append(pool.submit(audit,pair,names[0],True))
        for check in checks:
            check.result()
        print("Common prefixes checked",flush=True)
        jobs=[pool.submit(audit,pair,name) for name,pair in product(names,pairs)]
        for job in as_completed(jobs):
            result=job.result()
            print(result["pair"],result["name"],result["passed"],result["failed"],flush=True)

"""Local least-squares alternative for the right-hand motion of the tabletop simulation."""
from diagnose import DATA, OUT, SPEC, PortStudy, angle_deg, read, source, write
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.check_moving_right_ring import insertion
from scipy.optimize import least_squares
from pico_teleop.sim.rcm import rcm_residual_vector


def solve_waypoint(study, start, q, goal, port):
    bounds = study.models["right"].joint_limits
    configured = study.config["arms"]["right"].get("joint_limits") or study.config["arm_common"]["joint_limits"]
    lower = np.maximum(bounds["lower"],configured["lower"])
    upper = np.minimum(bounds["upper"],configured["upper"])
    initial = study.geometry("right",start)["link6"][:3,:3]
    def residual(angles):
        g = study.geometry("right",angles)
        error = rcm_residual_vector(g["shaft_point"],g["shaft_direction"],port)
        rotation = Rotation.from_matrix(initial.T@g["link6"][:3,:3]).as_rotvec()
        return np.r_[g["tip"]-goal,error,.009*rotation,.0002*(angles-q)]
    result = least_squares(residual,q,bounds=(lower,upper),max_nfev=96,gtol=1e-11,ftol=1e-9)
    norm = float(np.linalg.norm(result.fun[:6]))
    if norm>.00075:
        raise ValueError(f"Combined tip/RCM residual {norm*1000:.4f} mm")
    return result.x,norm,result.nfev


def plan_right(study,plan,name,port_id):
    row,=plan["results"]
    start = np.array(SPEC["starts"][port_id]["start_q_rad"][1])
    row["right_park_q_rad"]=start.tolist()
    port=np.array(row["right_rcm_m"])
    assert np.array_equal(port,SPEC["starts"][port_id]["ports_m"][1])
    home=study.geometry("right",start)
    target=np.array(SPEC["targets_mm"][name])/1000
    q=start.copy()
    stats=[]
    for stage in row["stages"]:
        points=stage.get("path_waypoints_rad",stage.get("opening_samples"))
        path=[]
        for i in range(len(points)):
            if i and stage["stage"] in ("lift","lower_to_peg"):
                fraction=insertion(stage["stage"],i/(len(points)-1))
                goal=home["tip"]+fraction*(target-home["tip"])
                new,norm,calls=solve_waypoint(study,start,q,goal,port)
                angle=angle_deg(home["link6"][:3,:3],study.geometry("right",new)["link6"][:3,:3])
                stats.append(dict(stage=stage["stage"],waypoint=i,angle_deg=angle,residual_mm=norm*1000,
                                  joint_delta_deg=float(np.max(np.rad2deg(abs(new-q)))),nfev=calls))
                q=new
            path.append(q.tolist())
        stage["right_path_rad"]=path
    plan.update(arc_support_radius_m=.0032,arc_support_inner_angle_deg=55,right_target_m=target.tolist())
    return stats


def plan_pair(port_id):
    study=PortStudy()
    pair=f"refined_left_right_{port_id}"
    for name in SPEC["targets_mm"]:
        folder=OUT/pair/name
        plan=read(source(pair)/"plan.json")
        stats=plan_right(study,plan,name,port_id)
        write(folder/"plan.json",plan)
        baseline=read(source(pair)/"baseline.json")
        baseline["layouts"]={"long_transfer":(folder/"plan.json").relative_to(DATA.parents[2]).as_posix()}
        write(folder/"baseline.json",baseline)
        write(folder/"ik.json",stats)
        print(port_id,name,*[round(max(s[k] for s in stats),4) for k in ("angle_deg","residual_mm","joint_delta_deg")],flush=True)


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(plan_pair,("4","7")))

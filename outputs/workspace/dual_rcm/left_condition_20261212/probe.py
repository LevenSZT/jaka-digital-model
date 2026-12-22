"""Check how much conditioning can be recovered at fixed grip and RCM targets."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"low_layer_20261212"
sys.path.insert(0,str(BASE))
from audit_paths import singular_values, read, write, np
from scripts.check_ring_approach import ApproachStudy
from pico_teleop.sim.rcm import rcm_residual_vector
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

PAIR = "refined_left_right_7"


def load():
    plan=read(BASE/PAIR/"T01/slower/plan.json")
    row,=plan["results"]
    s=ApproachStudy(plan,row)
    path=np.array(row["stages"][0]["path_waypoints_rad"])
    slerp=Slerp([0.,1.],Rotation.from_matrix([s.axes,s.task.rotation]))
    return s,path,slerp


def measures(s,q,position,axes):
    grip,actual,g=s.task.pose(q,1.)
    rcm=rcm_residual_vector(g["shaft_point"],g["shaft_direction"],s.ports[0])
    angle=Rotation.from_matrix(axes.T@actual).as_rotvec()
    ratio=singular_values(s.study,"left",q[:6],g,s.ports[0])[1]
    return grip-position,angle,rcm,ratio


def solve(s,reference,position,axes,seed,goal,previous=None):
    def residual(q):
        pos,rot,rcm,r=measures(s,q,position,axes)
        return np.r_[pos, .055*rot, rcm, 2.*min(0,r-goal), .0005*(q-reference)]
    lo,hi=s.task.lower,s.task.upper
    if previous is not None:
        lo=np.maximum(lo,previous-.08)
        hi=np.minimum(hi,previous+.08)
    return least_squares(residual,np.clip(seed,lo,hi),bounds=(lo,hi),max_nfev=45,gtol=1e-9).x


def probe():
    s,path,slerp=load()
    print(s.home,s.goal,s.task.lower,s.task.upper,flush=True)
    rows=[]
    for k in [0,11,20,30,40,50,60,78]:
        t=k/(len(path)-1)
        p=(1-t)*s.home+t*s.goal
        rot=slerp(t).as_matrix()
        q=path[k]
        initial=measures(s,q,p,rot)[-1]
        new=solve(s,q,p,rot,q,.011)
        dx,dr,rcm,r=measures(s,new,p,rot)
        item=dict(index=k,before=initial,after=r,grip_mm=1000*np.linalg.norm(dx),angle_deg=np.degrees(np.linalg.norm(dr)),
                  rcm_mm=1000*np.linalg.norm(rcm),peak_deg=np.degrees(max(abs(new-q))),q=new.tolist())
        rows.append(item)
        print(k,[round(v,6) for v in list(item.values())[1:-1]],flush=True)
    write(HERE/"probe.json",rows)


if __name__=="__main__":
    probe()

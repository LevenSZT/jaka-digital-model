"""Report placement separately from contact integrity and whole-arm acceptance."""
from experiment import Path,sys,json,np,rig,m
import csv

def measure(path):
    a=json.loads((path/'result.json').read_text())
    frames=json.loads((path/'frames.json').read_text())
    data=np.load(path/'path.npz')
    Q,H=data['Q'],data['H']
    args=a['args'];arm=args[0]
    s,ps,root,l,r=rig(arm)
    x=Q[:-1,:11]+np.diff(Q[:,:11],axis=0)*(1-a['dt']/.005)
    tcp,R,e=l.pose(x)
    p=(tcp-R@l.grip+R@m.body('jaw_c3').pos-H[:3,3])@H[:3,:3]*1000
    pts=np.array([f['xyz'] for f in frames])
    phases=np.array([f['phase'] for f in frames])
    pick=np.where(phases=='hold')[0][-1]
    lower=np.where(phases=='lower')[0][-1]
    delta=pts-p[:,None,:]
    # Track the same material node, not a new nearest node in each frame.
    node=int(np.argmin(np.linalg.norm(delta[pick]-[19,0,0],axis=1)))
    shift=delta[lower]-delta[pick]
    audit=path/'audit.json'
    robot=json.loads(audit.read_text()) if audit.exists() else {}
    return dict(case=path.name,plan=arm,contact_ok=a['passed'],geometry_ok=robot.get('passed',''),
        params=json.dumps(args),first_failure=next((k for k,v in a['checks'].items() if not v),''),
        lift_mm=a['lift_mm'],travel_mm=a['travel_mm'],lower_dual=a['phase']['lower']['dual'],
        node=node,node_shift_mm=np.linalg.norm(shift[node]),center_shift_mm=np.linalg.norm(shift.mean(0)),
        release_to_rest_xy_mm=np.linalg.norm(pts[lower].mean(0)[:2]-pts[-1].mean(0)[:2]),
        end_x_mm=a['end_mm'][0],end_y_mm=a['end_mm'][1],error_mm=a['final_offset_mm'],
        max_strain=a['peak_strain'],max_overlap_mm=a['peak_overlap_mm'],
        arm_gap_mm=robot.get('arm_gap_mm',''),rcm_mm=robot.get('max_rcm_mm',''))

def summary(root):
    rows=[measure(f.parent) for f in sorted(root.glob('*/result.json'))]
    with (root/'runs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
if __name__=='__main__':summary(Path(sys.argv[1]))


"""Compare URDF hinge origins to the actual MuJoCo body poses (mm)."""
from experiment import sys, Path, np, json, rig, JAWS, m

def verify(path):
    info=json.loads((path/'result.json').read_text())
    frames=json.loads((path/'frames.json').read_text())
    s,ports,root,l,r=rig(info['args'][0])
    traj=np.load(path/'path.npz')
    q,h=traj['Q'],traj['H']
    assert len(q)==1+len(frames)
    assert np.allclose(q[[0,-1]],root,rtol=0,atol=1e-10)
    assert np.allclose(np.array([f['t'] for f in frames]),5*np.arange(1,len(q)))
    assert np.allclose(np.array([np.linalg.norm(s.local(p)) for p in ports]),1,atol=1e-5)
    assert abs(len(frames)*.005-info['dt']*info['steps'])<1e-9
    # mj_step reports the current geometry at the start of its last substep.
    frac=1-info['dt']/.005
    x=q[:-1,:11]+frac*np.diff(q[:,:11],axis=0)
    p,R,_=l.pose(x)
    err=[]
    for i,jaw in enumerate(JAWS):
        expected=(p-R@l.grip+R@m.body(jaw).pos-h[:3,3])@h[:3,:3]*1000
        actual=np.array([f['transforms'][i][9:] for f in frames])
        err.append(float(np.linalg.norm(expected-actual,axis=1).max()))
    print(path.name,err)
    if max(err)>.05: raise ValueError("FK discrepancy over 0.05 mm")
    return err

if __name__=='__main__':
    for folder in sys.argv[1:]:
        verify(Path(folder))


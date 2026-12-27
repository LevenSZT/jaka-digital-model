"""A conservative distance certificate for the fixed-right C7 task only."""
import numpy as np
from scripts.compare_dual_rcm import PortStudy, load_scene_mesh


def travel(reference, current, radii):
    # ||(R1-R0)v+t1-t0|| <= ||R1-R0||_F max||v|| + ||t1-t0||
    diff=current-reference
    return float(np.max(np.linalg.norm(diff[:,:3,:3],axis=(1,2))*radii+
                        np.linalg.norm(diff[:,:3,3],axis=1)))


class Gap:
    """Delegate every collision query. Bound only the distance to the parked arm."""
    def __init__(self,manager,right,radii,verify=False):
        self.manager=manager
        self.right=right
        self.names=sorted(radii)
        self.radii=np.array([radii[k] for k in self.names])
        self.transforms={}
        self.ref=None
        self.verify=verify
        self.begin()

    def begin(self):
        self.exact=[]
        self.answers=[]
        self.queries=0

    def __getattr__(self,key):
        return getattr(self.manager,key)

    def set_transform(self,key,matrix):
        self.manager.set_transform(key,matrix)
        self.transforms[key]=matrix.copy()

    def min_distance_other(self,other):
        if other is not self.right or set(self.transforms)!=set(self.names):
            raise ValueError('Unexpected geometry')
        now=np.array([self.transforms[k] for k in self.names])
        if not np.isfinite(now).all():
            raise ValueError('Invalid transforms')
        lower=0. if self.ref is None else self.distance-travel(self.ref,now,self.radii)-1e-7
        exact=None
        if lower<=.002 or self.verify:
            exact=float(self.manager.min_distance_other(other))
            if not np.isfinite(exact) or lower>exact+1e-9:
                raise ValueError('Invalid clearance certificate')
            self.exact.append(exact)
        if lower<=.002:
            self.queries+=1
            self.ref=now
            self.distance=lower=exact
        self.answers.append(lower)
        return lower


class ParkedStudy(PortStudy):
    def park(self,q,verify):
        self.parked=q.copy()
        super().move_meshes('right',q)
        arm=next(a for a in self.state.sim_state()['arms'] if a['name']=='left')
        radii={}
        for part in arm['meshes']:
            link=part['link']
            url=part['collision_mesh'] or part['visual_mesh']
            if url:
                mesh=load_scene_mesh(self.state,url)
                radii[link]=float(np.linalg.norm(mesh.vertices,axis=1).max())
        if set(radii)!=self.parts['left'] or not np.isfinite(list(radii.values())).all():
            raise ValueError('Missing left link')
        self.managers['left']=Gap(self.managers['left'],self.managers['right'],radii,verify)

    def move_meshes(self,name,q):
        if name=='right' and hasattr(self,'parked'):
            if not np.array_equal(q,self.parked):
                raise ValueError('Right arm moved during fixed-right task')
            return
        super().move_meshes(name,q)

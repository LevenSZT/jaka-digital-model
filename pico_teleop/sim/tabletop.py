"""Optional MuJoCo rigid tabletop task; no object attachment/teleport grasp."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .solid_tools import binary_stl, cylinder, extruded_polygon

ROOT = Path(__file__).resolve().parents[2]
if (ROOT / '.sim-deps').is_dir():
    sys.path.insert(0, str(ROOT / '.sim-deps'))
import mujoco


def matrix(position, rotation=np.eye(3)):
    m = np.eye(4); m[:3, :3] = rotation; m[:3, 3] = position
    return m.tolist()


def torus(radius=.015, tube=.002, n=32, k=12):
    a = np.arange(n)*2*np.pi/n; b = np.arange(k)*2*np.pi/k
    p = np.array([[( (radius+tube*np.cos(v))*np.cos(u), (radius+tube*np.cos(v))*np.sin(u), tube*np.sin(v)) for v in b] for u in a])
    faces = []
    for i in range(n):
        for j in range(k):
            ni, nj = (i+1)%n, (j+1)%k
            faces.extend([[p[i,j],p[ni,j],p[ni,nj]], [p[i,j],p[ni,nj],p[i,nj]]])
    return np.array(faces)


class TabletopSimulation:
    dt = 1/500

    def __init__(self, tip, rotation):
        self.initial_tip = np.array(tip)
        self.initial_rotation = np.array(rotation)
        self.top = float(tip[2] - .04)
        self.ring_start = np.array([tip[0]+.015, tip[1], self.top+.0145])
        self.peg = np.array([self.ring_start[0]+.065, self.ring_start[1]+.035, self.top])
        self.xml = self._xml()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.ids = {name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in ['ring','palm']}
        self.goal_tip = np.array(tip)
        self.goal_rotation = rotation
        self.opening = 1.0
        self.assets = self._assets()
        self.reset()

    def _xml(self):
        r = ET.Element('mujoco', model='ring_training')
        ET.SubElement(r,'option',timestep=str(self.dt),gravity='0 0 -9.81',iterations='80',integrator='implicitfast')
        defaults = ET.SubElement(r,'default')
        ET.SubElement(defaults,'geom',friction='1.2 0.01 0.001',condim='4',solref='0.01 1')
        w = ET.SubElement(r,'worldbody')
        def vec(v): return ' '.join(map(str,v))
        ET.SubElement(w,'geom',name='table',type='box',pos=vec([*self.ring_start[:2],self.top-.01]),size='.18 .14 .01')
        ET.SubElement(w,'geom',name='peg',type='cylinder',pos=vec(self.peg+[0,0,.018]),size='.004 .018')
        for i, angle in enumerate([0, 2*np.pi/3, 4*np.pi/3]):
            pos=self.ring_start+np.array([.015*np.cos(angle),.015*np.sin(angle),0]);pos[2]=self.top+.006
            ET.SubElement(w,'geom',name=f'stand_{i}',type='cylinder',pos=vec(pos),size='.0025 .006')
        ET.SubElement(w,'body',name='target',mocap='true',pos=vec(self.initial_tip))
        palm=ET.SubElement(w,'body',name='palm',pos=vec(self.initial_tip))
        ET.SubElement(palm,'freejoint',name='palm_free')
        ET.SubElement(palm,'inertial',pos='0 0 -.02',mass='.05',diaginertia='0.00002 0.00002 0.00002')
        for name, sign in [('jaw_left',-1),('jaw_right',1)]:
            jaw=ET.SubElement(palm,'body',name=name,pos=f'{sign*.0015} 0 -.018')
            ET.SubElement(jaw,'joint',name=name,type='slide',axis=f'{sign} 0 0',range='0 .008',damping='2')
            ET.SubElement(jaw,'geom',name=name,type='box',pos='0 0 .009',size='.001 .003 .009',mass='.005',friction='2 .02 .02',condim='6')
        ring=ET.SubElement(w,'body',name='ring',pos=vec(self.ring_start))
        ET.SubElement(ring,'freejoint',name='ring_free')
        for i in range(32):
            a,b=2*np.pi*i/32,2*np.pi*(i+1)/32
            ET.SubElement(ring,'geom',name=f'ring_{i}',type='capsule',size='.002',fromto=vec([.015*np.cos(a),.015*np.sin(a),0,.015*np.cos(b),.015*np.sin(b),0]),mass=str(.003/32))
        equality=ET.SubElement(r,'equality')
        ET.SubElement(equality,'weld',body1='target',body2='palm',solref='.01 1')
        actuator=ET.SubElement(r,'actuator')
        for name in ['jaw_left','jaw_right']:
            ET.SubElement(actuator,'position',joint=name,kp='150',ctrlrange='0 .008',forcerange='-.4 .4')
        return ET.tostring(r,encoding='unicode')

    def _assets(self):
        def box(x,y,z): return extruded_polygon([(-x,-y),(x,-y),(x,y),(-x,y)],2*z)-[0,0,z]
        return {**{f'stand_{i}': binary_stl(cylinder(.005,.012)-[0,0,.006]) for i in range(3)}, 'table': binary_stl(box(.18,.14,.01)), 'peg': binary_stl(cylinder(.008,.036)-[0,0,.018]),
                'ring': binary_stl(torus()), 'jaw_left': binary_stl(box(.001,.003,.009)),
                'jaw_right': binary_stl(box(.001,.003,.009))}

    def reset(self):
        mujoco.mj_resetData(self.model,self.data)
        quat=Rotation.from_matrix(self.initial_rotation).as_quat()[[3,0,1,2]]
        self.data.qpos[:3]=self.initial_tip; self.data.qpos[3:7]=quat
        self.data.qpos[7:9]=.008
        self.data.mocap_pos[0]=self.initial_tip; self.data.mocap_quat[0]=quat
        self.data.ctrl[:]=.008
        self.goal_tip=self.initial_tip.copy(); self.goal_rotation=self.initial_rotation.copy(); self.opening=1.
        self.ever_lifted=False; self.success=False; self.dropped=False
        self.contacts=set()
        mujoco.mj_forward(self.model,self.data)

    def set_target(self, tip, rotation, opening):
        self.goal_tip=np.array(tip); self.goal_rotation=np.array(rotation); self.opening=float(np.clip(opening,0,1))

    def step(self, steps=1):
        for _ in range(steps):
            delta=self.goal_tip-self.data.mocap_pos[0]
            self.data.mocap_pos[0]+=delta*min(1., .15*self.dt/max(np.linalg.norm(delta),1e-9))
            current=Rotation.from_quat(self.data.mocap_quat[0][[1,2,3,0]])
            dr=(current.inv()*Rotation.from_matrix(self.goal_rotation)).as_rotvec()
            dr*=min(1., 2*self.dt/max(np.linalg.norm(dr),1e-9))
            self.data.mocap_quat[0]=(current*Rotation.from_rotvec(dr)).as_quat()[[3,0,1,2]]
            self.data.ctrl[:]+=np.clip(.008*self.opening-self.data.ctrl[:],-.008*self.dt,.008*self.dt)
            mujoco.mj_step(self.model,self.data)
        self.contacts=set()
        for c in self.data.contact[:self.data.ncon]:
            names=[mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_GEOM,int(i)) or '' for i in [c.geom1,c.geom2]]
            if any(n.startswith('ring_') for n in names):
                self.contacts.update(n for n in names if n.startswith('jaw_'))
        pos=self.data.xpos[self.ids['ring']]
        if len(self.contacts)==2 and pos[2]>self.top+.025:
            self.ever_lifted=True
        self.dropped=bool(pos[2]<self.top-.04)
        normal=self.data.xmat[self.ids['ring']].reshape(3,3)[:,2]
        settled=np.linalg.norm(self.data.qvel[-6:])<.05
        self.success=bool(self.ever_lifted and self.opening>.5 and np.linalg.norm(pos[:2]-self.peg[:2])<.008 and self.top<pos[2]<self.top+.007 and abs(normal[2])>.9 and settled)

    def snapshot(self):
        meshes=[]
        colors={'table':[.35,.38,.42], 'peg':[.5,.6,.65], 'ring':[1,.65,.08], 'jaw_left':[.3,.9,.9], 'jaw_right':[.3,.9,.9]}
        for name in self.assets:
            if name=='ring':
                i=self.ids['ring']; pos=self.data.xpos[i]; rot=self.data.xmat[i].reshape(3,3)
            else:
                i=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,name)
                pos=self.data.geom_xpos[i]; rot=self.data.geom_xmat[i].reshape(3,3)
            meshes.append({'link':name,'visual_mesh':f'/assets/solid_tools/training/{name}.stl','transform':matrix(pos,rot),'color':colors.get(name,[.4,.5,.5])})
        return {'name':'training','meshes':meshes}, {'engine':'MuJoCo 3.3.7','simulation_time':float(self.data.time),
            'ring_position':self.data.xpos[self.ids['ring']].tolist(), 'peg_position':self.peg.tolist(),
            'table_top':self.top, 'jaw_contacts':sorted(self.contacts), 'ever_lifted':self.ever_lifted,
            'success':self.success,'dropped':self.dropped,'proxy_gripper':True,
            'tracking_error_m':float(np.linalg.norm(self.data.xpos[self.ids['palm']]-self.goal_tip))}

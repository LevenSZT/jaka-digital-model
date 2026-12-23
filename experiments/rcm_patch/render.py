"""Generate a network-independent WebGL replay from the audited simulation files."""
from experiment import Path,sys,V,json,np,rig,inv,build,trimesh
from scripts.lab_display import arm_scene
from scripts.export_patch_pick import geometry
from pico_teleop.sim.instrument import instrument_geometry
from pico_teleop.sim.transforms import pose_matrix
from pico_teleop.sim.urdf_model import compute_urdf_chain
import base64,gzip
from scripts.compare_dual_rcm import official_arm_state_to_json, load_scene_mesh

def right_tool():
    s,_,q,_,_=rig('C7')
    links=official_arm_state_to_json('right',s.config,s.models['right'],q[11:])['meshes']
    local=inv(s.geometry('right',q[11:])['link6'])
    parts=[]
    for part in links:
        if part['link'].startswith('tool_'):
            mesh=load_scene_mesh(s.state,part['collision_mesh'] or part['visual_mesh']).copy()
            parts.append(mesh.apply_transform(local@part['transform']))
    return base64.b64encode(trimesh.util.concatenate(parts).export(file_type='stl')).decode()


def bundle(folder, *, diagnostic=False):
    read=lambda key: json.loads((folder/(key+'.json')).read_text())
    result,frames,audit=map(read,['result','frames','audit'])
    if not (audit['passed'] and (diagnostic or result['passed'])):
        raise ValueError('Expected an audited success')
    traj=np.load(folder/'path.npz')
    Q,H=traj['Q'],traj['H']
    s=rig(result['args'][0])[0]
    if len(frames)!=len(Q)-1:raise ValueError('Frame count mismatch')
    for f,q0,q1 in zip(frames,Q,Q[1:]):
        q=q1+(q0-q1)*(result['dt']/.005)
        poses=[]
        for name,angles in (('left',q[:6]),('right',q[11:])):
            base=inv(H)@pose_matrix(**s.config['arms'][name]['base_pose_in_world'])
            links=compute_urdf_chain(s.models[name],angles)
            poses.extend(base@links[f'Link_{i}'] for i in range(7))
        settings=dict(s.config['arms']['left']['instrument'],q=q[6:11])
        chain=instrument_geometry(settings,poses[6])['chain']
        poses.extend(chain[k] for k in ('base_link','link_roll_1','link_yaw_2','link_pitch_3','link_yaw_4','link_pitch_5'))
        for mat in poses:
            f['transforms'].append(np.r_[mat[:3,:3].ravel(),1000*mat[:3,3]].round(7).tolist())
    # Stationary right instrument follows its URDF flange. Points are in mm.
    ports=(np.c_[audit['ports_m'],[1,1]]@inv(H).T)[:,:3]*1000
    return dict(ports=ports.tolist(),result=result,frames=frames,audit=audit)

def render(dest,paths):
    contents=geometry(build(rail=5.5))
    contents['assets']=json.loads(gzip.decompress(arm_scene()))
    contents['assets'].append([[20],right_tool()])
    contents['cases']={k:bundle(p) for k,p in paths.items()}
    js=(V/'viewer.js').read_text(encoding='utf8').replace('/*DATA*/',json.dumps(contents,separators=(',',':'),allow_nan=False))
    html=(V/'viewer.html').read_text(encoding='utf8').replace('/*SCRIPT*/',js)
    dest.write_text(html,encoding='utf8')

if __name__=='__main__':
    root=Path(sys.argv[1])
    render(root/sys.argv[2],dict(C7=root/sys.argv[3],R7=root/sys.argv[4],c20=root/'c20',r20=root/'r20'))


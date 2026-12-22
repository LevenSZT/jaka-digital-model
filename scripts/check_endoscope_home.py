#!/usr/bin/env python3
"""Audit initial endoscope pose. Requires trimesh and python-fcl (analysis only)."""
import sys,io,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,trimesh
from pico_teleop.webxr_server import WebXRState,ROOT
s=WebXRState(sim_config='configs/jaka_multi_arm_official.yaml')
def mesh(item):
 url=item['visual_mesh']
 if not url:return None
 if url in s.solid_tool_assets:m=trimesh.load(io.BytesIO(s.solid_tool_assets[url]),file_type='stl')
 else:
  roots={'/assets/jaka_description/':ROOT/'external/jaka_ros2_zu3/src/jaka_description','/assets/grip_urdf/':ROOT/'grip_urdf'}
  for prefix,root in roots.items():
   if url.startswith(prefix):m=trimesh.load(root/url[len(prefix):]);break
 return m
base=s.sim_state();other=trimesh.collision.CollisionManager()
for arm in base['arms'][:2]:
 for item in arm['meshes']:
  m=mesh(item)
  if m is not None:other.add_object(arm['name']+'/'+item['link'],m,np.array(item['transform']))
arm=s.sim_state()['arms'][2]; mini=trimesh.collision.CollisionManager()
for item in arm['meshes']:
 m=mesh(item)
 if m is not None:mini.add_object(item['link'],m,np.array(item['transform']))
col,names=mini.in_collision_other(other,return_names=True)
dist,pair=mini.min_distance_other(other,return_names=True)
_,internal=mini.in_collision_internal(return_names=True)
expected={frozenset((f'Link_{i}',f'Link_{i+1}')) for i in range(6)}
expected.update(frozenset(p) for p in [('Link_6','tool_adapter'),('tool_adapter','tool_shaft'),('tool_shaft','tool_head'),('tool_head','tool_lens_left'),('tool_head','tool_lens_right')])
unexpected=[list(p) for p in internal if frozenset(p) not in expected]
target=np.mean([a['tip'] for a in base['arms'][:2]],axis=0)
scope=arm['endoscope'];eye=np.array(scope['camera_center']);direction=target-eye
angle=float(np.degrees(np.arccos(np.clip(np.dot(direction/np.linalg.norm(direction),scope['camera_forward']),-1,1))))
report=dict(home_q=s.q_by_arm['assistant'],target_world_m=target.tolist(),camera=scope,
            aim_error_deg=angle,working_distance_m=float(np.linalg.norm(direction)),
            collision_with_other_arms=bool(col),collision_pairs=sorted(list(p) for p in names),
            minimum_mesh_distance_m=float(dist),closest_pair=pair,
            unexpected_self_collisions=unexpected,expected_attachment_contacts=sorted(list(p) for p in internal if frozenset(p) in expected),
            scope='Initial pose triangle meshes only; excludes fixture contacts, tissue, motion paths and future manual moves. FOV 70 degrees is a visualization parameter.')
out=ROOT/'outputs/endoscope_home';out.mkdir(exist_ok=True)
(out/'clearance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
assert not col and not unexpected
assert angle<.01
print(json.dumps(report,ensure_ascii=False,indent=2))

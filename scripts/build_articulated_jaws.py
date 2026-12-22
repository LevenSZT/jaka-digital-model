#!/usr/bin/env python3
"""Build 0..50 degree virtual opening using the original two jaw meshes.

Registration evidence is stored separately; this is kinematic, not a cable solver.
"""
from pathlib import Path
import sys
import json
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.prepare_left_instrument import vertices
from pico_teleop.sim.solid_tools import binary_stl


def main():
    out=ROOT/'outputs/gripper_native'
    registration=json.loads((out/'step_stl_registration.json').read_text())
    good=[r for r in registration if (r['name'],r['component']) in [('无损钳1-22',3),('无损钳2-22',6)]]
    assert len(good)==2 and max(r['rms_mm'] for r in good)<.002
    u,_,vt=np.linalg.svd(sum(np.array(r['rotation']) for r in good))
    rotation=u@vt
    translation=np.mean([r['translation_mm'] for r in good],axis=0)/1000
    pivot=rotation@np.array([0,0,.0108])+translation
    axis=rotation[:,0]
    audit=json.loads((out/'native_audit.json').read_text())
    poses={i['swName']:np.array(i['transform_column_major_interpretation']) for i in audit['assemblies']['装配体2.SLDASM']['instances']}
    source=ROOT/'grip_urdf/urdf/archive/夹爪器械_rigid_original.urdf'
    tree=ET.parse(source);root=tree.getroot()
    root.insert(0,ET.Comment('User-specified virtual symmetric opening: q=0 gives 50 deg included angle; jaw_close=25 deg closes. Original shapes retained. Cable law, stops, jaw inertias uncalibrated.'))
    parent=root.find("link[@name='link_pitch_5']")
    for mesh in parent.findall('.//mesh'):mesh.set('filename','package://夹爪器械/meshes/jaw_support.STL')
    meshes=ROOT/'grip_urdf/meshes'
    components={i:vertices(ROOT/f'outputs/gripper_mechanism/component_{i}.stl')[0].astype(float).reshape(-1,3,3) for i in range(7)}
    (meshes/'jaw_support.STL').write_bytes(binary_stl(np.concatenate([components[i] for i in [0,1,2,4,5]])))
    directions=[]
    for c,name,sign in [(3,'无损钳1-22',1),(6,'无损钳2-22',-1)]:
        # Native jaw +Y is longitudinal; +Z is the assembly shaft direction.
        d=poses[name][:3,1]
        saved_angle=np.arctan2(d[1],d[2])
        delta=saved_angle-sign*np.deg2rad(25)
        opening_rotation=Rotation.from_rotvec(axis*delta).as_matrix()
        points=(components[c]-pivot)@opening_rotation.T
        (meshes/f'jaw_c{c}.STL').write_bytes(binary_stl(points))
        directions.append((opening_rotation@rotation@d).tolist())
        link=ET.SubElement(root,'link',name=f'jaw_c{c}')
        for kind in ['visual','collision']:
            element=ET.SubElement(link,kind)
            ET.SubElement(element,'origin',xyz='0 0 0',rpy='0 0 0')
            geometry=ET.SubElement(element,'geometry')
            ET.SubElement(geometry,'mesh',filename=f'package://夹爪器械/meshes/jaw_c{c}.STL')
            if kind=='visual':
                material=ET.SubElement(element,'material',name=f'jaw_c{c}_metal')
                ET.SubElement(material,'color',rgba='0.8 0.8 0.82 1')
        joint=ET.SubElement(root,'joint',name='jaw_close' if c==3 else 'jaw_close_mimic',type='revolute')
        ET.SubElement(joint,'parent',link='link_pitch_5');ET.SubElement(joint,'child',link=f'jaw_c{c}')
        ET.SubElement(joint,'origin',xyz=' '.join(map(str,pivot)),rpy='0 0 0')
        ET.SubElement(joint,'axis',xyz=' '.join(map(str,axis*sign)))
        ET.SubElement(joint,'limit',lower='0',upper=str(np.deg2rad(25)),effort='0',velocity='0')
        if c==6:ET.SubElement(joint,'mimic',joint='jaw_close',multiplier='1',offset='0')
    ET.indent(tree)
    tree.write(ROOT/'grip_urdf/urdf/夹爪器械.urdf',encoding='utf-8',xml_declaration=True)
    report={'pivot_m':pivot.tolist(),'axis_in_link_pitch_5':axis.tolist(),
            'open_directions_in_link_pitch_5':directions,'max_included_angle_deg':50,
            'source_components':{'jaw_c3':'无损钳1-22','jaw_c6':'无损钳2-22'},
            'registration':good,'triangles_preserved':sum(len(c) for c in components.values()),
            'limitations':['Virtual symmetric angular drive, not measured cable transmission.',
                           'Pull pin remains at saved pose; no claimed linkage dynamics.',
                           'Original total distal inertia retained on support; no calibrated per-jaw inertia.',
                           'Zero included longitudinal angle is nominal closure, not a validated contact stop.']}
    (out/'jaw_urdf_build.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('Built actual jaw meshes, 50 degree opening / nominal closure; pivot (m):',pivot)


if __name__=='__main__':main()

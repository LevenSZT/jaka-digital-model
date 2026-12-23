"""Read-only check of the active instrument model and the bundled arc fixtures."""
from pathlib import Path
import sys
import json
import math
import xml.etree.ElementTree as ET
import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.dual_lab import Lab,library


def assess():
    config=yaml.safe_load((ROOT/'configs/jaka_multi_arm_official.yaml').read_text(encoding='utf8'))
    left=config['arms']['left']['instrument']
    right=config['arms']['right']
    source=ROOT/left['urdf']
    robot=ET.parse(source)
    jaws=[]
    for joint in robot.findall('joint'):
        if joint.get('name') not in ('jaw_close','jaw_close_mimic'):
            continue
        child=joint.find('child').get('link')
        mesh=robot.find(f"link[@name='{child}']/collision/geometry/mesh")
        path=source.parents[1]/'meshes'/Path(mesh.get('filename')).name
        limits=joint.find('limit')
        if joint.get('type')!='revolute' or not path.is_file():
            raise ValueError('Missing CAD jaw geometry or hinge')
        jaws.append(dict(name=child,joint=joint.get('name'),collision=path.relative_to(ROOT).as_posix(),
                         limits_deg=[math.degrees(float(limits.get(k))) for k in ('lower','upper')],
                         mimic=joint.find('mimic') is not None))
    if len(jaws)!=2:
        raise ValueError('Expected two distinct CAD jaws')
    fixtures={}
    for key,plan in library()['plans'].items():
        if plan['task']!='arc' or plan['xml'] in fixtures:
            continue
        lab=Lab(key)
        m=lab.m
        actuators=[m.body(int(m.jnt_bodyid[j])).name for j in m.actuator_trnid[:,0]]
        if m.neq or set(actuators)!={j['name'] for j in jaws}:
            raise ValueError('Review changed arc fixture manually')
        fixtures[plan['xml']]=dict(actuator_bodies=actuators,right_tool=m.body(lab.tool).name)
    if not fixtures:
        raise ValueError('Missing arc fixtures')
    return dict(left_jaws=jaws,left_yaw_calibrated=left['mount_in_flange']['yaw_calibrated'],
                left_tcp_calibrated=left['tcp']['calibrated'],
                right_kind=right.get('solid_tool',{}).get('kind'),
                right_instrument_urdf=right.get('instrument',{}).get('urdf'),
                fixtures=fixtures,receiver_confirmed=False,
                needs_verification=['receiver CAD and collision meshes','right flange transform and TCP',
                                    'shaft axis and RCM','hinge limits and drive mapping','physical handover'])


if __name__=='__main__':
    data=assess()
    Path(sys.argv[1]).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
    print(data['right_kind'],len(data['fixtures']))

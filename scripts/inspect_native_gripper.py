#!/usr/bin/env python3
"""Read-only extraction of native SW streams and STEP analytic cylinders.

Modern container field layout reference:
https://github.com/KenM76/swformat/blob/main/src/swformat/chunks/walker.py
This extracts evidence; it does not implement the SolidWorks mate solver.
"""
from pathlib import Path
import hashlib
import json
import re
import struct
import xml.etree.ElementTree as ET
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'1102/带配合关系夹爪器械24版sw打开'
OUT = ROOT/'outputs/gripper_native'


def streams(data):
    key=data[7]&7
    table=bytes((((v<<key)|(v>>(8-key)))&255) if key else v for v in range(256))
    cursor=0
    while True:
        marker=data.find(bytes.fromhex('140006000800'),cursor)
        if marker<0:break
        cursor=marker+6
        start=marker-4
        if start<0 or start+30>len(data):continue
        flag,compressed,uncompressed,length=struct.unpack_from('<IIII',data,start+14)
        if flag<65536 or not 0<length<=512 or not 0<compressed<64*1024**2 or uncompressed>128*1024**2:continue
        end=start+30+length
        name_bytes=data[start+30:end].translate(table)
        if not all(32<=v<127 for v in name_bytes) or end+compressed>len(data):continue
        inflater=zlib.decompressobj(-15)
        blob=inflater.decompress(data[end:end+compressed],uncompressed+1)
        if len(blob)!=uncompressed or not inflater.eof:raise ValueError('Invalid stream length')
        yield name_bytes.decode('ascii'),blob
        cursor=end+compressed


def mfc_strings(data):
    result=[]
    for match in re.finditer(b'\xff\xfe\xff',data):
        p=match.end()
        if p>=len(data):continue
        size=data[p];p+=1
        if size==255:continue  # long strings are not needed for these mate labels
        try:text=data[p:p+size*2].decode('utf-16le')
        except UnicodeDecodeError:continue
        if text and all(c.isprintable() for c in text):result.append({'offset':match.start(),'text':text})
    return result


def parse_step(path):
    text=path.read_text(encoding='latin1')
    entities={int(m[1]):m[2].strip() for m in re.finditer(r'#(\d+)\s*=\s*(.*?);',text,re.S)}
    def refs(entry):return [int(v) for v in re.findall(r'#(\d+)',entry)]
    def vector(number):
        match=re.search(r'\(\s*[^,]*,\s*\(([^)]+)\)',entities[number])
        return [float(v.strip()) for v in match[1].split(',')]
    cylinders=[]
    for number,entry in entities.items():
        if not entry.startswith('CYLINDRICAL_SURFACE'):continue
        placement=refs(entry)[0]
        pr=refs(entities[placement])
        radius=float(re.search(r',\s*([^,()]+)\s*\)\s*$',entry)[1])
        cylinders.append({'entity':number,'radius':radius,'origin':vector(pr[0]),'axis':vector(pr[1])})
    return {'units_mm':bool(re.search(r'SI_UNIT\s*\(\s*\.MILLI\.\s*,\s*\.METRE\.',text)),
            'cylinders':cylinders, 'schema':re.search(r'FILE_SCHEMA\s*\((.*?)\);',text,re.S)[1].strip(),
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    result={'source':str(SOURCE.relative_to(ROOT)),'assemblies':{},'steps':{}}
    for path in SOURCE.glob('*.SLDASM'):
        target=OUT/path.stem;target.mkdir(exist_ok=True)
        record={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'streams':[],'instances':[],'mate_evidence':[]}
        for name,blob in streams(path.read_bytes()):
            record['streams'].append({'name':name,'size':len(blob)})
            if name in ['PreviewPNG','swXmlContents/COMPINSTANCETREE','Contents/Config-0-MatesList','Contents/Config-0-ResolvedFeatures']:
                suffix='.png' if name=='PreviewPNG' else '.xml' if 'COMPINSTANCE' in name else '.bin'
                (target/(name.replace('/','_')+suffix)).write_bytes(blob)
            if name=='swXmlContents/COMPINSTANCETREE':
                tree=ET.fromstring(blob)
                for item in tree.iter():
                    if item.tag.endswith('swReference'):
                        fields=dict(item.attrib)
                        raw=fields.get('swTransform')
                        if raw:
                            values=np.array([float(x) for x in raw.split()])
                            fields['transform_column_major_interpretation']=values.reshape(4,4).T.tolist()
                        record['instances'].append(fields)
            if name=='Contents/Config-0-MatesList':
                strings=mfc_strings(blob)
                (target/'mate_strings.json').write_text(json.dumps(strings,ensure_ascii=False,indent=2))
                starts=[i for i,s in enumerate(strings) if re.fullmatch(r'(同心|重合|相切|距离|角度|平行|垂直|锁定)\d+',s['text'])]
                for k,i in enumerate(starts):
                    end=starts[k+1] if k+1<len(starts) else len(strings)
                    record['mate_evidence'].append({'name':strings[i]['text'],'offset':strings[i]['offset'],
                        'referenced_strings':[s['text'] for s in strings[i+1:end] if '@' in s['text']]})
        result['assemblies'][path.name]=record
    for path in SOURCE.glob('*.STEP'):
        result['steps'][path.name]=parse_step(path)
    (OUT/'native_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    # Cross-check independent STEP hole geometry against saved assembly poses.
    assembly=result['assemblies']['装配体2.SLDASM']
    poses={i['swName']:np.array(i['transform_column_major_interpretation']) for i in assembly['instances']}
    axis=np.array([1.,0.,0.]); pivot=np.array([0.,0.,10.8])
    checks=[]
    for name,entity in [('头座',1518),('无损钳1-22',2519),('无损钳2-22',4016),('2018-01版-器械-钳轴',166)]:
        c=next(c for c in result['steps'][name+'.STEP']['cylinders'] if c['entity']==entity)
        assert result['steps'][name+'.STEP']['units_mm']
        t=poses[name]; r=t[:3,:3]
        assert np.allclose(r.T@r,np.eye(3),atol=1e-10) and np.isclose(np.linalg.det(r),1)
        p=r@np.array(c['origin'])+t[:3,3]*1000
        a=r@np.array(c['axis'])
        distance=float(np.linalg.norm(np.cross(p-pivot,axis)))
        parallel=float(abs(a@axis))
        assert distance<1e-8 and abs(parallel-1)<1e-10
        checks.append({'part':name,'step_cylinder_entity':entity,'radius_mm':c['radius'],
                       'axis_distance_mm':distance,'absolute_axis_dot':parallel})
    directions=[poses[n][:3,1] for n in ['无损钳1-22','无损钳2-22']]
    angle=float(np.degrees(np.arccos(np.clip(directions[0]@directions[1],-1,1))))
    findings={'frame':'装配体2 / 头座; lengths mm; not URDF link_pitch_5 frame',
        'hinge_point_mm':pivot.tolist(),'hinge_axis':axis.tolist(),'coaxial_checks':checks,
        'saved_jaw_longitudinal_included_angle_deg':angle,
        'saved_pull_pin_origin_mm':(poses['2018-01版-器械-拉座销'][:3,3]*1000).tolist(),
        'pull_pin_local_x_in_assembly':poses['2018-01版-器械-拉座销'][:3,0].tolist(),
        'mate_labels':assembly['mate_evidence'],
        'limitations':['Saved pose is not a joint limit or a closed reference.',
                       'Mate suppression and solver semantics are not decoded.',
                       'STEP-to-native part revision equivalence is not fully verified.',
                       'Drive law, travel limits and URDF frame registration remain uncalibrated.']}
    (OUT/'mechanism_findings.json').write_text(json.dumps(findings,ensure_ascii=False,indent=2)+'\n')
    print('Extracted',len(result['assemblies']),'assemblies and',len(result['steps']),'STEP files to',OUT)
    print('Four coaxial surfaces verified; saved jaw angle:',angle,'deg')


if __name__=='__main__':main()

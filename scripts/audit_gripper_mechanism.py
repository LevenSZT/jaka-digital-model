#!/usr/bin/env python3
"""Inspect source mesh connectivity and CAD export provenance, without inventing joints."""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_left_instrument import vertices
from pico_teleop.sim.solid_tools import binary_stl
from pico_teleop.sim.urdf_model import compute_urdf_chain, parse_urdf


def split(points, decimals):
    unique, ids = np.unique(np.round(points, decimals), axis=0, return_inverse=True)
    f = ids.reshape(-1, 3)
    a = np.concatenate([f[:,0], f[:,1], f[:,2]])
    b = np.concatenate([f[:,1], f[:,2], f[:,0]])
    n, labels = connected_components(coo_matrix((np.ones(len(a)), (a,b)), shape=(len(unique),len(unique))), directed=False)
    return n, labels[f[:,0]]


def main():
    out = ROOT/'outputs/gripper_mechanism'
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT/'grip_urdf/meshes/link_pitch_5.STL'
    points, count = vertices(source)
    triangles = points.reshape(-1,3,3)
    n, labels = split(points, 7)
    components=[]
    for i in range(n):
        mesh=triangles[labels==i]
        v=mesh.reshape(-1,3)
        (out/f'component_{i}.stl').write_bytes(binary_stl(mesh))
        components.append({'id':i, 'triangles':len(mesh), 'bounds_mm':(np.array([v.min(0),v.max(0)])*1000).tolist(),
                           'extent_mm':(np.ptp(v,axis=0)*1000).tolist()})
    def decode(text):
        return re.sub(r'_X2_([0-9a-fA-F]+)_X0_', lambda m:bytes.fromhex(m[1]).decode('utf-16-be'), text)
    rows=[]
    with (ROOT/'grip_urdf/urdf/夹爪器械.csv').open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            rows.append({'link':row['Link Name'], 'components':decode(row['SW Components']).split(';'),
                         'coordinate_system':row['Coordinate System'], 'axis_name':row['Axis Name']})
    model=parse_urdf(ROOT/'grip_urdf/urdf/夹爪器械.urdf')
    chain=compute_urdf_chain(model,[0]*len(model.actuated_joints),root_link='base_link')
    joints=[]
    for j in model.joints:
        joints.append({'name':j.name,'parent':j.parent,'child':j.child,'local_axis':j.axis.tolist(),
                       'zero_axis_in_base':(chain[j.child][:3,:3]@j.axis).tolist(),
                       'zero_origin_in_base_mm':(chain[j.child][:3,3]*1000).tolist()})
    report={'source':str(source.relative_to(ROOT)), 'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'total_triangles':count, 'component_count_by_rounding_decimals':{str(d):split(points,d)[0] for d in [8,7,6]},
            'components':components,'cad_export_assignments':rows,'joint_axes':joints,
            'interpretation':'Components 3 and 6 are long distal jaw candidates, not proven joint identities. CSV assigns both jaw parts to one rigid link. No opening joint or mate/drive relationship is present.'}
    (out/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig=plt.figure(figsize=(16,8))
    ax=fig.add_subplot(241,projection='3d')
    colors=plt.get_cmap('tab10')
    for i in range(n):
        mesh=triangles[labels==i]*1000
        ax.add_collection3d(Poly3DCollection(mesh,facecolor=colors(i),linewidths=0))
    ax.set_title('Original distal assembly / component colors')
    axes=[ax]
    for i in range(n):
        ax=fig.add_subplot(2,4,i+2,projection='3d')
        mesh=triangles[labels==i]*1000
        ax.add_collection3d(Poly3DCollection(mesh,facecolor=colors(i),linewidths=0))
        ax.set_title(f'C{i}: {len(mesh)} triangles')
        axes.append(ax)
    for ax in axes:
        ax.set_xlim(-6,12);ax.set_ylim(0,42);ax.set_zlim(-9,9)
        ax.set_box_aspect((18,42,18));ax.view_init(elev=25,azim=-60)
        ax.set_xlabel('X mm');ax.set_ylabel('Y mm');ax.set_zlabel('Z mm')
    fig.tight_layout();fig.savefig(out/'distal_components.png',dpi=160,bbox_inches='tight')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()

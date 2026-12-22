#!/usr/bin/env python3
"""Export configured solid tools as STL parts, rigid URDFs and a preview."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pico_teleop.sim.config import load_sim_config
from pico_teleop.sim.solid_tools import binary_stl, tool_parts, local_tcp


def main():
    config = load_sim_config(ROOT / 'configs/jaka_multi_arm_official.yaml')
    out = ROOT / 'outputs/solid_tools'
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    specs = [(name, arm['solid_tool']) for name, arm in config['arms'].items() if arm.get('solid_tool')]
    if not specs:
        raise ValueError('No solid tools configured')
    fig = plt.figure(figsize=(6 * len(specs), 11))
    for index, (name, spec) in enumerate(specs):
        folder = out / name
        folder.mkdir(exist_ok=True)
        robot = ET.Element('robot', name=name + '_tool')
        ET.SubElement(robot, 'link', name='tool_base')
        parts, _ = tool_parts(spec)
        plot = fig.add_subplot(2, len(specs), index + 1, projection='3d')
        detail = fig.add_subplot(2, len(specs), len(specs) + index + 1, projection='3d')
        full = []
        detail_faces, detail_colors = [], []
        for part in parts:
            filename = part['name'] + '.stl'
            (folder / filename).write_bytes(binary_stl(part['triangles']))
            link = ET.SubElement(robot, 'link', name=part['name'])
            visual = ET.SubElement(link, 'visual')
            geometry = ET.SubElement(visual, 'geometry')
            ET.SubElement(geometry, 'mesh', filename=(folder / filename).as_uri())
            material = ET.SubElement(visual, 'material', name=part['name'] + '_color')
            ET.SubElement(material, 'color', rgba=' '.join(map(str, part['color'] + [1])))
            joint = ET.SubElement(robot, 'joint', name=part['name'] + '_mount', type='fixed')
            ET.SubElement(joint, 'parent', link='tool_base')
            ET.SubElement(joint, 'child', link=part['name'])
            ET.SubElement(joint, 'origin', xyz=' '.join(map(str, part['xyz'])), rpy='0 0 0')
            triangles = part['triangles'] + part['xyz']
            full.append(triangles.reshape(-1, 3))
            plot.add_collection3d(Poly3DCollection(triangles * 1000, facecolor=part['color'], linewidths=0))
            near_tip = triangles[np.max(triangles[:, :, 2], axis=1) > spec['total_length'] - .020]
            if len(near_tip):
                detail_faces.extend(near_tip * 1000)
                detail_colors.extend([part['color']] * len(near_tip))
        detail.add_collection3d(Poly3DCollection(detail_faces, facecolors=detail_colors, linewidths=0))
        detail.view_init(elev=55, azim=-60)
        ET.SubElement(robot, 'link', name='tcp')
        joint = ET.SubElement(robot, 'joint', name='tcp_mount', type='fixed')
        ET.SubElement(joint, 'parent', link='tool_base')
        ET.SubElement(joint, 'child', link='tcp')
        ET.SubElement(joint, 'origin', xyz=' '.join(map(str, local_tcp(spec))), rpy='0 0 0')
        if spec['kind'] == 'binocular_endoscope':
            for side, sign in [('left', -1), ('right', 1)]:
                camera = 'camera_' + side
                ET.SubElement(robot, 'link', name=camera)
                joint = ET.SubElement(robot, 'joint', name=camera + '_mount', type='fixed')
                ET.SubElement(joint, 'parent', link='tool_base')
                ET.SubElement(joint, 'child', link=camera)
                ET.SubElement(joint, 'origin', xyz=f"{sign*spec['baseline']/2} 0 {spec['total_length']}", rpy='0 0 0')
        ET.indent(robot)
        ET.ElementTree(robot).write(folder / 'tool.urdf', encoding='utf-8', xml_declaration=True)
        points = np.concatenate(full)
        bounds = [points.min(0).tolist(), points.max(0).tolist()]
        (folder / 'dimensions.json').write_text(json.dumps({'spec': spec, 'bounds_m': bounds, 'tcp_in_tool_base_m': local_tcp(spec).tolist()}, ensure_ascii=False, indent=2))
        plot.set_xlim(-50, 50); plot.set_ylim(-50, 50); plot.set_zlim(0, spec['total_length'] * 1000)
        plot.set_box_aspect((100, 100, spec['total_length'] * 1000))
        plot.set_xlabel('X (mm)'); plot.set_ylabel('Y (mm)'); plot.set_zlabel('Z (mm)')
        plot.set_title(f"{name}: {spec['total_length'] * 1000:g} mm")
        detail.set_xlim(-12, 12); detail.set_ylim(-12, 12)
        detail.set_zlim(spec['total_length']*1000-20, spec['total_length']*1000+2)
        detail.set_box_aspect((24, 24, 22))
        detail.set_title(name + ': distal detail / provisional shape')
        detail.set_xlabel('X (mm)'); detail.set_ylabel('Y (mm)'); detail.set_zlabel('Z (mm)')
    fig.savefig(out / 'tools_preview.png', dpi=160, bbox_inches='tight')
    print(out)


if __name__ == '__main__':
    main()

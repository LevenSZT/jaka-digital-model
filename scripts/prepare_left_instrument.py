#!/usr/bin/env python3
"""Audit the exported instrument and prepare a provisional left-arm assembly.

Does not modify source CAD/URDF or enable robot control. Run from project root.
"""
from pathlib import Path
import copy
import hashlib
import json
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pico_teleop.sim.urdf_model import parse_urdf, compute_urdf_chain
from pico_teleop.sim.config import load_sim_config
from pico_teleop.sim.transforms import pose_matrix


def vertices(path):
    data = path.read_bytes()
    count = struct.unpack_from('<I', data, 80)[0]
    assert len(data) == 84 + count * 50, f'Invalid binary STL: {path}'
    dtype = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
    points = np.frombuffer(data, dtype=dtype, count=count, offset=84)['vertices'].reshape(-1, 3)
    assert np.isfinite(points).all() and count > 0
    return points, count


def transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def main():
    out = ROOT / 'outputs/grip_validation'
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'grip_urdf/urdf/夹爪器械.urdf'
    config = load_sim_config(ROOT / 'configs/jaka_multi_arm_official.yaml')
    mounting = config['arms']['left']['instrument']['mount_in_flange']
    mount_matrix = pose_matrix(mounting['translation'], mounting['rpy'])
    tree = ET.parse(source).getroot()
    model = parse_urdf(source)
    links = [el.attrib['name'] for el in tree.findall('link')]
    joints = [el.attrib['name'] for el in tree.findall('joint')]
    assert len(set(links)) == len(links) and len(set(joints)) == len(joints)
    children = [joint.child for joint in model.joints]
    assert len(children) == len(set(children))
    roots = set(links) - set(children)
    assert roots == {'base_link'}
    assert all(j.parent in links and j.child in links for j in model.joints)
    chain = compute_urdf_chain(model, [0] * len(model.actuated_joints), root_link='base_link')
    assert set(chain) == set(links)
    for joint in model.joints:
        assert np.isclose(np.linalg.norm(joint.axis), 1)
        assert joint.lower <= 0 <= joint.upper
    meshes, local_points, inertias = [], {}, []
    for link in tree.findall('link'):
        name = link.attrib['name']
        inertia_el = link.find('inertial/inertia')
        if inertia_el is None:
            inertia = None
        else:
            inertia = inertia_el.attrib
        if inertia is not None:
            tensor = np.array([[float(inertia['ixx']), float(inertia['ixy']), float(inertia['ixz'])],
                               [float(inertia['ixy']), float(inertia['iyy']), float(inertia['iyz'])],
                               [float(inertia['ixz']), float(inertia['iyz']), float(inertia['izz'])]])
            eigen = np.linalg.eigvalsh(tensor)
            mass = float(link.find('inertial/mass').attrib['value'])
            assert mass > 0 and eigen.min() > 0 and eigen[-1] <= eigen[:2].sum() + 1e-12
            inertias.append({'link': name, 'mass_kg': mass, 'principal_inertia': eigen.tolist()})
        for kind in ['visual', 'collision']:
            element = link.find(kind)
            origin = element.find('origin')
            assert all(float(x) == 0 for x in (origin.attrib['xyz'] + ' ' + origin.attrib['rpy']).split())
            uri = element.find('geometry/mesh').attrib['filename']
            path = ROOT / 'grip_urdf' / uri.removeprefix('package://夹爪器械/')
            points, count = vertices(path)
            if kind == 'visual':
                local_points[name] = transform(points, chain[name])
                meshes.append({'link': name, 'triangles': count, 'bounds_m': [points.min(0).tolist(), points.max(0).tolist()],
                               'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})

    # Keep instrument joints and their original limits: do not invent actuator specs.
    robot_path = ROOT / 'external/jaka_ros2_zu3/src/jaka_description/urdf/jaka_zu3.urdf'
    combined = ET.parse(robot_path).getroot()
    combined.set('name', 'left_zu3_instrument_provisional')
    for element in list(tree):
        element = copy.deepcopy(element)
        element.set('name', 'left_instrument_' + element.attrib['name'])
        for ref in element.findall('parent') + element.findall('child'):
            ref.set('link', 'left_instrument_' + ref.attrib['link'])
        for mimic in element.findall('mimic'):
            mimic.set('joint', 'left_instrument_' + mimic.attrib['joint'])
        combined.append(element)
    mount = ET.SubElement(combined, 'joint', name='left_instrument_mount_UNCALIBRATED', type='fixed')
    ET.SubElement(mount, 'parent', link='Link_6')
    ET.SubElement(mount, 'child', link='left_instrument_base_link')
    ET.SubElement(mount, 'origin', xyz=' '.join(map(str, mounting['translation'])), rpy=' '.join(map(str, mounting['rpy'])))
    # Absolute file URIs let generic URDF viewers resolve both packages locally.
    for mesh in combined.findall('.//mesh'):
        uri = mesh.attrib['filename']
        if uri.startswith('package://夹爪器械/'):
            path = ROOT / 'grip_urdf' / uri.removeprefix('package://夹爪器械/')
        elif uri.startswith('package://jaka_description/'):
            path = robot_path.parents[1] / uri.removeprefix('package://jaka_description/')
        else:
            raise ValueError(uri)
        assert path.is_file(), path
        mesh.set('filename', path.as_uri())
    assembled = out / 'left_zu3_instrument.urdf'
    ET.indent(combined)
    ET.ElementTree(combined).write(assembled, encoding='utf-8', xml_declaration=True)
    config = load_sim_config(ROOT / 'configs/jaka_multi_arm_official.yaml')
    arm = config['arms']['left']
    q = arm['home_q']
    merged_model = parse_urdf(assembled)
    merged_chain = compute_urdf_chain(merged_model, q + [0] * len(model.actuated_joints))
    robot_model = parse_urdf(robot_path)
    robot_chain = compute_urdf_chain(robot_model, q)
    for name, matrix in chain.items():
        assert np.allclose(merged_chain['left_instrument_' + name], robot_chain['Link_6'] @ mount_matrix @ matrix)
    # Non-zero articulation check also verifies the assembly beyond the home pose.
    articulated = [0.2, -0.1, 0.1, -0.1, 0.1] + [0.2] * (len(model.actuated_joints)-5)
    articulated_chain = compute_urdf_chain(model, articulated, root_link='base_link')
    merged_articulated = compute_urdf_chain(merged_model, q + articulated)
    assert np.allclose(merged_articulated['left_instrument_link_pitch_5'], robot_chain['Link_6'] @ mount_matrix @ articulated_chain['link_pitch_5'])
    all_points = np.concatenate(list(local_points.values()))
    report = {'source': str(source.relative_to(ROOT)), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'structural_checks_passed': True, 'links': links, 'root': 'base_link',
              'joints': [{'name': j.name, 'type': j.joint_type, 'limits_rad': [j.lower, j.upper],
                          'effort': j.effort, 'velocity': j.velocity} for j in model.joints],
              'meshes': meshes, 'inertias': inertias,
              'assembled_bounds_in_instrument_base_m': [all_points.min(0).tolist(), all_points.max(0).tolist()],
              'mount': {'parent': 'Link_6', 'xyz': mounting['translation'], 'rpy': mounting['rpy'], 'translation_confirmed': True, 'yaw_calibrated': False},
              'assembly_fk_checks_passed': True,
              'limitations': ['All five effort/velocity limits are zero; not actuator-ready.',
                              'Jaw opening uses virtual symmetric coupling; jaw inertias and pull-pin drive remain uncalibrated.',
                              '64 mm axial mount confirmed by user; installation yaw remains provisional.',
                              'Physical masses, joint limits and collisions are not validated.',
                              'Original ROS package uses a Chinese name and ROS1 launch files; not a portable ROS2 package.',
                              'Combined model includes a jaw closing input and mimic follower; WebXR keeps five wrist inputs separate from grip.',
                              'Absolute mesh file URIs are local preview references, not WebXR asset URLs.']}
    (out / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(121, projection='3d')
    bx = fig.add_subplot(122, projection='3d')
    for index, (name, points) in enumerate(local_points.items()):
        ax.add_collection3d(Poly3DCollection(points.reshape(-1, 3, 3), facecolor=plt.get_cmap('tab10')(index), linewidths=0))
    ax.auto_scale_xyz(all_points[:, 0], all_points[:, 1], all_points[:, 2])
    pose = arm['base_pose_in_world']
    base = pose_matrix(pose['translation'], pose['rpy'])
    for name, link in robot_model.links.items():
        if not link.visual_mesh:
            continue
        path = robot_path.parents[1] / link.visual_mesh.removeprefix('package://jaka_description/')
        points, _ = vertices(path)
        points = transform(points[::max(1, len(points)//3000)], base @ robot_chain[name])
        bx.scatter(*points.T, s=0.2, color='gray')
    for points in local_points.values():
        points = transform(points, base @ robot_chain['Link_6'] @ mount_matrix)
        bx.add_collection3d(Poly3DCollection(points.reshape(-1, 3, 3), facecolor='tab:orange', linewidths=0))
        bx.scatter(*points[::100].T, s=0.1, color='tab:orange')
    ax.set_title('Instrument / zero joint pose')
    bx.set_title('Left Zu3 + instrument / 64 mm adapter')
    for plot in (ax, bx):
        plot.set_xlabel('X (m)'); plot.set_ylabel('Y (m)'); plot.set_zlabel('Z (m)')
        limits = np.array([plot.get_xlim(), plot.get_ylim(), plot.get_zlim()])
        centers = limits.mean(axis=1); radius = np.diff(limits).max() / 2
        plot.set_xlim(centers[0]-radius, centers[0]+radius)
        plot.set_ylim(centers[1]-radius, centers[1]+radius)
        plot.set_zlim(centers[2]-radius, centers[2]+radius)
        plot.set_box_aspect((1, 1, 1))
    fig.tight_layout()
    fig.savefig(out / 'left_assembly_preview.png', dpi=180, bbox_inches='tight')
    print(json.dumps({'output': str(out), 'checks_passed': True, 'instrument_bounds_m': report['assembled_bounds_in_instrument_base_m']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

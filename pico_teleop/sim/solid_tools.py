"""Parametric rigid tools. A single specification drives geometry and TCP."""
import struct

import numpy as np

from .transforms import apply_pose, normalize, pose_matrix


def extruded_polygon(polygon, length):
    """Closed triangle mesh, polygon counterclockwise viewed along +Z."""
    ring = np.asarray(polygon, dtype=float)
    bottom = np.c_[ring, np.zeros(len(ring))]
    top = bottom + [0, 0, length]
    faces = []
    for i in range(len(ring)):
        j = (i + 1) % len(ring)
        faces.extend([[bottom[i], bottom[j], top[j]], [bottom[i], top[j], top[i]],
                      [[0, 0, 0], bottom[j], bottom[i]], [[0, 0, length], top[i], top[j]]])
    return np.asarray(faces)


def cylinder(diameter, length, segments=64):
    if diameter <= 0 or length <= 0:
        raise ValueError('Cylinder dimensions must be positive')
    angles = np.arange(segments) * 2 * np.pi / segments
    return extruded_polygon(np.c_[np.cos(angles), np.sin(angles)] * diameter / 2, length)


def chamfered_box(width, height, length, chamfer):
    """Box with four longitudinal edges chamfered; centered in X/Y."""
    if min(width, height, length) <= 0 or not 0 < chamfer < min(width, height) / 2:
        raise ValueError('Invalid chamfered box dimensions')
    x, y, c = width / 2, height / 2, chamfer
    return extruded_polygon([(x-c, y), (-x+c, y), (-x, y-c), (-x, -y+c),
                             (-x+c, -y), (x-c, -y), (x, -y+c), (x, y-c)], length)


def binary_stl(triangles):
    triangles = np.asarray(triangles, dtype=float)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    norms = np.linalg.norm(normals, axis=1)
    if not np.isfinite(triangles).all() or np.any(norms <= 0):
        raise ValueError('Invalid or degenerate mesh')
    records = np.zeros(len(triangles), dtype=[('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attr', '<u2')])
    records['normal'] = normals / norms[:, None]
    records['vertices'] = triangles
    return b'Parametric robot twin tool'.ljust(80, b' ') + struct.pack('<I', len(triangles)) + records.tobytes()


def hook_parameters(spec):
    radius = spec['hook_radius']
    wire = spec['electrode_diameter'] / 2
    angle = np.deg2rad(spec['hook_angle_deg'])
    if radius <= wire or not np.pi/2 <= angle <= np.pi:
        raise ValueError('Hook requires radius > wire radius and angle in [90, 180] degrees')
    start_z = spec['total_length'] - radius - wire
    tip = np.array([-radius + radius*np.cos(angle), 0, start_z + radius*np.sin(angle)])
    return radius, wire, angle, start_z, tip


def hook_mesh(spec):
    radius, wire, angle, _, _ = hook_parameters(spec)
    # Include pi/2 exactly so the axial envelope equals configured total_length.
    angles = np.unique(np.r_[np.linspace(0, angle, 49), np.pi/2])
    cross_angles = np.arange(16) * 2*np.pi/16
    centers = np.c_[-radius + radius*np.cos(angles), np.zeros(len(angles)), radius*np.sin(angles)]
    radial = np.c_[np.cos(angles), np.zeros(len(angles)), np.sin(angles)]
    rings = centers[:, None, :] + wire*(np.cos(cross_angles)[None, :, None]*radial[:, None, :]
                                        + np.sin(cross_angles)[None, :, None]*np.array([0, 1, 0]))
    faces = []
    for i in range(len(rings)-1):
        for j in range(16):
            k = (j+1) % 16
            faces.extend([[rings[i,j], rings[i,k], rings[i+1,k]], [rings[i,j], rings[i+1,k], rings[i+1,j]]])
    for j in range(16):
        k = (j+1) % 16
        faces.extend([[centers[0], rings[0,k], rings[0,j]], [centers[-1], rings[-1,j], rings[-1,k]]])
    return np.asarray(faces)


def local_tcp(spec):
    if spec.get('electrode_shape') == 'hook':
        return hook_parameters(spec)[-1]
    return np.array([0, 0, spec['total_length']])


def tool_parts(spec):
    """Return named local meshes and poses. Distances are meters."""
    parts = []
    def add(name, vertices, xyz, color):
        parts.append({'name': name, 'triangles': vertices, 'xyz': xyz, 'color': color})
    metal, dark = [0.65, 0.68, 0.72], [0.12, 0.14, 0.18]
    total = spec['total_length']
    if spec['kind'] == 'electrocautery':
        a, b = spec['adapter_stage1_length'], spec['adapter_stage2_length']
        start = a + b
        electrode = spec['electrode_length']
        if total <= start + electrode:
            raise ValueError('Electrocautery length must exceed adapter plus electrode')
        add('adapter_1', cylinder(spec['adapter_stage1_diameter'], a), [0, 0, 0], metal)
        add('adapter_2', cylinder(spec['adapter_stage2_diameter'], b), [0, 0, a], dark)
        if spec.get('electrode_shape') == 'hook':
            _, _, _, bend_start, _ = hook_parameters(spec)
            add('shaft', cylinder(spec['shaft_diameter'], bend_start-start-electrode), [0, 0, start], dark)
            add('electrode', cylinder(spec['electrode_diameter'], electrode), [0, 0, bend_start-electrode], metal)
            add('hook', hook_mesh(spec), [0, 0, bend_start], metal)
        else:
            add('shaft', cylinder(spec['shaft_diameter'], total-start-electrode), [0, 0, start], dark)
            add('electrode', cylinder(spec['electrode_diameter'], electrode), [0, 0, total-electrode], metal)
    elif spec['kind'] == 'binocular_endoscope':
        start = spec['adapter_length']
        if total <= start:
            raise ValueError('Endoscope length must exceed adapter')
        d, lens, baseline = spec['shaft_diameter'], spec['lens_diameter'], spec['baseline']
        head = spec.get('head')
        width = head['width'] if head else d
        height = head['height'] if head else d
        if lens <= 0 or baseline <= lens or baseline + lens > width or lens > height:
            raise ValueError('Two separate lenses must fit inside the head end face')
        add('adapter', chamfered_box(spec['adapter_width'], spec['adapter_height'], start, spec['chamfer']), [0, 0, 0], dark)
        head_length = head['length'] if head else .0003
        add('shaft', cylinder(d, total-start-head_length), [0, 0, start], metal)
        if head:
            add('head', chamfered_box(width, height, head_length-.0003, head['chamfer']), [0, 0, total-head_length], [0.3, 0.34, 0.4])
        # Thin dark disks terminate at the TCP plane; avoid extending total length.
        for side, x in [('left', -baseline/2), ('right', baseline/2)]:
            add('lens_' + side, cylinder(lens, .0003), [x, 0, total-.0003], [0.04, 0.35, 0.65])
    else:
        raise ValueError('Unknown solid tool kind')
    return parts, start


def solid_tool_geometry(spec, flange):
    mount = spec['mount_in_flange']
    base = flange @ pose_matrix(mount['translation'], mount['rpy'])
    start = (spec['adapter_stage1_length'] + spec['adapter_stage2_length']
             if spec['kind'] == 'electrocautery' else spec['adapter_length'])
    tip = apply_pose(base, local_tcp(spec))
    shaft_end = apply_pose(base, [0, 0, hook_parameters(spec)[3] - spec['electrode_length']]) if spec.get('electrode_shape') == 'hook' else tip
    return {'base': base, 'tip': tip, 'shaft_point': apply_pose(base, [0, 0, start]),
            'shaft_end': shaft_end, 'shaft_direction': normalize(base[:3, 2])}

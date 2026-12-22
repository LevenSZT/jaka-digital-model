"""Blunt virtual arc for the desktop rigid-body pickup exercise (SI units)."""
import xml.etree.ElementTree as ET

import numpy as np

RADIUS = .012
TUBE = .001
MASS_KG = .0005
ANGLE_DEG = 200.
TARGET_RADIUS = .012
YAWS = (0, 20, -20)


def build_needle(world, plan, radial, yaw, numbers):
    add = ET.SubElement
    ring = np.asarray(plan["ring_center_m"])
    peg = np.asarray(plan["peg_base_m"])
    top = plan["platform_top_z_m"]
    grip = ring + plan["ring_major_radius_m"] * radial
    axis = np.arctan2(radial[1],radial[0]) + np.deg2rad(yaw)
    center = grip - RADIUS*np.array([np.cos(axis),np.sin(axis),0.])
    def arc(angles):
        a = axis + np.deg2rad(angles)
        return RADIUS*np.column_stack([np.cos(a),np.sin(a),np.zeros_like(a)])
    vertices = arc(np.linspace(-ANGLE_DEG/2,ANGLE_DEG/2,33))
    body = add(world,"body",name="needle",pos=numbers(center))
    add(body,"freejoint")
    for a,b in zip(vertices,vertices[1:]):
        add(body,"geom",type="capsule",size=str(TUBE),fromto=numbers([a,b]),
            mass=str(MASS_KG/(len(vertices)-1)),rgba=".86 .76 .45 1")
    height = center[2]-TUBE-top
    support_radius = plan.get("arc_support_radius_m", .0016)
    if not np.isfinite(support_radius) or support_radius <= 0:
        raise ValueError("Expected a positive finite virtual support radius")
    inner = plan.get("arc_support_inner_angle_deg",35.)
    if not 0 < inner < 80:
        raise ValueError("Inner arc supports must lie between the grasp point and outer supports")
    for i,p in enumerate(arc([-80,-inner,inner,80])):
        add(world,"geom",name=f"needle_support{i}",type="cylinder",size=numbers([support_radius,height/2]),
            pos=numbers([*(center+p)[:2],top+height/2]))
    target = center[:2]+((vertices[:-1]+vertices[1:])/2).mean(axis=0)[:2]+peg[:2]-ring[:2]
    add(world,"site",name="drop_target",type="cylinder",pos=numbers([*target,top+.0001]),
        size=numbers([TARGET_RADIUS,.0001]),rgba=".15 .7 .55 .5")

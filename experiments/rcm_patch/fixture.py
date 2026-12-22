"""Local CAD gripper bench. Unpinned elastic patch across two rails."""
import zipfile
import mujoco as mj
import xml.etree.ElementTree as ET
from scripts.dual_lab import PACK, library

def build(dt=.0001,edge=12.,mu=.65,n=7,rail=5.5,young=40000):
    # Adapted from scripts.check_patch_pick.build. Keep area and mass fixed at n=9.
    library()
    with zipfile.ZipFile(PACK) as z:
        root=ET.fromstring(z.read("rings.xml"))
    root.find("option").attrib.update(timestep=str(dt),cone="elliptic",impratio="10")
    w=root.find("worldbody")
    for node in list(w):
        if node.get("name")!="wrist": w.remove(node)
    for element in w.iter("geom"):
        element.set("condim","3")
        element.set("solref",".0005 1")
        element.set("solimp",".95 .99 .0005")
    common=dict(type="box",solref=".0005 1",solimp=".95 .99 .0005")
    for side in (1,-1):
        ET.SubElement(w,"geom",name="rail"+str(side),pos=f".022 {side*rail*.001} -.0094",size=".012 .001 .009",**common)
    ET.SubElement(w,"geom",name="plate",pos=".020 .0 -.0214",size=".080 .070 .003",**common)
    patch=ET.SubElement(w,"flexcomp",name="patch",type="grid",dim="2",
        count=f"{n} {n} 1",spacing=" ".join([str(18/(n-1)*.001)]*3),radius=".0004",
        mass=str(.0004*(6/10)**2),pos=f"{(edge+9)*.001} 0 0.00002")
    ET.SubElement(patch,"contact",selfcollide="auto",solref=".0005 1",solimp=".95 .99 .0005",friction=f"{mu} .005 .0001")
    ET.SubElement(patch,"edge",damping=".001")
    ET.SubElement(patch,"elasticity",young=str(young),poisson=".3",damping=".00025",thickness=".0005",elastic2d="both")
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    if m.neq or m.nu != 2 or m.nflex != 1 or m.nflexvert != n*n:
        raise ValueError("Unexpected coupling or geometry")
    return m



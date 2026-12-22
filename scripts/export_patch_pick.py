"""Bundle the five simulated bench cases for the offline desktop viewer."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_patch_pick import build, JAWS


def geometry(model):
    # The renderer uses the same convex CAD pieces as the physics engine.
    jaws = []
    for jaw in JAWS:
        points, faces = [], []
        for i in np.flatnonzero(model.geom_bodyid == model.body(jaw).id):
            mesh = model.geom_dataid[i]
            a, b = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            vertices = model.mesh_vert[a:a+model.mesh_vertnum[mesh]]
            rot = Rotation.from_quat(model.geom_quat[i,[1,2,3,0]]).as_matrix()
            faces.extend((len(points)+model.mesh_face[b:b+model.mesh_facenum[mesh]]).tolist())
            points.extend(((vertices @ rot.T+model.geom_pos[i])*1000).round(5).tolist())
        jaws.append(dict(points=points, faces=faces))
    boxes = [dict(center=(model.geom_pos[i]*1000).tolist(), half=(model.geom_size[i]*1000).tolist())
             for i in np.flatnonzero(model.geom_bodyid == 0)]
    return dict(jaws=jaws, boxes=boxes, cloth=model.flex_elem.reshape(-1,3).tolist())


def bundle(folder, dest):
    data = geometry(build())
    data["cases"] = {}
    for key in ("nominal", "half_step", "no_close", "light_close", "friction"):
        def read(suffix):
            return json.loads((folder/key/(key+suffix+".json")).read_text(encoding="utf8"))
        result, frames = read(""), read("_frames")
        if len(frames) != 236 or abs(result["steps"]*result["dt"]-1.18) > 1e-9:
            raise ValueError("Unexpected replay duration")
        data["cases"][key] = dict(result=result, frames=frames)
    with dest.open("x", encoding="utf8") as f:
        json.dump(data, f, allow_nan=False, separators=(",",":"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    bundle(args.folder, args.dest)


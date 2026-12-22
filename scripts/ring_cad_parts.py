"""Build MuJoCo convex collision parts from the two articulated CAD jaws."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import coacd
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
JAWS = ("jaw_c3", "jaw_c6")


def cad_parts(name, directory):
    source = ROOT / "grip_urdf/meshes" / (name + ".STL")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    cache = directory / f"{name}-{digest[:12]}-coacd1014-t001.npz"
    if not cache.exists():
        mesh = trimesh.load_mesh(source)
        coacd.set_log_level("warn")
        parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=0.01,
                                seed=0, preprocess_resolution=80)
        with NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as staging:
            np.savez_compressed(staging, **{f"v{i}": v for i, (v, _) in enumerate(parts)})
        Path(staging.name).replace(cache)
    with np.load(cache) as data:
        return [data[key] for key in data.files], digest

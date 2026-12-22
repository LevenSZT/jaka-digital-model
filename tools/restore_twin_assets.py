"""Copy non-public simulator inputs from an authorized local handoff, without overwriting files."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = (
    "external/jaka_ros2_zu3", "grip_urdf", "outputs/gripper_native",
    "outputs/gripper_mechanism", "outputs/endoscope_home", "outputs/rcm_calibration",
)
FILES = (
    "configs/dual_lab.zip", "Jaka-sim/dual_robot_joint_state.yaml",
    "webxr/patch.json", "webxr/pick.json",
)


def inputs(source):
    baseline = json.loads((ROOT / "configs/desktop_ring_baseline.json").read_text(encoding="utf-8"))
    paths = [*FILES, baseline["selection"], *baseline["layouts"].values(),
             *baseline["needle_layouts"].values()]
    for directory in DIRECTORIES:
        folder = source / directory
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for file in folder.rglob("*"):
            if file.is_file() and file.suffix.lower() not in {".log", ".pyc"}:
                paths.append(file.relative_to(source).as_posix())
    return sorted(set(paths))


def digest(path):
    return hashlib.sha256(path.read_bytes()).digest()


def restore(source):
    source = source.resolve(strict=True)
    pending = []
    paths = inputs(source)
    for name in paths:
        src, dest = source / name, ROOT / name
        if not src.resolve().is_relative_to(source) or not dest.resolve().is_relative_to(ROOT):
            raise ValueError(f"Unsafe asset path: {name}")
        if not src.is_file():
            raise FileNotFoundError(src)
        if dest.exists():
            if digest(src) != digest(dest):
                raise FileExistsError(f"Different local file, not overwriting: {dest}")
        else:
            pending.append((src, dest))
    for src, dest in pending:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as reader, dest.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
        if digest(src) != digest(dest):
            raise OSError(f"Copy verification failed: {dest}")
    print(f"Verified {len(paths)} local assets, copied {len(pending)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Root of a trusted, matching full project copy")
    restore(parser.parse_args().source)
